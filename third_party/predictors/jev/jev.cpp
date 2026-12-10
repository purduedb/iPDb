#include "jev.hpp"
#include "openai.hpp"

#include "duckdb/common/exception/http_exception.hpp"
#include "duckdb/main/client_config.hpp"

#include <algorithm>
#include <chrono>
#include <functional>
#include <future>
#include <map>
#include <regex>
#include <thread>
#include <utility>

#ifdef NDEBUG
#define JEV_LOG(x) do {} while(0)
#else
#define JEV_LOG(x) do { std::cout << x; } while(0)
#endif

namespace duckdb {

namespace {

// `{name TYPE}` or `{name VARCHAR[opt1, opt2, ...]}`; the core parser only reads `name TYPE`, so the
// optional option list is invisible to it and is only interpreted here.
const char *const OUT_PLACEHOLDER_REGEX =
    R"(\{\s*(\w+)\s+(INTEGER|VARCHAR|BOOLEAN|BOOL|DOUBLE)\s*(?:\[([^\]]*)\])?\s*\})";
const char *const IN_PLACEHOLDER_REGEX = R"(\{\{\s*([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?)\s*\}\})";

// State keys are referenced from instructions as backticked paths, so a qualified column name
// (`p.name`) would be read as a nested path. Flatten it to a single key.
std::string StateKey(const std::string &col_name) {
	std::string key = col_name;
	std::replace(key.begin(), key.end(), '.', '_');
	return key;
}

std::vector<std::string> ParseOptions(const std::string &list) {
	std::vector<std::string> options;
	std::string current;
	auto flush = [&]() {
		auto opt = current;
		StringUtil::Trim(opt);
		if (opt.size() >= 2 && (opt.front() == '\'' || opt.front() == '"') && opt.back() == opt.front()) {
			opt = opt.substr(1, opt.size() - 2);
		}
		if (!opt.empty() && std::find(options.begin(), options.end(), opt) == options.end()) {
			options.push_back(opt);
		}
		current.clear();
	};
	for (const char c : list) {
		if (c == ',' || c == '|') {
			flush();
		} else {
			current += c;
		}
	}
	flush();
	return options;
}

std::string RegexReplace(const std::string &text, const std::regex &re,
                         const std::function<std::string(const std::smatch &)> &fn) {
	std::string out;
	auto begin = std::sregex_iterator(text.begin(), text.end(), re);
	auto end = std::sregex_iterator();
	size_t last = 0;
	for (auto it = begin; it != end; ++it) {
		out += text.substr(last, it->position() - last);
		out += fn(*it);
		last = it->position() + it->length();
	}
	out += text.substr(last);
	return out;
}

} // namespace

JevPredictor::JevPredictor(std::string prompt, std::string base_api, std::string secret)
    : prompt(std::move(prompt)), base_api(std::move(base_api)), secret(std::move(secret)), n_threads(1),
      max_retries(3), noul_threshold(0.5) {
}

JevPredictor::~JevPredictor() = default;

bool JevPredictor::IsJevModel(const std::string &model_path, const std::string &base_api) {
	return StringUtil::StartsWith(StringUtil::Lower(model_path), "jev") ||
	       StringUtil::Contains(StringUtil::Lower(base_api), "typesafe.ai");
}

void JevPredictor::Config(const ClientContext &context, const case_insensitive_map_t<Value> &options) {
	const auto &config = ClientConfig::GetConfig(context);

	this->use_cache =
	    options.find("use_cache") != options.end() ? BooleanValue::Get(options.at("use_cache")) : config.llm_use_cache;
	this->n_threads =
	    options.find("n_threads") != options.end() ? IntegerValue::Get(options.at("n_threads")) : config.llm_no_threads;
	this->n_threads = std::max<idx_t>(this->n_threads, 1);
	this->max_retries =
	    options.find("max_retries") != options.end() ? IntegerValue::Get(options.at("max_retries")) : 3;
	this->noul_threshold = options.find("noul_threshold") != options.end()
	                           ? DoubleValue::Get(options.at("noul_threshold").DefaultCastAs(LogicalType::DOUBLE))
	                           : 0.5;
}

void JevPredictor::Load(ClientContext &client, const std::string &path, unique_ptr<PredictStats> &stats) {
	const auto begin = std::chrono::steady_clock::now();
	if (this->task != PredictorTask::PREDICT_LLM_TASK) {
		throw NotImplementedException("The Jev (TypeSafe) predictor only supports LLM prompt tasks");
	}

	this->model_path = path;
	if (this->base_api.empty()) {
		this->base_api = DEFAULT_BASE_API;
	}
	if (this->base_api.back() != '/') {
		this->base_api += "/";
	}
	if (this->secret.empty()) {
		if (const char *env_p = std::getenv("TYPESAFE_API_KEY")) {
			this->secret = env_p;
		}
	}
	JEV_LOG("Jev model: " + model_path + ", base API: " + base_api + "\n");

	auto &db = DatabaseInstance::GetDatabase(client);
	this->api = OpenAI::createInstance(db, base_api, secret);

	ParseQuestions();

	stats->load = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - begin).count();
}

void JevPredictor::ParseQuestions() {
	questions.clear();

	const std::regex out_re(OUT_PLACEHOLDER_REGEX, std::regex_constants::icase);
	const std::regex in_re(IN_PLACEHOLDER_REGEX);

	for (auto it = std::sregex_iterator(prompt.begin(), prompt.end(), out_re); it != std::sregex_iterator(); ++it) {
		const auto &match = *it;
		JevQuestion q;
		q.name = match[1].str();
		q.type = Prompt::type_to_logical_type(StringUtil::Upper(match[2].str()));
		if (match[3].matched) {
			q.options = ParseOptions(match[3].str());
		}

		if (q.type == LogicalTypeId::VARCHAR) {
			if (q.options.size() < 2) {
				throw InvalidInputException(
				    "Jev output `%s` is VARCHAR and needs at least two options, e.g. {%s VARCHAR[option_a, option_b]}",
				    q.name, q.name);
			}
			if (q.options.size() > 255) {
				throw InvalidInputException("Jev output `%s` has %d options; at most 255 are supported", q.name,
				                            q.options.size());
			}
		} else if (q.type != LogicalTypeId::BOOLEAN) {
			throw InvalidInputException("Jev output `%s` has unsupported type %s; only BOOLEAN (noul) and "
			                            "VARCHAR[options] (choice) outputs are supported",
			                            q.name, LogicalTypeIdToString(q.type));
		}
		questions.push_back(std::move(q));
	}

	if (questions.empty()) {
		throw InvalidInputException("Jev prompt has no output placeholder such as {name BOOLEAN}: %s", prompt);
	}

	// Input placeholders point at the state field; output placeholders read as their plain name.
	auto rewritten = RegexReplace(prompt, in_re, [](const std::smatch &m) { return "`" + StateKey(m[1].str()) + "`"; });
	rewritten = RegexReplace(rewritten, out_re, [](const std::smatch &m) { return m[1].str(); });
	StringUtil::Trim(rewritten);

	for (auto &q : questions) {
		if (questions.size() == 1) {
			q.instructions = rewritten;
		} else {
			// Several outputs share one prompt; tell each question which of them it answers.
			q.instructions = {{"prompt", rewritten}, {"question", "Answer `prompt` only for `" + q.name + "`."}};
		}
		JEV_LOG("Jev question `" + q.name + "` (" + (q.IsNoul() ? "noul" : "choice") + "): " +
		        q.instructions.dump() + "\n");
	}
}

nlohmann::json JevPredictor::BuildState(const DataChunk &input, const idx_t row, const PredictInfo &info) const {
	nlohmann::json state = nlohmann::json::object();
	for (idx_t col_i = 0; col_i < info.input_mask.size(); col_i++) {
		const auto &col_name = info.input_set_names[col_i];
		bool is_emb_col = false;
		for (const auto &[src, emb] : info.embedding_column_map) {
			if (StringUtil::CIEquals(col_name, emb)) {
				is_emb_col = true;
				break;
			}
		}
		if (is_emb_col) {
			continue;
		}
		const auto value = input.GetValue(info.input_mask[col_i], row);
		state[StateKey(col_name)] = value.IsNull() ? nlohmann::json(nullptr) : nlohmann::json(value.ToString());
	}
	return state;
}

JevResult JevPredictor::Evaluate(const nlohmann::json &state) const {
	JevResult result;

	nlohmann::json request;
	request["model"] = this->model_path;
	request["state"] = state;
	request["questions"] = nlohmann::json::object();
	for (const auto &q : questions) {
		nlohmann::json question;
		question["instructions"] = q.instructions;
		if (q.IsNoul()) {
			question["type"] = "noul";
		} else {
			question["type"] = "choice";
			nlohmann::json criteria = nlohmann::json::object();
			for (const auto &opt : q.options) {
				criteria[opt] = nullptr;
			}
			question["criteria"] = criteria;
		}
		request["questions"][q.name] = question;
	}

	auto backoff = std::chrono::milliseconds(500);
	for (idx_t attempt = 0; attempt <= max_retries; attempt++) {
		auto response = api->post(ENDPOINT, request);
		result.n_calls++;

		if (!response.contains("error")) {
			if (response.contains("usage")) {
				result.in_tokens += response["usage"].value("input_tokens", 0);
				result.out_tokens += response["usage"].value("output_tokens", 0);
			}
			if (response.contains("answers") && response["answers"].is_object()) {
				result.answers = response["answers"];
				result.success = true;
			} else {
				JEV_LOG("Jev response has no answers: " + response.dump() + "\n");
			}
			return result;
		}

		const int code = response.contains("code") && response["code"].is_number() ? response["code"].get<int>() : -1;
		const auto reason = response["error"].is_string() ? response["error"].get<std::string>() : response.dump();
		if (code == static_cast<int>(HTTPStatusCode::Unauthorized_401)) {
			throw HTTPException("Jev call failed with 401: " + reason +
			                    ". Check that the configured TypeSafe API key/secret is valid.");
		}
		JEV_LOG("Jev call failed (HTTP " + std::to_string(code) + "): " + reason + "\n");

		// Only rate limiting, overload and connection errors are worth retrying.
		const bool retryable = code == -1 || code == 429 || code == 529 || code >= 500;
		if (!retryable || attempt == max_retries) {
			break;
		}
		std::this_thread::sleep_for(backoff);
		backoff *= 2;
	}
	return result;
}

void JevPredictor::PopulateRow(const nlohmann::json &answers, const idx_t row, DataChunk &output,
                               const PredictInfo &info) const {
	for (idx_t j = 0; j < info.result_set_names.size(); j++) {
		const auto &col_name = info.result_set_names[j];
		const auto it = answers.find(col_name);
		if (it == answers.end() || !it->is_object()) {
			FlatVector::SetNull(output.data[j], row, true);
			continue;
		}
		const auto &answer = *it;
		const auto type = answer.value("type", "");
		if (type == "noul" && answer.contains("noul") && answer["noul"].is_number()) {
			output.SetValue(j, row, Value::BOOLEAN(answer["noul"].get<double>() >= noul_threshold));
		} else if (type == "choice" && answer.contains("choice") && answer["choice"].is_string()) {
			output.SetValue(j, row, Value(answer["choice"].get<std::string>()));
		} else {
			FlatVector::SetNull(output.data[j], row, true);
		}
	}
}

void JevPredictor::PredictChunk(ClientContext &client, DataChunk &input, DataChunk &output, const idx_t rows,
                                const PredictInfo &info, unique_ptr<PredictStats> &stats) {
	const auto begin = std::chrono::steady_clock::now();

	for (const auto &col_name : info.result_set_names) {
		const bool known = std::any_of(questions.begin(), questions.end(),
		                               [&](const JevQuestion &q) { return StringUtil::CIEquals(q.name, col_name); });
		if (!known) {
			throw InternalException("Jev predictor has no question for output column `%s`", col_name);
		}
	}

	// Identical states are evaluated once; the answer is fanned out to every row that shares it.
	std::map<std::string, std::vector<idx_t>> state_rows;
	std::vector<std::pair<std::string, nlohmann::json>> pending;
	for (idx_t i = 0; i < rows; i++) {
		auto state = BuildState(input, i, info);
		auto key = state.dump();
		if (auto hit = cache.find(key); use_cache && hit != cache.end()) {
			PopulateRow(nlohmann::json::parse(hit->second), i, output, info);
			continue;
		}
		auto &members = state_rows[key];
		if (members.empty()) {
			pending.emplace_back(key, std::move(state));
		}
		members.push_back(i);
	}

	JEV_LOG("Jev rows: " + std::to_string(rows) + ", requests: " + std::to_string(pending.size()) +
	        ", threads: " + std::to_string(n_threads) + "\n");

	idx_t total_calls = 0, total_in = 0, total_out = 0, failed = 0;
	for (idx_t wave = 0; wave < pending.size(); wave += n_threads) {
		const idx_t wave_end = std::min<idx_t>(wave + n_threads, pending.size());
		std::vector<std::future<JevResult>> futures;
		futures.reserve(wave_end - wave);
		for (idx_t k = wave; k < wave_end; k++) {
			futures.push_back(std::async(std::launch::async, &JevPredictor::Evaluate, this, std::cref(pending[k].second)));
		}
		for (idx_t k = wave; k < wave_end; k++) {
			const auto result = futures[k - wave].get();
			total_calls += result.n_calls;
			total_in += result.in_tokens;
			total_out += result.out_tokens;

			const auto &key = pending[k].first;
			if (result.success && use_cache) {
				cache[key] = result.answers.dump();
			}
			if (!result.success) {
				failed++;
			}
			for (const idx_t row : state_rows[key]) {
				if (result.success) {
					PopulateRow(result.answers, row, output, info);
				} else {
					PromptUtil::fill_null(row, output, info);
				}
			}
		}
	}

	const auto total_time =
	    std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - begin).count();
	std::cout << "Jev calls: " << total_calls << " (failed requests: " << failed << "), input tokens: " << total_in
	          << ", time (s): " << total_time * 1.0 / 1000000 << "\n";

	stats->predict += total_time;
	stats->llm_calls += total_calls;
	stats->inputs_used += total_in;
	stats->outputs_used += total_out;
	stats->tokens_used += total_in + total_out;
}

void JevPredictor::PredictJoin(ClientContext &client, DataChunk &input, DataChunk &output, const idx_t rows,
                               const idx_t n_left_cols, const PredictInfo &info, unique_ptr<PredictStats> &stats) {
	// Each input row is one candidate (left, right) pair; its state carries both sides, so a join
	// predicate is a per-pair noul.
	PredictChunk(client, input, output, rows, info, stats);
}

vector<string> JevPredictor::PredictString(ClientContext &client, vector<string> &input, const PredictInfo &info) {
	throw NotImplementedException("The Jev (TypeSafe) predictor does not support AGG LLM (free-text) prompts");
}

void JevPredictor::ScanChunk(ClientContext &client, DataChunk &output, const PredictInfo &info,
                             unique_ptr<PredictStats> &stats) {
	throw NotImplementedException("The Jev (TypeSafe) predictor does not support table generation prompts");
}

} // namespace duckdb
