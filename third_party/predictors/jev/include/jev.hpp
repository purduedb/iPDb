#pragma once

#include <string>
#include <memory>

#include "duckdb/common/types/vector.hpp"
#include "duckdb/execution/operator/projection/physical_predict.hpp"
#include "../../common/common.hpp"

namespace duckdb {

class OpenAI;

// One TypeSafe question derived from an output placeholder of the prompt.
//   {name BOOLEAN}               -> "noul"   question, answer thresholded to a BOOLEAN
//   {name VARCHAR[opt1, opt2]}   -> "choice" question, answer is the selected option
struct JevQuestion {
	std::string name;
	LogicalTypeId type;
	std::vector<std::string> options; // choice options, empty for noul
	nlohmann::json instructions;

	bool IsNoul() const {
		return type == LogicalTypeId::BOOLEAN;
	}
};

struct JevResult {
	bool success = false;
	idx_t n_calls = 0;
	idx_t in_tokens = 0;
	idx_t out_tokens = 0;
	nlohmann::json answers;
};

// Predictor backed by TypeSafe's System One API (Jev model, https://docs.typesafe.ai/api).
// Each row is sent as one `state` (an object of its input columns) and every output column of the
// prompt becomes one typed question of that request.
class JevPredictor : public Predictor {
public:
	static constexpr const char *DEFAULT_BASE_API = "https://api.typesafe.ai/v1/";
	static constexpr const char *ENDPOINT = "systemone";

	std::string prompt;
	std::string base_api;
	std::string secret;

	idx_t n_threads;
	idx_t max_retries;
	double noul_threshold;

private:
	unique_ptr<OpenAI> api;
	std::vector<JevQuestion> questions;

public:
	JevPredictor(std::string prompt, std::string base_api, std::string secret);
	~JevPredictor() override;

	// True when the model should be served by the TypeSafe API rather than an OpenAI-compatible one.
	static bool IsJevModel(const std::string &model_path, const std::string &base_api);

public:
	void Config(const ClientContext &context, const case_insensitive_map_t<Value> &options) override;
	void Load(ClientContext &client, const std::string &path, unique_ptr<PredictStats> &stats) override;
	void PredictChunk(ClientContext &client, DataChunk &input, DataChunk &output, const idx_t rows,
	                  const PredictInfo &info, unique_ptr<PredictStats> &stats) override;
	void PredictJoin(ClientContext &client, DataChunk &input, DataChunk &output, const idx_t rows,
	                 const idx_t n_left_cols, const PredictInfo &info, unique_ptr<PredictStats> &stats) override;
	vector<string> PredictString(ClientContext &client, vector<string> &input, const PredictInfo &info) override;
	void ScanChunk(ClientContext &client, DataChunk &output, const PredictInfo &info,
	               unique_ptr<PredictStats> &stats) override;

private:
	void ParseQuestions();
	nlohmann::json BuildState(const DataChunk &input, idx_t row, const PredictInfo &info) const;
	JevResult Evaluate(const nlohmann::json &state) const;
	void PopulateRow(const nlohmann::json &answers, idx_t row, DataChunk &output, const PredictInfo &info) const;
};

} // namespace duckdb
