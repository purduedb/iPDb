if(POLICY CMP0063)
    cmake_policy(SET CMP0063 NEW)
endif()

# Reuses the HTTPS client of the LLM API predictor (`OpenAI` in llm_api/include).
include_directories(include ../llm_api/include ${DUCKDB_MODULE_BASE_DIR}/third_party/httplib)

add_library(duckdb_jev STATIC
        jev.cpp)

target_link_libraries(duckdb_jev duckdb_llm_api)

target_include_directories(
  duckdb_jev
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)

set_target_properties(duckdb_jev PROPERTIES EXPORT_NAME duckdb_jev)

install(TARGETS duckdb_jev
        EXPORT "${DUCKDB_EXPORT_SET}"
        LIBRARY DESTINATION "${INSTALL_LIB_DIR}"
        ARCHIVE DESTINATION "${INSTALL_LIB_DIR}")

disable_target_warnings(duckdb_jev)
