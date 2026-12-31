// http_proto.h — Static MIME/path safety, auth, nlohmann::json OpenAI request parsing,
// SSE chunk/response serialization, and streaming StopFilter holdback.
#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include <json.hpp>

#include "engine/sampler.h"
#include "tokenizer/chat.h"

namespace httplib {
struct Request;
} // namespace httplib

namespace nc {

// Streaming & non-streaming stop-sequence holdback filter:
// Holds back at most (max_stop_len - 1) trailing bytes so stop sequences NEVER leak over SSE or final content.
struct StopFilter {
    std::vector<std::string> stops;
    size_t max_len = 0;
    std::string pending;
    bool hit = false;

    explicit StopFilter(std::vector<std::string> s = {}) : stops(std::move(s)) {
        for (const auto& st : stops) max_len = std::max(max_len, st.size());
    }

    std::string push(std::string_view piece) {
        if (hit || piece.empty()) return {};
        if (stops.empty()) return std::string(piece);
        pending.append(piece.data(), piece.size());
        size_t best_pos = std::string::npos;
        for (const auto& st : stops) {
            if (st.empty()) continue;
            size_t pos = pending.find(st);
            if (pos != std::string::npos && pos < best_pos) best_pos = pos;
        }
        if (best_pos != std::string::npos) {
            hit = true;
            std::string emit = pending.substr(0, best_pos);
            pending.clear();
            return emit;
        }
        const size_t keep = max_len > 1 ? (max_len - 1) : 0;
        if (pending.size() <= keep) return {};
        size_t n_emit = pending.size() - keep;
        // A byte-based stop window may land inside a UTF-8 character.
        while (n_emit && n_emit < pending.size() && (pending[n_emit] & 0xc0) == 0x80) --n_emit;
        std::string emit = pending.substr(0, n_emit);
        pending.erase(0, n_emit);
        return emit;
    }

    std::string flush() {
        if (hit) {
            pending.clear();
            return {};
        }
        std::string out = std::move(pending);
        pending.clear();
        return out;
    }
};

// Path & static asset safety helpers
std::string resolve_path(const std::string& root_dir, const std::string& p);
std::string find_data_file(const std::string& exe_d, const std::string& root_d, const std::string& name);
bool read_file_bytes(const std::string& path, std::string& out);
bool is_safe_rel_path(const std::string& p);
const char* mime_for_path(const std::string& p);
bool resolve_static_asset(const std::string& req_path,
                          const std::string& svelte_dir,
                          const std::string& web_dir,
                          std::string& out_full_path,
                          bool& out_immutable);

// Auth helpers
bool check_api_auth_headers(std::string_view authorization,
                            std::string_view x_api_key,
                            const std::string& api_key);
bool check_api_auth(const httplib::Request& req, const std::string& api_key);

// OpenAI request parsing (nlohmann::json)
struct ChatCompletionRequest {
    std::vector<ChatMessage> msgs;
    std::string effort;
    std::string tools_json;
    SamplerParams sp;
    int max_new = 4096;
    bool stream = false;
    bool include_usage = false;
    std::vector<std::string> stops;
};

struct TextCompletionRequest {
    std::string prompt;
    SamplerParams sp;
    int max_new = 4096;
    bool stream = false;
    bool include_usage = false;
    std::vector<std::string> stops;
};

struct TokenizeRequest {
    bool is_text = false;
    std::string text;
    bool add_bos = false;
    std::vector<ChatMessage> msgs;
    std::string effort;
    std::string tools_json;
    bool return_tokens = false;
};

std::string normalize_effort(const std::string& raw, const std::string& fallback);
bool parse_messages_json(const nlohmann::json& jmsgs, std::vector<ChatMessage>& out, std::string& err);
void normalize_chat_messages(std::vector<ChatMessage>& msgs);
void merge_consecutive_user_messages(std::vector<ChatMessage>& msgs);
bool parse_chat_completion_request(const std::string& body,
                                   const std::string& def_effort,
                                   int def_max_tokens,
                                   u64 seed_fallback,
                                   bool vision_enabled,
                                   ChatCompletionRequest& out,
                                   std::string& err);
bool parse_text_completion_request(const std::string& body,
                                   int def_max_tokens,
                                   u64 seed_fallback,
                                   TextCompletionRequest& out,
                                   std::string& err);
bool parse_tokenize_request(const std::string& body,
                            const std::string& def_effort,
                            TokenizeRequest& out,
                            std::string& err);

// OpenAI JSON & SSE serialization (nlohmann::json — zero manual string concatenation)
std::string dump_json_safe(const nlohmann::json& j);
std::string make_error_json(const std::string& message, const std::string& type = "");
nlohmann::json make_usage_json(int n_prompt, int n_gen, int n_cached);
std::string format_sse_data(const nlohmann::json& j);

nlohmann::json make_chat_chunk_json(const std::string& cid, long long created,
                                    const std::string& model_name, const std::string& sys_fp,
                                    const nlohmann::json& delta,
                                    const std::string* finish_reason = nullptr,
                                    bool include_sys_fp = true);
nlohmann::json make_chat_usage_chunk_json(const std::string& cid, long long created,
                                          const std::string& model_name, const std::string& sys_fp,
                                          int n_prompt, int n_gen, int n_cached);
nlohmann::json make_chat_completion_json(const std::string& cid, long long created,
                                         const std::string& model_name, const std::string& sys_fp,
                                         const OutputParser::Result& parsed,
                                         const std::string& finish_reason,
                                         int n_prompt, int n_gen, int n_cached);

nlohmann::json make_text_completion_chunk_json(const std::string& cid, long long created,
                                               const std::string& model_name, const std::string& sys_fp,
                                               const std::string& text,
                                               const std::string* finish_reason = nullptr);
nlohmann::json make_text_completion_usage_chunk_json(const std::string& cid, long long created,
                                                     const std::string& model_name, const std::string& sys_fp,
                                                     int n_prompt, int n_gen, int n_cached);
nlohmann::json make_text_completion_json(const std::string& cid, long long created,
                                         const std::string& model_name, const std::string& sys_fp,
                                         const std::string& text,
                                         const std::string& finish_reason,
                                         int n_prompt, int n_gen, int n_cached);

// Stateful SSE delta formatter for /v1/chat/completions:
// Coalesces adjacent deltas and buffers multi-token function.name pieces so the opening
// tool_calls chunk always carries the complete function name.
struct SseDeltaFormatter {
    std::string cid;
    long long created = 0;
    std::string model_name;
    std::string sys_fp;
    int pending_tool_idx = -1;
    int active_tool_idx = -1;  // parser index of the last nonempty tool name
    int emitted_tools = 0;
    std::string pending_tool_name;

    SseDeltaFormatter(std::string id, long long ts, std::string model, std::string fp)
        : cid(std::move(id)), created(ts), model_name(std::move(model)), sys_fp(std::move(fp)) {}

    std::string format_opening_chunk() const;
    std::string format_deltas(const std::vector<OutputParser::Delta>& deltas, bool flush_final = false);
    std::string format_finish_chunks(const std::string& finish_reason, bool include_usage,
                                     int n_prompt, int n_gen, int n_cached) const;

private:
    void append_chunk(std::string& wire, const nlohmann::json& delta) const;
    void flush_pending_tool(std::string& wire, bool empty_args_fallback);
};

} // namespace nc
