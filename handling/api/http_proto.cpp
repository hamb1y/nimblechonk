// http_proto.cpp — Static asset safety, auth, nlohmann::json OpenAI request parsing,
// and SSE / JSON response serialization (zero raw POSIX sockets, zero manual JSON concat).
#include "api/http_proto.h"

#ifdef __linux__
#ifndef CPPHTTPLIB_SEND_FLAGS
#define CPPHTTPLIB_SEND_FLAGS MSG_NOSIGNAL
#endif
#endif
#include <httplib.h>

#include <cmath>
#include <climits>
#include <limits>
#include <stdexcept>

#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "load/json.h"
#include "vision/img_decode.h"

namespace nc {
namespace {

using nljson = nlohmann::json;
using nlordered = nlohmann::ordered_json;

template <typename J>
std::string j_string_or(const J& obj, const char* key, const std::string& fallback) {
    auto it = obj.find(key);
    if (it != obj.end() && it->is_string()) return it->template get<std::string>();
    return fallback;
}

template <typename J>
bool j_bool_or(const J& obj, const char* key, bool fallback) {
    auto it = obj.find(key);
    if (it != obj.end() && it->is_boolean()) return it->template get<bool>();
    return fallback;
}

std::string request_effort(const nlordered& j, const std::string& fallback) {
    if (!j_bool_or(j, "enable_thinking", true)) return "none";
    auto kwargs = j.find("chat_template_kwargs");
    if (kwargs != j.end() && !j_bool_or(*kwargs, "enable_thinking", true)) return "none";
    auto reasoning = j.find("reasoning");
    auto nested = reasoning == j.end() ? fallback : j_string_or(*reasoning, "effort", fallback);
    return normalize_effort(j_string_or(j, "reasoning_effort", nested), fallback);
}

template <typename J>
void parse_stops_tmpl(const J& j, std::vector<std::string>& stops) {
    auto it = j.find("stop");
    if (it == j.end() || it->is_null()) return;
    if (it->is_string()) {
        const std::string s = it->template get<std::string>();
        if (!s.empty()) stops.push_back(s);
    } else if (it->is_array()) {
        for (const auto& el : *it) {
            if (el.is_string()) {
                const std::string s = el.template get<std::string>();
                if (!s.empty()) stops.push_back(s);
            }
        }
    }
}

template <typename J>
void parse_generation_options(const J& j, u64 seed_fallback, SamplerParams& sp, int& max_new) {
    auto number = [&](const char* key, double fallback, double lo, double hi) {
        auto it = j.find(key);
        if (it == j.end() || it->is_null()) return fallback;
        if (!it->is_number()) throw std::invalid_argument(std::string(key) + " must be numeric");
        double value = it->template get<double>();
        if (!std::isfinite(value) || value < lo || value > hi)
            throw std::invalid_argument(std::string(key) + " is outside the supported range");
        return value;
    };
    auto integer = [&](const char* key, int fallback, int lo, int hi) {
        auto it = j.find(key);
        if (it == j.end() || it->is_null()) return fallback;
        if (!it->is_number_integer() || *it < lo || *it > hi ||
            (it->is_number_unsigned() && it->template get<u64>() > static_cast<u64>(hi)))
            throw std::invalid_argument(std::string(key) + " must be an integer in the supported range");
        return it->template get<int>();
    };
    sp.temperature = (f32)number("temperature", 0.6, 0, std::numeric_limits<f32>::max());
    sp.top_p = (f32)number("top_p", 1, 0, 1);
    if (sp.top_p <= 0) throw std::invalid_argument("top_p must be positive");
    sp.min_p = (f32)number("min_p", 0.005, 0, 1);
    sp.top_k = integer("top_k", 0, 0, INT_MAX);
    integer("n", 1, 1, 1);
    sp.seed = seed_fallback;
    auto seed = j.find("seed");
    if (seed != j.end() && !seed->is_null()) {
        if (!seed->is_number_integer()) throw std::invalid_argument("seed must be an integer");
        sp.seed = seed->template get<u64>();
    }
    int limit = integer("max_completion_tokens", integer("max_tokens", max_new, INT_MIN, INT_MAX), INT_MIN, INT_MAX);
    if (limit > 0) max_new = limit;
}

template <typename J>
bool parse_messages_tmpl(const J& jmsgs, std::vector<ChatMessage>& out, std::string& err) {
    if (!jmsgs.is_array() || jmsgs.empty()) {
        err = "messages must be a non-empty array";
        return false;
    }
    for (const auto& jm : jmsgs) {
        if (!jm.is_object()) {
            err = "message must be an object";
            return false;
        }
        ChatMessage m;
        m.index = static_cast<int>(out.size());
        m.role = j_string_or(jm, "role", "");
        if (m.role == "developer") m.role = "system";

        auto jc = jm.find("content");
        if (jc != jm.end() && !jc->is_null()) {
            if (jc->is_string()) {
                m.content = jc->template get<std::string>();
            } else if (jc->is_array()) {
                bool saw_image = false;
                for (const auto& p : *jc) {
                    if (!p.is_object()) continue;
                    const std::string ptype = j_string_or(p, "type", "");
                    if (m.role != "user" && m.role != "tool" && (ptype == "image" || ptype == "image_url" || ptype == "input_image")) {
                        err = "image parts are only supported in user messages or tool results";
                        return false;
                    }
                    if (ptype == "text" || ptype == "input_text") {
                        const std::string t = j_string_or(p, "text", "");
                        m.content += t;
                        if (!t.empty()) {
                            ContentPart cp;
                            cp.kind = ContentPart::TEXT;
                            cp.text = t;
                            m.parts.push_back(std::move(cp));
                        }
                    } else if (ptype == "image_url" || ptype == "input_image") {
                        std::string url;
                        auto ju = p.find("image_url");
                        if (ju != p.end()) {
                            if (ju->is_string()) url = ju->template get<std::string>();
                            else if (ju->is_object()) url = j_string_or(*ju, "url", "");
                        } else {
                            url = j_string_or(p, "url", "");
                        }
                        if (url.empty()) {
                            err = "image_url part is missing url";
                            return false;
                        }
                        ContentPart cp;
                        cp.kind = ContentPart::IMAGE;
                        if (!vision::parse_data_url(url, cp.mime, cp.image, &err)) return false;
                        if (!vision::image_container_ok(cp.image.data(), cp.image.size(), &err)) return false;
                        cp.hash = vision::content_hash64(cp.image.data(), cp.image.size());
                        m.parts.push_back(std::move(cp));
                        saw_image = true;
                    } else if (ptype == "image") {
                        auto src = p.find("source");
                        if (src == p.end() || !src->is_object() || j_string_or(*src, "type", "") != "base64") {
                            err = "image part requires base64 source";
                            return false;
                        }
                        ContentPart cp;
                        cp.kind = ContentPart::IMAGE;
                        cp.mime = j_string_or(*src, "media_type", "image/png");
                        if (!vision::base64_decode(j_string_or(*src, "data", ""), cp.image, &err)) return false;
                        if (!vision::image_container_ok(cp.image.data(), cp.image.size(), &err)) return false;
                        cp.hash = vision::content_hash64(cp.image.data(), cp.image.size());
                        m.parts.push_back(std::move(cp));
                        saw_image = true;
                    }
                }
                if (!saw_image) m.parts.clear();
            }
        }

        m.reasoning = j_string_or(jm, "reasoning_content", j_string_or(jm, "reasoning", ""));
        auto jtc = jm.find("tool_calls");
        if (jtc != jm.end() && jtc->is_array()) {
            for (const auto& tc : *jtc) {
                if (!tc.is_object()) continue;
                auto fn = tc.find("function");
                if (fn != tc.end() && fn->is_object()) {
                    std::string args = "{}";
                    auto ja = fn->find("arguments");
                    if (ja != fn->end()) {
                        if (ja->is_string()) args = ja->template get<std::string>();
                        else if (!ja->is_null()) {
                            const auto raw = ja->dump();
                            SoftErrors guard;
                            args = json_canonical(Json::parse(raw.data(), raw.size()));
                        }
                    }
                    m.tool_calls.push_back({j_string_or(*fn, "name", ""), std::move(args)});
                }
            }
        }
        out.push_back(std::move(m));
    }
    return true;
}

// Preserves exact caller key order via nlohmann::ordered_json and delegates validation +
// Python-compatible canonical formatting to chat.cpp so [AVAILABLE_TOOLS] tokens stay bit-identical.
bool parse_tools_canonical(const nlordered& j, std::string& tools_json, std::string& err) {
    if (j_string_or(j, "tool_choice", "") == "none") return true;
    auto jt = j.find("tools");
    if (jt == j.end() || jt->is_null() || !jt->is_array() || jt->empty()) return true;
    const std::string raw = jt->dump(-1, ' ', false, nlordered::error_handler_t::replace);
    SoftErrors se;
    Json core_tools = Json::parse(raw.data(), raw.size());
    std::string te = tools_error(core_tools);
    if (!te.empty()) {
        err = std::move(te);
        return false;
    }
    tools_json = tools_json_canonical(core_tools);
    return true;
}

bool contains_ci(std::string_view hay, std::string_view needle) {
    if (needle.size() > hay.size()) return false;
    for (size_t i = 0; i + needle.size() <= hay.size(); ++i) {
        bool match = true;
        for (size_t k = 0; k < needle.size(); ++k) {
            if (tolower((unsigned char)hay[i + k]) != tolower((unsigned char)needle[k])) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

} // namespace

std::string resolve_path(const std::string& root_dir, const std::string& p) {
    if (p.empty()) return p;
    if (p[0] == '/') return p;
    return root_dir + "/" + p;
}

std::string find_data_file(const std::string& exe_d, const std::string& root_d, const std::string& name) {
    const std::vector<std::string> cands = {
        root_d + "/data/" + name,
        exe_d + "/data/" + name,
        root_d + "/assets/" + name,
        exe_d + "/assets/" + name,
        exe_d + "/" + name,
    };
    for (const auto& c : cands) {
        if (file_exists(c)) return c;
    }
    return "";
}

bool read_file_bytes(const std::string& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return ifs.good() || ifs.eof();
}

bool is_safe_rel_path(const std::string& p) {
    if (p.empty() || p[0] != '/') return false;
    if (p.find("..") != std::string::npos) return false;
    if (p.find('\\') != std::string::npos) return false;
    if (contains_ci(p, "%2e") || contains_ci(p, "%2f") || contains_ci(p, "%5c") || contains_ci(p, "%00")) {
        return false;
    }
    for (unsigned char c : p) {
        if (c < 0x20 || c == 0x7f) return false;
    }
    return true;
}

const char* mime_for_path(const std::string& p) {
    size_t dot = p.find_last_of('.');
    if (dot == std::string::npos) return "application/octet-stream";
    std::string ext = p.substr(dot);
    for (char& c : ext) c = (char)tolower((unsigned char)c);
    if (ext == ".html") return "text/html; charset=utf-8";
    if (ext == ".js" || ext == ".mjs") return "application/javascript; charset=utf-8";
    if (ext == ".css") return "text/css; charset=utf-8";
    if (ext == ".json" || ext == ".map") return "application/json; charset=utf-8";
    if (ext == ".svg") return "image/svg+xml";
    if (ext == ".woff2") return "font/woff2";
    if (ext == ".woff") return "font/woff";
    if (ext == ".png") return "image/png";
    if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
    if (ext == ".webp") return "image/webp";
    if (ext == ".ico") return "image/x-icon";
    if (ext == ".txt") return "text/plain; charset=utf-8";
    return "application/octet-stream";
}

bool resolve_static_asset(const std::string& req_path,
                          const std::string& svelte_dir,
                          const std::string& web_dir,
                          std::string& out_full_path,
                          bool& out_immutable) {
    out_full_path.clear();
    out_immutable = false;
    if (!is_safe_rel_path(req_path)) return false;

    const bool has_svelte = !svelte_dir.empty() && file_exists(svelte_dir + "/index.html");
    const std::string& ui_root = has_svelte ? svelte_dir : web_dir;
    if (ui_root.empty()) return false;

    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path canon_root = fs::weakly_canonical(fs::path(ui_root), ec);
    if (ec || canon_root.empty()) return false;

    auto inside_root = [&](const fs::path& cand) -> bool {
        std::error_code ec2;
        fs::path canon = fs::weakly_canonical(cand, ec2);
        if (ec2) return false;
        auto root_it = canon_root.begin();
        auto cand_it = canon.begin();
        for (; root_it != canon_root.end(); ++root_it, ++cand_it) {
            if (cand_it == canon.end() || *root_it != *cand_it) return false;
        }
        return true;
    };

    const std::string rel = (req_path == "/") ? "/index.html" : req_path;
    fs::path direct = canon_root / fs::path(rel.substr(1));
    if (inside_root(direct) && fs::is_regular_file(direct, ec) && !ec) {
        out_full_path = direct.string();
        out_immutable = (rel.rfind("/_app/immutable/", 0) == 0 || rel.rfind("/fonts/", 0) == 0);
        return true;
    }

    if (rel.find('.') == std::string::npos) {
        fs::path fallback = canon_root / "index.html";
        if (inside_root(fallback) && fs::is_regular_file(fallback, ec) && !ec) {
            out_full_path = fallback.string();
            out_immutable = false;
            return true;
        }
    }
    return false;
}

bool check_api_auth_headers(std::string_view authorization,
                            std::string_view x_api_key,
                            const std::string& api_key) {
    if (api_key.empty()) return true;
    if (!authorization.empty()) {
        if (authorization.size() > 7 &&
            contains_ci(authorization.substr(0, 7), "Bearer ") &&
            authorization.substr(7) == api_key) {
            return true;
        }
        if (authorization == api_key) return true;
    }
    if (!x_api_key.empty() && x_api_key == api_key) return true;
    return false;
}

bool check_api_auth(const httplib::Request& req, const std::string& api_key) {
    if (api_key.empty()) return true;
    const std::string auth = req.get_header_value("Authorization");
    const std::string xkey = req.get_header_value("X-API-Key");
    return check_api_auth_headers(auth, xkey, api_key);
}

std::string normalize_effort(const std::string& raw, const std::string& fallback) {
    std::string level = raw;
    for (char& c : level) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (level == "low" || level == "high" || level == "max" || level == "none") return level;
    if (level == "xhigh") return "max";
    if (level == "off") return "none";
    if (level == "minimal") return "low";
    if (level == "medium") return "high";
    return fallback;
}

bool parse_messages_json(const nljson& jmsgs, std::vector<ChatMessage>& out, std::string& err) {
    return parse_messages_tmpl(jmsgs, out, err);
}

namespace {

void append_user_into(ChatMessage& prev, ChatMessage& m) {
    if (!prev.parts.empty() || !m.parts.empty()) {
        if (prev.parts.empty() && !prev.content.empty()) {
            ContentPart cp;
            cp.kind = ContentPart::TEXT;
            cp.text = prev.content;
            prev.parts.push_back(std::move(cp));
        }
        if (!prev.parts.empty() && (!m.parts.empty() || !m.content.empty())) {
            ContentPart sep;
            sep.kind = ContentPart::TEXT;
            sep.text = "\n\n";
            prev.parts.push_back(std::move(sep));
        }
        if (!m.parts.empty()) {
            for (auto& p : m.parts) prev.parts.push_back(std::move(p));
        } else if (!m.content.empty()) {
            ContentPart cp;
            cp.kind = ContentPart::TEXT;
            cp.text = m.content;
            prev.parts.push_back(std::move(cp));
        }
    }
    if (!prev.content.empty() && !m.content.empty()) prev.content += "\n\n";
    prev.content += m.content;
}

void append_assistant_into(ChatMessage& prev, ChatMessage& m) {
    if (!m.reasoning.empty()) {
        if (!prev.reasoning.empty()) prev.reasoning += "\n\n";
        prev.reasoning += m.reasoning;
    }
    if (!m.content.empty()) {
        if (!prev.content.empty()) prev.content += "\n\n";
        prev.content += m.content;
    }
    for (auto& tc : m.tool_calls) {
        prev.tool_calls.push_back(std::move(tc));
    }
}

void merge_adjacent_roles(std::vector<ChatMessage>& msgs) {
    std::vector<ChatMessage> merged;
    merged.reserve(msgs.size());
    for (auto& m : msgs) {
        if (!merged.empty() && merged.back().role == "user" && m.role == "user") {
            append_user_into(merged.back(), m);
        } else if (!merged.empty() && merged.back().role == "assistant" &&
                   merged.back().tool_calls.empty() && m.role == "assistant") {
            append_assistant_into(merged.back(), m);
        } else {
            merged.push_back(std::move(m));
        }
    }
    msgs = std::move(merged);
}

} // namespace

void merge_consecutive_user_messages(std::vector<ChatMessage>& msgs) {
    std::vector<ChatMessage> merged;
    merged.reserve(msgs.size());
    for (auto& m : msgs) {
        if (!merged.empty() && merged.back().role == "user" && m.role == "user") {
            append_user_into(merged.back(), m);
        } else {
            merged.push_back(std::move(m));
        }
    }
    msgs = std::move(merged);
}

void normalize_chat_messages(std::vector<ChatMessage>& msgs) {
    if (msgs.empty()) return;

    // STRICT BIT-IDENTITY FAST PATH:
    // If the conversation is already valid under Mistral v15 chat_error(), return with zero mutations
    // so Radix KV cache prefixes remain 100% bit-identical.
    if (chat_error(msgs, "low").empty()) return;

    // Do not mask unknown roles or non-assistant reasoning/tool_calls; let chat_error() reject them.
    for (const auto& m : msgs) {
        if (m.role != "system" && m.role != "user" && m.role != "assistant" && m.role != "tool") return;
        if (m.role != "assistant" && (!m.reasoning.empty() || !m.tool_calls.empty())) return;
    }

    // 1. Merge consecutive leading system messages into msgs[0], and convert any mid-conversation
    //    system message into a user message (keeps msgs[0] system prompt KV prefix intact!).
    {
        std::vector<ChatMessage> out;
        out.reserve(msgs.size());
        bool seen_non_system = false;
        for (auto& m : msgs) {
            if (m.role == "system") {
                if (!seen_non_system) {
                    if (!out.empty() && out.back().role == "system") {
                        if (!out.back().content.empty() && !m.content.empty()) out.back().content += "\n\n";
                        out.back().content += m.content;
                    } else {
                        out.push_back(std::move(m));
                    }
                } else {
                    m.role = "user";
                    out.push_back(std::move(m));
                }
            } else {
                seen_non_system = true;
                out.push_back(std::move(m));
            }
        }
        msgs = std::move(out);
    }

    // 2. Convert orphan tool results (not preceded by an assistant message with tool_calls in the
    //    current tool group) into user messages so alternation never breaks after compaction.
    for (size_t i = 0; i < msgs.size(); ++i) {
        if (msgs[i].role != "tool") continue;
        size_t k = i;
        while (k > 0 && msgs[k - 1].role == "tool") --k;
        const bool has_caller = (k > 0 && msgs[k - 1].role == "assistant" && !msgs[k - 1].tool_calls.empty());
        if (!has_caller) {
            msgs[i].role = "user";
        }
    }

    // 3. Merge consecutive user messages (preserving all multimodal parts) and consecutive plain
    //    assistant messages (including plain assistant followed by assistant with tool_calls).
    merge_adjacent_roles(msgs);

    // 4. Drop empty trailing assistant messages (content, reasoning, and tool_calls all empty).
    while (!msgs.empty() && msgs.back().role == "assistant" &&
           msgs.back().content.empty() && msgs.back().reasoning.empty() && msgs.back().tool_calls.empty()) {
        msgs.pop_back();
    }

    // 5. If the first message after the optional leading system message is not a user message
    //    (e.g., compaction summary rendered as an assistant turn), anchor it with an empty user turn.
    const size_t first_non_sys = (!msgs.empty() && msgs[0].role == "system") ? 1 : 0;
    if (first_non_sys < msgs.size() && msgs[first_non_sys].role != "user") {
        ChatMessage anchor;
        anchor.role = "user";
        anchor.content = "";
        anchor.index = msgs[first_non_sys].index;
        msgs.insert(msgs.begin() + (ptrdiff_t)first_non_sys, std::move(anchor));
    }

}

bool parse_chat_completion_request(const std::string& body,
                                   const std::string& def_effort,
                                   int def_max_tokens,
                                   u64 seed_fallback,
                                   bool vision_enabled,
                                   ChatCompletionRequest& out,
                                   std::string& err) {
    out = ChatCompletionRequest{};
    out.effort = def_effort;
    out.max_new = def_max_tokens;
    err.clear();
    try {
        nlordered j = nlordered::parse(body);
        if (!j.is_object() || !j.contains("messages")) {
            err = "missing messages";
            return false;
        }
        if (!parse_messages_tmpl(j.at("messages"), out.msgs, err)) return false;
        normalize_chat_messages(out.msgs);
        if (chat_has_images(out.msgs) && !vision_enabled) {
            err = "image input received, but this checkpoint has no vision_encoder weights (run tools/ncx_fetch_vision.py to add vision.safetensors)";
            return false;
        }
        out.effort = request_effort(j, def_effort);
        if (!parse_tools_canonical(j, out.tools_json, err)) return false;

        std::string ce = chat_error(out.msgs, out.effort);
        if (!ce.empty()) {
            err = std::move(ce);
            return false;
        }

        parse_generation_options(j, seed_fallback, out.sp, out.max_new);

        out.stream = j_bool_or(j, "stream", false);
        auto jso = j.find("stream_options");
        if (jso != j.end() && jso->is_object()) {
            out.include_usage = j_bool_or(*jso, "include_usage", false);
        }
        parse_stops_tmpl(j, out.stops);
        return true;
    } catch (const std::exception& ex) {
        err = (ex.what() && ex.what()[0]) ? ex.what() : "invalid JSON";
        return false;
    } catch (...) {
        err = "invalid JSON";
        return false;
    }
}

bool parse_text_completion_request(const std::string& body,
                                   int def_max_tokens,
                                   u64 seed_fallback,
                                   TextCompletionRequest& out,
                                   std::string& err) {
    out = TextCompletionRequest{};
    out.max_new = def_max_tokens;
    err.clear();
    try {
        nljson j = nljson::parse(body);
        if (!j.is_object() || !j.contains("prompt") || !j.at("prompt").is_string()) {
            err = "prompt must be a string";
            return false;
        }
        out.prompt = j.at("prompt").get<std::string>();
        parse_generation_options(j, seed_fallback, out.sp, out.max_new);
        out.stream = j_bool_or(j, "stream", false);
        auto jso = j.find("stream_options");
        if (jso != j.end() && jso->is_object()) {
            out.include_usage = j_bool_or(*jso, "include_usage", false);
        }
        parse_stops_tmpl(j, out.stops);
        return true;
    } catch (const std::exception& ex) {
        err = (ex.what() && ex.what()[0]) ? ex.what() : "invalid JSON";
        return false;
    } catch (...) {
        err = "invalid JSON";
        return false;
    }
}

bool parse_tokenize_request(const std::string& body,
                            const std::string& def_effort,
                            TokenizeRequest& out,
                            std::string& err) {
    out = TokenizeRequest{};
    out.effort = def_effort;
    err.clear();
    try {
        nlordered j = nlordered::parse(body);
        if (!j.is_object()) {
            err = "body must be a JSON object";
            return false;
        }
        out.return_tokens = j_bool_or(j, "return_tokens", false);
        auto jt = j.find("text");
        if (jt != j.end() && jt->is_string()) {
            out.is_text = true;
            out.text = jt->get<std::string>();
            out.add_bos = j_bool_or(j, "add_bos", false);
            return true;
        }
        auto jm = j.find("messages");
        if (jm != j.end()) {
            out.is_text = false;
            if (!parse_messages_tmpl(*jm, out.msgs, err)) return false;
            normalize_chat_messages(out.msgs);
            out.effort = request_effort(j, def_effort);
            if (!parse_tools_canonical(j, out.tools_json, err)) return false;
            std::string ce = chat_error(out.msgs, out.effort);
            if (!ce.empty()) {
                err = std::move(ce);
                return false;
            }
            return true;
        }
        err = "provide either 'text' or 'messages'";
        return false;
    } catch (const std::exception& ex) {
        err = (ex.what() && ex.what()[0]) ? ex.what() : "invalid JSON";
        return false;
    } catch (...) {
        err = "invalid JSON";
        return false;
    }
}

std::string dump_json_safe(const nljson& j) {
    return j.dump(-1, ' ', false, nljson::error_handler_t::replace);
}

std::string make_error_json(const std::string& message, const std::string& type) {
    nljson err_obj = {{"message", message}};
    if (!type.empty()) err_obj["type"] = type;
    return dump_json_safe({{"error", std::move(err_obj)}});
}

nljson make_usage_json(int n_prompt, int n_gen, int n_cached) {
    return {
        {"prompt_tokens", n_prompt},
        {"completion_tokens", n_gen},
        {"total_tokens", n_prompt + n_gen},
        {"prompt_tokens_details", {{"cached_tokens", n_cached}}},
    };
}

std::string format_sse_data(const nljson& j) {
    return "data: " + dump_json_safe(j) + "\n\n";
}

nljson make_chat_chunk_json(const std::string& cid, long long created,
                            const std::string& model_name, const std::string& sys_fp,
                            const nljson& delta,
                            const std::string* finish_reason,
                            bool include_sys_fp) {
    nljson choice = {
        {"index", 0},
        {"delta", delta},
        {"finish_reason", finish_reason ? nljson(*finish_reason) : nljson(nullptr)},
    };
    nljson chunk = {
        {"id", cid},
        {"object", "chat.completion.chunk"},
        {"created", created},
        {"model", model_name},
        {"choices", nljson::array({std::move(choice)})},
    };
    if (include_sys_fp) chunk["system_fingerprint"] = sys_fp;
    return chunk;
}

nljson make_chat_usage_chunk_json(const std::string& cid, long long created,
                                  const std::string& model_name, const std::string& sys_fp,
                                  int n_prompt, int n_gen, int n_cached) {
    return {
        {"id", cid},
        {"object", "chat.completion.chunk"},
        {"created", created},
        {"model", model_name},
        {"system_fingerprint", sys_fp},
        {"choices", nljson::array()},
        {"usage", make_usage_json(n_prompt, n_gen, n_cached)},
    };
}

nljson make_chat_completion_json(const std::string& cid, long long created,
                                 const std::string& model_name, const std::string& sys_fp,
                                 const OutputParser::Result& parsed,
                                 const std::string& finish_reason,
                                 int n_prompt, int n_gen, int n_cached) {
    nljson msg = {
        {"role", "assistant"},
        {"content", parsed.content},
    };
    if (!parsed.reasoning.empty()) {
        msg["reasoning_content"] = parsed.reasoning;
    }
    if (!parsed.tool_calls.empty()) {
        nljson tcs = nljson::array();
        for (size_t i = 0; i < parsed.tool_calls.size(); ++i) {
            tcs.push_back({
                {"id", "call_" + cid + "_" + std::to_string(i)},
                {"type", "function"},
                {"function", {
                    {"name", parsed.tool_calls[i].name},
                    {"arguments", parsed.tool_calls[i].arguments},
                }},
            });
        }
        msg["tool_calls"] = std::move(tcs);
    }
    return {
        {"id", cid},
        {"object", "chat.completion"},
        {"created", created},
        {"model", model_name},
        {"system_fingerprint", sys_fp},
        {"choices", nljson::array({
            {
                {"index", 0},
                {"message", std::move(msg)},
                {"finish_reason", finish_reason},
            },
        })},
        {"usage", make_usage_json(n_prompt, n_gen, n_cached)},
    };
}

nljson make_text_completion_chunk_json(const std::string& cid, long long created,
                                       const std::string& model_name, const std::string& sys_fp,
                                       const std::string& text,
                                       const std::string* finish_reason) {
    return {
        {"id", cid},
        {"object", "text_completion"},
        {"created", created},
        {"model", model_name},
        {"system_fingerprint", sys_fp},
        {"choices", nljson::array({
            {
                {"text", text},
                {"index", 0},
                {"finish_reason", finish_reason ? nljson(*finish_reason) : nljson(nullptr)},
            },
        })},
    };
}

nljson make_text_completion_usage_chunk_json(const std::string& cid, long long created,
                                             const std::string& model_name, const std::string& sys_fp,
                                             int n_prompt, int n_gen, int n_cached) {
    return {
        {"id", cid},
        {"object", "text_completion"},
        {"created", created},
        {"model", model_name},
        {"system_fingerprint", sys_fp},
        {"choices", nljson::array()},
        {"usage", make_usage_json(n_prompt, n_gen, n_cached)},
    };
}

nljson make_text_completion_json(const std::string& cid, long long created,
                                 const std::string& model_name, const std::string& sys_fp,
                                 const std::string& text,
                                 const std::string& finish_reason,
                                 int n_prompt, int n_gen, int n_cached) {
    return {
        {"id", cid},
        {"object", "text_completion"},
        {"created", created},
        {"model", model_name},
        {"system_fingerprint", sys_fp},
        {"choices", nljson::array({
            {
                {"text", text},
                {"index", 0},
                {"finish_reason", finish_reason},
            },
        })},
        {"usage", make_usage_json(n_prompt, n_gen, n_cached)},
    };
}

std::string SseDeltaFormatter::format_opening_chunk() const {
    return format_sse_data(make_chat_chunk_json(
        cid, created, model_name, sys_fp, nljson{{"role", "assistant"}}, nullptr, true));
}

void SseDeltaFormatter::append_chunk(std::string& wire, const nljson& delta) const {
    if (delta.is_null() || delta.empty()) return;
    wire += format_sse_data(make_chat_chunk_json(
        cid, created, model_name, sys_fp, delta));
}

void SseDeltaFormatter::flush_pending_tool(std::string& wire, bool empty_args_fallback) {
    if (pending_tool_idx < 0) return;
    const std::string full_name = strip_space(pending_tool_name);
    active_tool_idx = -1;
    if (!full_name.empty()) {
        active_tool_idx = pending_tool_idx;
        const int index = emitted_tools++;
        const char* init_args = empty_args_fallback ? "{}" : "";
        nljson delta = {
            {"tool_calls", nljson::array({
                {
                    {"index", index},
                    {"id", "call_" + cid + "_" + std::to_string(index)},
                    {"type", "function"},
                    {"function", {
                        {"name", full_name},
                        {"arguments", init_args},
                    }},
                },
            })},
        };
        append_chunk(wire, delta);
    }
    pending_tool_idx = -1;
    pending_tool_name.clear();
}

std::string SseDeltaFormatter::format_deltas(const std::vector<OutputParser::Delta>& deltas, bool flush_final) {
    if (deltas.empty() && !(flush_final && pending_tool_idx >= 0)) return {};

    std::vector<OutputParser::Delta> coalesced;
    coalesced.reserve(deltas.size());
    for (const auto& d : deltas) {
        if (d.text.empty()) continue;
        if (!coalesced.empty() &&
            coalesced.back().channel == d.channel &&
            coalesced.back().tool_index == d.tool_index &&
            (d.channel == OutputParser::CONTENT ||
             d.channel == OutputParser::REASONING ||
             d.channel == OutputParser::TOOL_NAME ||
             d.channel == OutputParser::TOOL_ARGS)) {
            coalesced.back().text += d.text;
        } else {
            coalesced.push_back(d);
        }
    }

    std::string wire;
    wire.reserve(256 * (coalesced.size() + 1));
    for (const auto& d : coalesced) {
        if (d.channel == OutputParser::TOOL_NAME) {
            if (pending_tool_idx >= 0 && d.tool_index != pending_tool_idx) {
                flush_pending_tool(wire, true);
            }
            pending_tool_idx = d.tool_index;
            pending_tool_name += d.text;
            continue;
        }
        if (pending_tool_idx >= 0) {
            // Delay the opening until the first real argument, or emit {} at tool end.
            if (d.channel == OutputParser::TOOL_ARGS && d.tool_index == pending_tool_idx &&
                strip_space(d.text).empty()) continue;
            // OpenAI streaming clients expect the complete function.name in one opening chunk.
            flush_pending_tool(wire, d.channel != OutputParser::TOOL_ARGS || d.tool_index != pending_tool_idx);
        }
        nljson delta;
        if (d.channel == OutputParser::REASONING) {
            delta = {{"reasoning_content", d.text}};
        } else if (d.channel == OutputParser::CONTENT) {
            delta = {{"content", d.text}};
        } else if (d.channel == OutputParser::TOOL_ARGS) {
            if (active_tool_idx < 0 || d.tool_index != active_tool_idx) continue;
            delta = {
                {"tool_calls", nljson::array({
                    {
                        {"index", emitted_tools - 1},
                        {"function", {{"arguments", d.text}}},
                    },
                })},
            };
        }
        append_chunk(wire, delta);
    }
    if (flush_final && pending_tool_idx >= 0) {
        flush_pending_tool(wire, true);
    }
    return wire;
}

std::string SseDeltaFormatter::format_finish_chunks(const std::string& finish_reason, bool include_usage,
                                                    int n_prompt, int n_gen, int n_cached) const {
    std::string out = format_sse_data(make_chat_chunk_json(
        cid, created, model_name, sys_fp, nljson::object(), &finish_reason, true));
    if (include_usage) {
        out += format_sse_data(make_chat_usage_chunk_json(
            cid, created, model_name, sys_fp, n_prompt, n_gen, n_cached));
    }
    out += "data: [DONE]\n\n";
    return out;
}

} // namespace nc
