// t_handling.cpp — Comprehensive 100% CPU-only unit & regression tests for the handling/ layer:
//   1. GitHub Issue #4: compaction & non-alternating role normalization + strict bit-identity invariance
//   2. OutputParser & StopFilter edge cases (tool calls, parallel calls, UTF-8 boundaries, literal tags)
//   3. RadixCache trie invariants (retry off-by-1, smart eviction, kv_window compaction, image hash isolation)
//   4. Telemetry, YAML config, StatsReporter & Updater hardening (JSON validity, overflow, offline, shell safety)

#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "api/http_proto.h"
#include "api/telemetry.h"
#include "config/yaml_config.h"
#include "load/json.h"
#include "radix/radix_cache.h"
#include "telemetry/reporter.h"
#include "tokenizer/chat.h"
#include "tokenizer/tekken.h"
#include "update/updater.h"

using namespace nc;

static int g_pass = 0, g_fail = 0;

static void check(bool ok, const char* name) {
    if (ok) {
        g_pass++;
        printf("[PASS] %s\n", name);
    } else {
        g_fail++;
        printf("[FAIL] %s\n", name);
    }
}

// Build a minimal, 100% spec-valid Mistral v15 Tekken tokenizer in memory (24 special + 256 byte tokens = 280 vocab).
static Tekken make_test_tekken() {
    static constexpr char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    auto b64_byte = [](u8 b) {
        std::string s(4, '=');
        s[0] = kB64[(b >> 2) & 0x3F];
        s[1] = kB64[(b & 0x03) << 4];
        return s;
    };
    auto json_str = [](const std::string& raw) {
        std::string o = "\"";
        for (char c : raw) {
            if (c == '\\') o += "\\\\";
            else if (c == '"') o += "\\\"";
            else o.push_back(c);
        }
        o += "\"";
        return o;
    };

    const char* specials[] = {
        "<unk>", "<s>", "</s>", "[INST]", "[/INST]",
        "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]",
        "[IMG]", "[IMG_BREAK]", "[IMG_END]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
        "[ARGS]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"
    };

    std::string j = "{\"config\":{\"pattern\":" + json_str(presplit_pattern(Presplit::DIGIT_SINGLE)) +
                    ",\"default_vocab_size\":280,\"default_num_special_tokens\":24,\"version\":\"v15\"},\"vocab\":[";
    for (int i = 0; i < 256; ++i) {
        if (i) j += ",";
        j += "{\"rank\":" + std::to_string(i) + ",\"token_bytes\":\"" + b64_byte((u8)i) + "\"}";
    }
    j += "],\"special_tokens\":[";
    for (int i = 0; i < 20; ++i) {
        if (i) j += ",";
        j += "{\"rank\":" + std::to_string(i) + ",\"token_str\":" + json_str(specials[i]) + ",\"is_control\":true}";
    }
    j += "]}";
    TekkenOptions opt;
    opt.quiet = true;
    return Tekken::parse(j.data(), j.size(), opt, "<test>");
}

// =================================================================================================
// 1. Issue #4: Compaction & Non-Alternating Role Normalization + Strict Invariance
// =================================================================================================
static void test_issue4_normalization(const Tekken& tok) {
    // 1A. STRICT BIT-IDENTITY INVARIANCE: already-valid conversations MUST NOT change by a single token!
    {
        std::vector<ChatMessage> valid1 = {
            {"system", "You are helpful."},
            {"user", "Hello"},
            {"assistant", "Hi there!", "thinking step", {}},
            {"user", "How are you?"},
        };
        std::vector<int> before = build_prompt(tok, valid1, "low");
        std::vector<ChatMessage> copy = valid1;
        normalize_chat_messages(copy);
        std::vector<int> after = build_prompt(tok, copy, "low");
        check(before == after && copy.size() == valid1.size(),
              "issue4: strict bit-identity on normal alternating conversation");
    }
    {
        // Valid tool-call conversation + abandoned tool loop (chat_implied_turn) + middle empty assistant
        std::vector<ChatMessage> valid2 = {
            {"system", "Sys"},
            {"user", "Run tool"},
            {"assistant", "", "plan", {{"read", "{\"path\":\"a.txt\"}"}}},
            {"tool", "file contents"},
            {"assistant", "Done."},
            {"user", "Run again"},
            {"assistant", "", "", {{"read", "{\"path\":\"b.txt\"}"}}},
            {"tool", "err"},
            {"user", "Never mind"},
            {"assistant", ""}, // interrupted thinking turn in middle
            {"user", "Next question"},
        };
        std::vector<int> before = build_prompt(tok, valid2, "high");
        std::vector<ChatMessage> copy = valid2;
        normalize_chat_messages(copy);
        std::vector<int> after = build_prompt(tok, copy, "high");
        check(before == after && copy.size() == valid2.size(),
              "issue4: strict bit-identity on valid tool loop + implied turn + middle empty assistant");
    }

    // 1B. Developer role + multiple leading system messages
    {
        const char* raw = R"([
            {"role":"system","content":"System A"},
            {"role":"developer","content":"Developer B"},
            {"role":"user","content":"Hi"}
        ])";
        auto j = nlohmann::json::parse(raw);
        std::vector<ChatMessage> msgs;
        std::string err;
        check(parse_messages_json(j, msgs, err), "issue4: parse developer + system");
        normalize_chat_messages(msgs);
        check(chat_error(msgs, "low").empty() && msgs.size() == 2 &&
              msgs[0].role == "system" && msgs[0].content == "System A\n\nDeveloper B",
              "issue4: merges leading system + developer messages cleanly");
    }

    // 1C. Mid-conversation system/developer message preserves msgs[0] KV prefix!
    {
        std::vector<ChatMessage> base = {
            {"system", "Static system prompt"},
            {"user", "Turn 1"},
            {"assistant", "Answer 1"},
        };
        std::vector<int> base_ids = build_prompt(tok, base, "low");

        std::vector<ChatMessage> mid = base;
        mid.push_back({"system", "[Compaction marker]"});
        mid.push_back({"user", "Turn 2"});
        normalize_chat_messages(mid);
        check(chat_error(mid, "low").empty(), "issue4: mid-conversation system accepted after normalization");
        std::vector<int> mid_ids = build_prompt(tok, mid, "low");
        check(mid_ids.size() > base_ids.size() &&
              std::equal(base_ids.begin(), base_ids.end(), mid_ids.begin()),
              "issue4: mid-conversation system preserves exact KV prefix of earlier turns");
    }

    // 1D. Consecutive user messages (plain + multimodal with images preserved in order!)
    {
        ContentPart img1; img1.kind = ContentPart::IMAGE; img1.hash = 0x1111; img1.image = {1, 2, 3};
        ContentPart txt1; txt1.kind = ContentPart::TEXT; txt1.text = "first";
        ContentPart img2; img2.kind = ContentPart::IMAGE; img2.hash = 0x2222; img2.image = {4, 5, 6};
        ChatMessage u1; u1.role = "user"; u1.content = "first"; u1.parts = {img1, txt1};
        ChatMessage u2; u2.role = "user"; u2.content = "second";
        ChatMessage u3; u3.role = "user"; u3.content = ""; u3.parts = {img2};
        std::vector<ChatMessage> msgs = {{"system", "Sys"}, u1, u2, u3};
        normalize_chat_messages(msgs);
        int img_count = 0;
        std::vector<u64> hashes;
        for (const auto& p : msgs[1].parts) {
            if (p.kind == ContentPart::IMAGE) { img_count++; hashes.push_back(p.hash); }
        }
        check(chat_error(msgs, "low").empty() && msgs.size() == 2 &&
              img_count == 2 && hashes[0] == 0x1111 && hashes[1] == 0x2222 &&
              msgs[1].content == "first\n\nsecond",
              "issue4: consecutive multimodal user messages merged preserving all images in order");
    }

    // 1E. Consecutive plain assistant messages + plain assistant followed by assistant(tool_calls)
    {
        std::vector<ChatMessage> msgs = {
            {"system", "Sys"},
            {"user", "Start"},
            {"assistant", "Summary part 1", "r1", {}},
            {"assistant", "Summary part 2", "r2", {}},
            {"assistant", "Now calling tool", "", {{"bash", "{\"cmd\":\"ls\"}"}}},
            {"tool", "file.txt"},
            {"assistant", "All done"},
            {"user", "Thanks"},
        };
        normalize_chat_messages(msgs);
        check(chat_error(msgs, "low").empty(),
              "issue4: consecutive plain assistants + assistant(tool_calls) normalized cleanly");
        auto ids = build_prompt(tok, msgs, "low");
        check(!ids.empty(), "issue4: build_prompt succeeds after assistant merge");
    }

    // 1F. Assistant immediately after system (pi-percy compaction summary!) & assistant at index 0
    {
        std::vector<ChatMessage> msgs = {
            {"system", "Sys"},
            {"assistant", "Previous conversation summary: ..."},
            {"user", "Continue refactoring"},
        };
        normalize_chat_messages(msgs);
        check(chat_error(msgs, "low").empty() && msgs.size() == 4 &&
              msgs[1].role == "user" && msgs[2].role == "assistant",
              "issue4: assistant immediately after system anchored with synthetic user");
        auto ids = build_prompt(tok, msgs, "low");
        check(!ids.empty(), "issue4: build_prompt succeeds for assistant-after-system compaction");
    }
    {
        std::vector<ChatMessage> msgs = {{"assistant", "Summary only"}};
        normalize_chat_messages(msgs);
        check(chat_error(msgs, "low").empty() && msgs.size() == 2 && msgs[0].role == "user",
              "issue4: assistant at index 0 anchored with synthetic user");
    }

    // 1G. Empty trailing assistant dropped cleanly
    {
        std::vector<ChatMessage> msgs = {
            {"system", "Sys"},
            {"user", "Hello"},
            {"assistant", ""},
        };
        normalize_chat_messages(msgs);
        check(chat_error(msgs, "low").empty() && msgs.size() == 2 && msgs.back().role == "user",
              "issue4: empty trailing assistant dropped cleanly");
    }
    {
        std::vector<ChatMessage> msgs = {{"system", "Sys"}, {"assistant", ""}};
        normalize_chat_messages(msgs);
        check(chat_error(msgs, "low").empty() && msgs.size() == 1 && msgs[0].role == "system",
              "issue4: system + empty trailing assistant drops without spurious empty user");
    }

    // 1H. Orphan tool results (after system / between plain assistants)
    {
        std::vector<ChatMessage> msgs = {
            {"system", "Sys"},
            {"tool", "orphan result 1"},
            {"assistant", "Acknowledged"},
            {"tool", "orphan result 2"},
            {"assistant", "Also noted"},
            {"user", "Proceed"},
        };
        normalize_chat_messages(msgs);
        check(chat_error(msgs, "low").empty(),
              "issue4: orphan tool results converted cleanly so alternation succeeds");
    }

    // 1I. Object-typed tool_call arguments, null/empty arguments, unknown role rejection, non-user image rejection
    {
        const char* raw = R"([
            {"role":"user","content":"Go"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"c1","type":"function","function":{"name":"read","arguments":{"path":"/a.cpp","limit":10}}},
                {"id":"c2","type":"function","function":{"name":"ping","arguments":null}},
                {"id":"c3","type":"function","function":{"name":"noop","arguments":""}}
            ]},
            {"role":"tool","content":"ok"},
            {"role":"user","content":"Next"}
        ])";
        std::vector<ChatMessage> msgs;
        std::string err;
        ChatCompletionRequest req;
        bool ok = parse_chat_completion_request(std::string("{\"messages\":") + raw + "}", "low", 128, 42, false, req, err);
        msgs = req.msgs;
        check(ok && msgs[1].tool_calls.size() == 3 &&
              msgs[1].tool_calls[0].arguments == "{\"path\": \"/a.cpp\", \"limit\": 10}" &&
              msgs[1].tool_calls[1].arguments == "{}" &&
              msgs[1].tool_calls[2].arguments == "",
              "issue4: parse_messages_json handles object/null/empty tool_call arguments");
    }
    {
        std::vector<ChatMessage> bad = {{"bogus", "hi"}};
        normalize_chat_messages(bad);
        check(!chat_error(bad, "low").empty(), "issue4: unknown role still rejected by chat_error");
    }
    {
        const char* raw = R"([
            {"role":"user","content":"hi"},
            {"role":"assistant","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,SGVsbG8="}}]}
        ])";
        auto j = nlohmann::json::parse(raw);
        std::vector<ChatMessage> msgs;
        std::string err;
        check(!parse_messages_json(j, msgs, err) && err.find("user messages") != std::string::npos,
              "multimodal: rejects image parts on non-user messages cleanly");
    }
}

// =================================================================================================
// 2. OutputParser & StopFilter Edge Cases
// =================================================================================================
static void test_output_parser_and_stop_filter(const Tekken& tok) {
    const int id_think = tok.special("[THINK]");
    const int id_end_think = tok.special("[/THINK]");
    const int id_tc = tok.special("[TOOL_CALLS]");
    const int id_args = tok.special("[ARGS]");
    const int id_eos = tok.eos;

    auto push_bytes = [&](OutputParser& p, std::string_view s, std::vector<OutputParser::Delta>& all) {
        for (unsigned char b : s) {
            std::vector<OutputParser::Delta> d;
            p.feed(tok.n_special + (int)b, &d);
            all.insert(all.end(), d.begin(), d.end());
        }
    };

    // 2A. Thinking + Content + 3 Parallel Tool Calls (including empty args, whitespace args, trailing junk, UTF-8 emoji)
    {
        OutputParser p(tok);
        std::vector<OutputParser::Delta> deltas;
        p.feed(id_think, &deltas);
        push_bytes(p, "Thinking 🎉 ", deltas);
        p.feed(id_end_think, &deltas);
        push_bytes(p, "  Check files  ", deltas);
        // Call 0: normal JSON with trailing garbage
        p.feed(id_tc, &deltas);
        push_bytes(p, " read_file ", deltas);
        p.feed(id_args, &deltas);
        push_bytes(p, " {\"path\":\"中.txt\"} trailing junk", deltas);
        // Call 1: empty args
        p.feed(id_tc, &deltas);
        push_bytes(p, "ping", deltas);
        p.feed(id_args, &deltas);
        // Call 2: whitespace-only args + name{json} fallback without [ARGS]
        p.feed(id_tc, &deltas);
        push_bytes(p, "stat{\"ok\":true}", deltas);
        bool cont = p.feed(id_eos, &deltas);
        check(!cont, "OutputParser: returns false on EOS");

        auto r = p.result();
        check(r.finished && r.has_reasoning && r.reasoning == "Thinking 🎉" &&
              r.content == "Check files" &&
              r.tool_calls.size() == 3 &&
              r.tool_calls[0].name == "read_file" && r.tool_calls[0].arguments == "{\"path\":\"中.txt\"}" &&
              r.tool_calls[1].name == "ping" && r.tool_calls[1].arguments == "{}" &&
              r.tool_calls[2].name == "stat" && r.tool_calls[2].arguments == "{\"ok\":true}",
              "OutputParser: parallel calls + UTF-8 + trailing junk trim + empty args + name{json} fallback");

        // Verify every emitted delta is valid UTF-8 (no split multi-byte sequence!)
        bool all_utf8_ok = true;
        for (const auto& d : deltas) {
            if (utf8_sanitize(d.text) != d.text) all_utf8_ok = false;
        }
        check(all_utf8_ok, "OutputParser: every streaming delta is valid complete UTF-8");
    }

    // 2B. Literal "[TOOL_CALLS]" text inside code block (BPE tokens, NOT special token) stays in CONTENT
    {
        OutputParser p(tok);
        std::vector<OutputParser::Delta> deltas;
        std::vector<int> enc = tok.encode("```txt\n[TOOL_CALLS]fake[ARGS]{}\n```");
        for (int id : enc) p.feed(id, &deltas);
        p.feed(id_eos, &deltas);
        auto r = p.result();
        check(r.tool_calls.empty() && r.content == "```txt\n[TOOL_CALLS]fake[ARGS]{}\n```",
              "OutputParser: literal [TOOL_CALLS] in code block stays in CONTENT");
    }

    // 2C. Malformed / truncated tool JSON preserved as stripped text + truncated UTF-8 flushed as U+FFFD
    {
        OutputParser p(tok);
        std::vector<OutputParser::Delta> deltas;
        p.feed(id_tc, &deltas);
        push_bytes(p, "write", deltas);
        p.feed(id_args, &deltas);
        push_bytes(p, "{\"broken\": ", deltas);
        // Push first 2 bytes of a 4-byte emoji without finishing
        p.feed(tok.n_special + 0xF0, &deltas);
        p.feed(tok.n_special + 0x9F, &deltas);
        p.finish(&deltas);
        auto r = p.result();
        check(!r.finished && r.tool_calls.size() == 1 &&
              r.tool_calls[0].name == "write" &&
              r.tool_calls[0].arguments.find("{\"broken\":") == 0 &&
              r.tool_calls[0].arguments.find("\xEF\xBF\xBD") != std::string::npos,
              "OutputParser: malformed JSON + truncated UTF-8 flushed cleanly on finish()");
    }

    // 2D. StopFilter multi-byte UTF-8 boundary invariance (BUG-07 regression!)
    {
        StopFilter sf({"STOP"});
        std::string out;
        bool valid_every_chunk = true;
        auto feed_chk = [&](std::string_view piece) {
            std::string c = sf.push(piece);
            if (utf8_sanitize(c) != c) valid_every_chunk = false;
            out += c;
        };
        feed_chk("Hi 🎉");
        feed_chk("ST");
        feed_chk("OPtrailing");
        out += sf.flush();
        check(sf.hit && valid_every_chunk && out == "Hi 🎉",
              "StopFilter: never splits 4-byte UTF-8 emoji across holdback boundary");
    }
    {
        StopFilter sf({"</END>"});
        std::string out;
        bool valid_every_chunk = true;
        const std::string text = "Hello 世界! 🎉</END>after";
        for (size_t i = 0; i < text.size(); ) {
            // Feed complete UTF-8 codepoints (just as OutputParser does)
            u32 cp = 0; int len = 1;
            utf8_next((const u8*)text.data() + i, text.size() - i, &cp, &len);
            std::string c = sf.push(std::string_view(text.data() + i, (size_t)len));
            if (utf8_sanitize(c) != c) valid_every_chunk = false;
            out += c;
            if (sf.hit) break;
            i += (size_t)len;
        }
        out += sf.flush();
        check(sf.hit && valid_every_chunk && out == "Hello 世界! 🎉",
              "StopFilter: valid UTF-8 per emitted chunk with CJK + emoji + 6-byte stop");
    }
}

// =================================================================================================
// 3. RadixCache CPU Invariants (Retry Off-by-1, Smart Eviction, KV Compaction, Image Hash Keys)
// =================================================================================================
static void test_radix_cpu_invariants() {
    // 3A. Retry off-by-1 regression: checkpoint saved at ids.size() - 1 hits on exact retry!
    {
        RadixCache rc;
        rc.opts.max_checkpoints = 12;
        std::vector<int> prompt(1000);
        for (int i = 0; i < 1000; ++i) prompt[i] = 100 + i;
        std::vector<int> pre_last(prompt.begin(), prompt.end() - 1);
        rc.test_insert_checkpoint(pre_last, "turn-1");
        // Retry clamps max_rewind to ids.size() - 1 == 999
        size_t hit = rc.test_find_deepest_depth(prompt, prompt.size() - 1);
        check(hit == 999, "radix: pre-gen checkpoint at ids.size()-1 hits 999/1000 on identical retry");
    }

    // 3B. Smart LRU eviction protects "root" AND newest 3 turn tips on long linear chain
    {
        RadixCache rc;
        rc.opts.max_checkpoints = 6;
        std::vector<int> ids;
        for (int turn = 1; turn <= 15; ++turn) {
            for (int k = 0; k < 100; ++k) ids.push_back(turn * 1000 + k);
            rc.test_insert_checkpoint(ids, turn == 1 ? "root" : ("turn-" + std::to_string(turn)));
        }
        auto snaps = rc.snapshot();
        bool has_root = false, has_13 = false, has_14 = false, has_15 = false;
        for (const auto& s : snaps) {
            if (s.label == "root" && s.pos == 100) has_root = true;
            if (s.pos == 1300) has_13 = true;
            if (s.pos == 1400) has_14 = true;
            if (s.pos == 1500) has_15 = true;
        }
        check(snaps.size() == 6 && has_root && has_13 && has_14 && has_15,
              "radix: eviction preserves root + top-3 newest turn tips");
    }

    // 3C. on_kv_compacted(sink) prunes checkpoints deeper than sink & clears eos
    {
        RadixCache rc;
        rc.opts.max_checkpoints = 12;
        std::vector<int> p32(32, 7), p64(64, 7), p200(200, 7), p500(500, 7);
        rc.test_insert_checkpoint(p32, "root");
        rc.test_insert_checkpoint(p64, "turn-1");
        rc.test_insert_checkpoint(p200, "turn-2");
        rc.test_insert_checkpoint(p500, "turn-3");
        rc.last_conv.eos = true;
        rc.on_kv_compacted(64);
        check(rc.stateful_node_count() == 2 &&
              rc.test_find_deepest_depth(p500, 500) == 64 &&
              !rc.last_conv.eos,
              "radix: on_kv_compacted(64) prunes stale checkpoints > sink and clears eos");
    }

    // 3D. conv_matches_prefix_check: reasoning stripping + image hash isolation!
    {
        ContentPart imgA; imgA.kind = ContentPart::IMAGE; imgA.hash = 0xAABBCCDDEEFF0011ull;
        ContentPart imgB; imgB.kind = ContentPart::IMAGE; imgB.hash = 0x9988776655443322ull;
        ContentPart txt;  txt.kind = ContentPart::TEXT;   txt.text = "Describe";

        ChatMessage uA; uA.role = "user"; uA.content = "Describe"; uA.parts = {imgA, txt};
        ChatMessage uB; uB.role = "user"; uB.content = "Describe"; uB.parts = {imgB, txt};

        SavedConv sc;
        sc.msgs = {{"system", "Sys"}, uA};
        sc.effort = "low";
        sc.content = "It is a cat.";
        sc.reasoning = "Looking at whiskers...";
        sc.eos = true;

        // Same image hash, stripped reasoning -> MUST HIT!
        std::vector<ChatMessage> next_same = {
            {"system", "Sys"}, uA, {"assistant", "It is a cat."}, {"user", "What color?"}
        };
        // Different image hash at exact same position -> MUST MISS (no false cache hit!)
        std::vector<ChatMessage> next_diff_img = {
            {"system", "Sys"}, uB, {"assistant", "It is a cat."}, {"user", "What color?"}
        };
        std::string why;
        check(conv_matches_prefix_check(sc, next_same, "low", "", &why),
              "radix: conv_matches_prefix hits with same image hash + stripped reasoning");
        check(!conv_matches_prefix_check(sc, next_diff_img, "low", "", &why) &&
              why.find("multimodal") != std::string::npos,
              "radix: conv_matches_prefix rejects different image hash at same position");
    }
}

// =================================================================================================
// 4. Config, telemetry and updater
// =================================================================================================
static void test_config_telemetry_updater() {
    // 5A. Telemetry JSON validity with huge strings & non-finite floats (BUG-16)
    {
        Telemetry t;
        t.model_name = std::string(5000, 'm');
        t.last_miss_reason = std::string(5000, 'r');
        t.last_decode_tps = std::numeric_limits<double>::quiet_NaN();
        t.live_prefill_tps = std::numeric_limits<double>::infinity();
        std::string mj = t.to_metrics_json();
        std::string hj = t.to_health_json();
        bool ok = false;
        try {
            SoftErrors se;
            Json jm = Json::parse(mj.data(), mj.size());
            Json jh = Json::parse(hj.data(), hj.size());
            ok = jm.is_object() && jh.is_object() &&
                 jm.at("model").as_string().size() == 5000 &&
                 jh.at("model").as_string().size() == 5000;
        } catch (...) { ok = false; }
        check(ok, "telemetry: huge strings + NaN/Inf produce 100% valid JSON without buffer truncation");
    }

    // 5B. StatsReporter JSON validity with huge GPU name & NaN speeds
    {
        std::string tmp_id = "/tmp/nc_th_iid_" + std::to_string(getpid());
        std::string tmp_sp = "/tmp/nc_th_sp_" + std::to_string(getpid()) + ".json";
        remove(tmp_id.c_str());
        remove(tmp_sp.c_str());

        NimbleConfig cfg;
        cfg.telemetry.offline = true;
        cfg.telemetry.extended = true;
        cfg.telemetry.id_path = tmp_id;
        cfg.telemetry.spool_path = tmp_sp;
        TelemetryHardwareInfo hw;
        hw.gpu_name = std::string(2048, 'G');
        hw.model_name = "test-model";
        StatsReporter rep;
        rep.init(cfg, "", hw);
        rep.record_generation(42, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity());
        std::string pj = rep.build_payload_json(utc_day_string());
        bool ok = false;
        try {
            SoftErrors se;
            Json jp = Json::parse(pj.data(), pj.size());
            ok = jp.is_object() && jp.at("extended").at("hardware").at("gpu").as_string().size() == 2048;
        } catch (...) { ok = false; }
        check(ok, "reporter: long GPU name + NaN/Inf produce valid JSON payload");
        remove(tmp_id.c_str());
        remove(tmp_sp.c_str());
    }

    // 5C. YAML config int32 overflow rejection & huge dump_yaml_config round-trip (BUG-15)
    {
        NimbleConfig cfg;
        std::string err;
        check(!parse_yaml_config("server:\n  port: 999999999999\n", cfg, &err),
              "yaml_config: rejects int32 overflow cleanly");
        check(!parse_yaml_config("server:\n  port: 4001abc\n", cfg, &err),
              "yaml_config: rejects trailing garbage in integer");

        NimbleConfig big;
        big.model.checkpoint = "/" + std::string(9000, 'p');
        std::string dumped = dump_yaml_config(big, "long-path-test");
        NimbleConfig round;
        check(parse_yaml_config(dumped, round, &err) && round.model.checkpoint == big.model.checkpoint,
              "yaml_config: dump_yaml_config handles >9 KiB paths without fixed-buffer truncation");
    }

    // 5D. Updater slug injection rejection & NIMBLECHONK_OFFLINE enforcement (BUG-06, BUG-14)
    {
        auto r = check_latest_release("owner/repo'; echo injected #", 1);
        check(!r.ok && r.error.find("invalid") != std::string::npos,
              "updater: rejects shell-injection characters in repo slug");

        NimbleConfig cfg;
        cfg.telemetry.offline = false;
        setenv("NIMBLECHONK_OFFLINE", "1", 1);
        int rc = cmd_update(cfg, "", true, false);
        unsetenv("NIMBLECHONK_OFFLINE");
        check(rc == 1, "updater: cmd_update honors NIMBLECHONK_OFFLINE=1");
    }
}

int main() {
    Tekken tok = make_test_tekken();
    test_issue4_normalization(tok);
    test_output_parser_and_stop_filter(tok);
    test_radix_cpu_invariants();

    test_config_telemetry_updater();

    printf("\nHandling Audit Test Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
