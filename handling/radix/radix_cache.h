// radix_cache.h — Multi-Branch Compressed-Edge Radix Trie + Message-Level Continuation + NVMe Spillover.
// 5-tier prefix lookup:
//   1. msg-continue  (skips full prompt re-tokenization; resilient to reasoning stripping)
//   2. exact-prefix  (live engine KV matches prompt prefix)
//   3. radix-rewind  (deepest matching GDP mixer-state node in the multi-branch Radix Trie)
//   3.5 nvme-radix   (O_DIRECT + CRC session restore from NVMe spillover cache for diverged branches)
//   4. cold-reset    (clean reset when no prefix matches)
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "common/base.h"
#include "engine/engine.h"
#include "engine/session.h"
#include "tokenizer/chat.h"
#include "tokenizer/tekken.h"

namespace nc {

struct RadixOptions {
    bool enabled = true;
    bool msg_continue = true;
    int max_checkpoints = 12;         // ~30.2 MB host RAM per stateful Radix Trie node
    int min_checkpoint_tokens = 64;
    int checkpoint_stride = 128;
    bool disk_spillover = true;       // Tier 3.5 NVMe session spillover via session_save/session_load
    std::string disk_cache_dir = "data/radix-cache";
    double disk_cache_max_gb = 8.0;
    int disk_min_tokens = 1024;
};

struct SavedConv {
    std::vector<ChatMessage> msgs;
    std::string effort;
    std::string tools_json;
    std::string content;
    std::string reasoning;
    std::vector<ToolCall> calls;
    size_t pre_gen_pos = 0;           // kv_ids.size() right before generation of this turn (exact rewind anchor)
    int pre_gen_last_tok = -1;        // prompt's final token when pre_gen_pos == ids.size() - 1
    bool eos = false;
};

struct DiskRadixEntry {
    u64 prefix_hash = 0;
    std::vector<int> ids;
    u64 bytes = 0;
    u64 last_used = 0;
    bool has_conv = false;
    SavedConv conv;
};

struct RadixNode {
    std::vector<int> edge_ids; // compressed token edge from parent -> this node
    size_t depth = 0;          // total prefix length from root to this node
    std::vector<f32> state;    // optional GDP mixer state snapshot (empty = internal routing node)
    u64 hits = 0;
    u64 last_used = 0;
    std::string label;
    RadixNode* parent = nullptr;
    std::vector<std::unique_ptr<RadixNode>> children;

    bool has_state() const { return !state.empty(); }
};

struct RadixCkptInfo {
    int pos = 0;
    u64 hits = 0;
    std::string label;
    double mb = 0.0;
};

bool same_tool_calls(const std::vector<ToolCall>& a, const std::vector<ToolCall>& b);
void render_messages_tail(const Tekken& tok, const std::vector<ChatMessage>& msgs,
                          size_t first, std::vector<int>& out_ids);
// Pure-CPU check for whether incoming chat messages extend a saved conversation turn (used by Tier 1/1.5 & tests).
bool conv_matches_prefix_check(const SavedConv& sc, const std::vector<ChatMessage>& msgs,
                               const std::string& effort, const std::string& tools_json,
                               std::string* reason_out = nullptr);

class RadixCache {
public:
    RadixOptions opts;
    std::vector<int> kv_ids; // tokens currently resident in engine KV cache
    bool kv_has_images = false; // true whenever live KV contains vision embeddings
    SavedConv last_conv;
    u64 ckpt_clock = 0;
    u64 turn_seq = 0;
    std::string last_mode = "cold-reset";

    RadixCache();

    void init_disk(const std::string& resolved_dir, const Checkpoint* ck);
    bool spill_live_to_disk(Engine& eng, std::string* note_out = nullptr);
    size_t evict_ram_checkpoints(size_t keep_count, bool keep_root_only = false);
    // Invalidate RAM checkpoints deeper than sink_len and recent_convs_ after DuoAttention KV window compaction.
    void on_kv_compacted(int sink_len);

    void clear(Engine* eng);

    bool extends_last_conv(const Engine& eng, const std::vector<ChatMessage>& msgs,
                           const std::string& effort, const std::string& tools_json) const;

    void save_checkpoint(Engine& eng, const std::string& preferred_label = "", bool force = false);

    // Resolve token-ID prefix via Tier 2 (exact-prefix), Tier 3 (radix-rewind), Tier 3.5 (nvme-radix), or Tier 4 (cold-reset).
    // When allow_full_match is true (e.g. multimodal pre-image prefix), live_common may equal ids.size().
    size_t resolve_prefix_ids(Engine& eng,
                              const std::vector<int>& ids, bool reuse_kv,
                              std::string& mode_out, bool allow_full_match = false);

    // Resolve chat prompt via Tier 1 (msg-continue) or fall through to resolve_prefix_ids().
    std::vector<int> resolve_chat(Engine& eng, const Tekken& tok, int eos_id,
                                  const std::vector<ChatMessage>& msgs, const std::string& effort,
                                  const std::string& tools_json, size_t& common_out,
                                  std::string& mode_out);

    // Register a text prompt at the checkpoint before its final token, independently
    // of whether the caller ever receives or finalizes the generated answer.
    void remember_prompt(const std::vector<ChatMessage>& msgs, const std::string& effort,
                         const std::string& tools_json, int last_token);
    void record_turn(const Engine& eng, const std::vector<ChatMessage>& msgs,
                     const std::string& effort, const std::string& tools_json,
                     const std::string& content, const std::string& reasoning,
                     const std::vector<ToolCall>& calls, bool hit_eos);

    // Pure-CPU trie inspection/insertion helpers (used by CPU unit tests without GPU Engine).
    void test_insert_checkpoint(const std::vector<int>& ids, const std::string& label, size_t dummy_floats = 4);
    size_t test_find_deepest_depth(const std::vector<int>& ids, size_t max_depth) const;

    size_t test_turn_depth(const std::vector<ChatMessage>& msgs, const std::string& effort,
                           const std::string& tools_json) const;

    std::vector<RadixCkptInfo> snapshot() const;

    size_t stateful_node_count() const;
    size_t trie_node_count() const;
    size_t disk_entry_count() const { return disk_entries_.size(); }
    double disk_used_mb() const { return (double)disk_used_bytes_ / (1024.0 * 1024.0); }
    u64 disk_hits() const { return disk_hits_; }
    const std::string& last_miss_reason() const { return last_miss_reason_; }

private:
    RadixNode* find_turn(const std::vector<ChatMessage>& msgs, const std::string& effort,
                         const std::string& tools_json, size_t& index) const;
    std::unique_ptr<RadixNode> root_;
    std::vector<SavedConv> recent_convs_; // rolling history of recent turns on active branch for 1-turn radix-turn-rewind
    std::string last_miss_reason_;
    std::string disk_dir_;
    const Checkpoint* ck_ = nullptr;
    u64 ck_identity_ = 0;
    bool has_identity_ = false;
    std::vector<DiskRadixEntry> disk_entries_;
    u64 disk_used_bytes_ = 0;
    u64 disk_clock_ = 0;
    u64 disk_hits_ = 0;

    // Trie internal helpers
    RadixNode* trie_insert_path(const std::vector<int>& ids);
    RadixNode* trie_find_deepest_state(const std::vector<int>& ids, size_t max_depth) const;
    RadixNode* trie_find_exact_state(const std::vector<int>& ids, size_t exact_depth) const;
    void trie_collect_stateful(const RadixNode* n, std::vector<const RadixNode*>& out) const;
    void trie_collect_stateful_mut(RadixNode* n, std::vector<RadixNode*>& out);
    void trie_prune_empty(RadixNode* n);
    static void trie_reconstruct_ids(const RadixNode* n, std::vector<int>& out);
    static size_t trie_count_nodes(const RadixNode* n);

    u64 ensure_identity();
    std::string entry_path(u64 hash) const;
    void load_disk_index();
    void save_disk_index() const;
    void enforce_disk_budget();
    bool restore_disk_entry(Engine& eng, u64 target_hash,
                            bool restore_conv_tail, const Tekken* tok, int eos_id,
                            const std::vector<ChatMessage>* msgs,
                            std::vector<int>* ids_out, size_t* common_out);
};

} // namespace nc
