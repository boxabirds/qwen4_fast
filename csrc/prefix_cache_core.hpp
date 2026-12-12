#pragma once

// ============================================================================
// Backend-neutral prefix cache: slots, least-recently-used eviction, the host-RAM budget, prefix matching and the
// spill / restore of a conversation's attention KV.
//
// This header knows nothing about CUDA or Metal. A backend supplies
//   - a `Mem` policy (how to allocate host memory and copy device <-> host), and
//   - two descriptions of where its state lives: StateRegion[] (the recurrent state saved with every checkpoint) and
//     KvView (the position-indexed attention KV, copied only when a budget is set).
// `SharedMemory` below is the policy for backends whose device buffers are host-addressable (Apple Silicon shared
// MTLBuffers, and the host-side test in tools/test_prefix_cache_host.cpp).
//
// USED BY: csrc/metal/engine_metal.mm, and by nothing else. It includes no other file of this repository. The slot,
// eviction and matching rules follow the HybridPrefixCache proposed for the CUDA engine (pull requests #6 and #8),
// with every copy routed through `Mem`, so the engines would agree on what hits; neither needs the other.
//
// What a checkpoint is: the recurrent state after exactly `pos` prompt tokens,
// where `pos` is a multiple of the prefill chunk. The attention KV rows [0, pos) and index groups [0, pos / 4) are
// not part of it; they stay in the live buffers and a checkpoint is usable only while they are still there, unless
// the slot also holds its own host copy of them (budget_bytes > 0). A slot is therefore in one of two states:
//   - live-dependent (kv_pos == 0): valid only while prefix_ids is a prefix of live_tokens;
//   - KV-holding     (kv_pos == pos): self-contained; survives other requests until evicted or overwritten.
// With budget_bytes == 0 no slot ever holds KV and the cache serves one conversation at a time.
//
// A state region may be a ring indexed by position (the drafter's sliding-window K/V). The cache saves and restores
// it whole and knows nothing of its meaning, so the backend must make what the ring holds at a checkpoint depend on
// the checkpoint's position alone, not on the length of the prompt that was being read when it was taken: a later
// prompt of any length may resume from it. Qwen4MetalEngine::prefill does that by filling the ring from one window
// below the checkpoint.
// ============================================================================

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace q4pc {

// One piece of recurrent state: `bytes` bytes at device address `ptr`. Saved and restored whole.
struct StateRegion {
    void*  ptr   = nullptr;
    size_t bytes = 0;
};

// The attention KV and pooled index as the cache needs to see them: one device pointer per attention layer and the
// bytes one token (or one index group) occupies in each buffer. The cache copies rows [0, pos) and groups
// [0, pos / idx_group_tokens) and nothing else.
struct KvView {
    int n_layers = 0;
    void* const* k         = nullptr; // [n_layers] -> [max_seq * kv_tok_bytes]
    void* const* v         = nullptr; // [n_layers] -> [max_seq * kv_tok_bytes]
    void* const* k_scales  = nullptr; // [n_layers] -> [max_seq * scale_tok_bytes] (never touched when 0)
    void* const* v_scales  = nullptr; // [n_layers] -> [max_seq * scale_tok_bytes] (never touched when 0)
    void* const* idx_k_grp = nullptr; // [n_layers] -> [max_groups * idx_grp_bytes]
    void* const* idx_k_sc  = nullptr; // [n_layers] -> [max_groups * idx_sc_bytes]
    size_t kv_tok_bytes     = 0;      // bytes of K (and of V) per token per layer
    size_t scale_tok_bytes  = 0;      // bytes of K scales (and of V scales) per token per layer; 0 when there are none
    size_t idx_grp_bytes    = 0;      // bytes of one pooled index key
    size_t idx_sc_bytes     = 0;      // bytes of its scale
    int    idx_group_tokens = 1;      // tokens per index group
};

// Memory policy for device buffers the CPU can address directly. The caller guarantees the device is idle (no
// command in flight that reads or writes the buffers) whenever the cache is called, so a copy is a memcpy and there
// is nothing to wait for.
struct SharedMemory {
    void* alloc(size_t bytes) { return std::malloc(bytes); }
    void  release(void* p) { std::free(p); }
    void  to_host(void* host_dst, const void* device_src, size_t bytes) { std::memcpy(host_dst, device_src, bytes); }
    void  to_device(void* device_dst, const void* host_src, size_t bytes) { std::memcpy(device_dst, host_src, bytes); }
    void  sync() {}
};

template <class Mem = SharedMemory>
struct PrefixCacheCore {
    static constexpr int    MIN_PREFIX_TOKENS = 64;   // shortest prefix worth resuming from
    static constexpr size_t BLOB_ALIGN        = 64;   // section alignment inside a slot's blobs
    static constexpr double BYTES_PER_MIB     = 1024.0 * 1024.0;
    static constexpr double BYTES_PER_GIB     = 1024.0 * 1024.0 * 1024.0;

    // The six per-layer ranges a KV-holding slot carries, in the order they are laid out in Slot::h_kv.
    enum KvSection { KV_SEC_K = 0, KV_SEC_V, KV_SEC_K_SCALES, KV_SEC_V_SCALES, KV_SEC_IDX_GRP, KV_SEC_IDX_SC, KV_SECTIONS };

    struct KvLayout {
        size_t bytes[KV_SECTIONS] = {}; // bytes copied per layer for each section
        size_t off[KV_SECTIONS]   = {}; // offset of each section inside one layer's block
        size_t layer_bytes = 0;         // size of one layer's block
        size_t total_bytes = 0;         // n_layers * layer_bytes
    };

    struct Slot {
        int pos = 0; // token count captured (always > 0 and a multiple of align_tokens when valid)
        uint64_t stamp = 0;
        std::vector<int64_t> prefix_ids;
        uint8_t* h_blob = nullptr; // recurrent state, allocated on first use

        // Optional host copy of the attention KV for [0, kv_pos). kv_pos is 0 (not held) or equal to pos.
        uint8_t* h_kv = nullptr;
        size_t kv_bytes = 0;
        int kv_pos = 0;
    };

    // What begin_request() decided.
    struct Resume {
        int  slot        = -1;    // slot resumed from, -1 on a miss
        int  start_pos   = 0;     // first position the caller must still read (0 on a miss)
        bool kv_restored = false; // the slot's KV was copied host -> device
    };

    Mem mem;
    std::vector<Slot> slots;
    std::vector<StateRegion> regions;
    std::vector<size_t> region_off;   // offset of each region inside a slot's h_blob
    size_t blob_bytes = 0;
    std::vector<int64_t> live_tokens; // exact tokens the live KV rows [0, live_tokens.size()) were computed from
    int align_tokens = MIN_PREFIX_TOKENS;
    uint64_t clock_tick = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t saved_tokens_total = 0;
    uint64_t spills = 0;        // device -> host KV copies taken
    uint64_t spill_skips = 0;   // copies not taken because the budget (or the host allocation) did not allow it
    uint64_t restores = 0;      // host -> device KV copies
    uint64_t kv_evictions = 0;  // KV-holding slots dropped to make room
    size_t bytes_used = 0;      // host bytes held by KV copies (the per-slot state blobs are not counted)
    size_t budget_bytes = 0;    // 0 = slots never hold KV (one conversation)
    bool enabled = false;

    static size_t align_up(size_t n) { return (n + (BLOB_ALIGN - 1)) & ~(BLOB_ALIGN - 1); }

    PrefixCacheCore() = default;
    PrefixCacheCore(const PrefixCacheCore&) = delete;
    PrefixCacheCore& operator=(const PrefixCacheCore&) = delete;
    ~PrefixCacheCore() { destroy(); }

    // `chunk_tokens` is the prefill chunk: checkpoints are taken only at its multiples. `state` lists the recurrent
    // state; the pointers must stay valid for the life of the cache.
    // Slot blobs are allocated when a slot is first written, not here.
    void init(int num_slots, size_t kv_budget_bytes, int chunk_tokens, const std::vector<StateRegion>& state) {
        destroy();
        budget_bytes = 0;
        if (num_slots <= 0 || chunk_tokens <= 0 || state.empty()) {
            enabled = false;
            return;
        }
        budget_bytes = kv_budget_bytes;
        align_tokens = chunk_tokens;
        regions = state;
        region_off.resize(regions.size());
        size_t cur = 0;
        for (size_t r = 0; r < regions.size(); ++r) {
            region_off[r] = cur;
            cur += align_up(regions[r].bytes);
        }
        blob_bytes = cur;
        slots.resize((size_t)num_slots);
        enabled = true;
    }

    void print_stats(FILE* f) const {
        if (!enabled) return;
        int held = 0;
        for (const auto& s : slots) if (s.h_kv != nullptr) ++held;
        std::fprintf(f, "[PrefixCache] hits=%llu misses=%llu spills=%llu restores=%llu spill_skips=%llu kv_evictions=%llu "
                        "kv_slots=%d/%zu bytes_used=%zu (%.1f MiB of %.1f MiB budget) saved_tokens=%llu\n",
                     (unsigned long long)hits, (unsigned long long)misses, (unsigned long long)spills,
                     (unsigned long long)restores, (unsigned long long)spill_skips, (unsigned long long)kv_evictions,
                     held, slots.size(), bytes_used, (double)bytes_used / BYTES_PER_MIB,
                     (double)budget_bytes / BYTES_PER_MIB, (unsigned long long)saved_tokens_total);
    }

    static KvLayout kv_layout(int pos, const KvView& v) {
        KvLayout L;
        const size_t toks = (size_t)pos;
        const size_t groups = toks / (size_t)v.idx_group_tokens;
        L.bytes[KV_SEC_K]        = toks * v.kv_tok_bytes;
        L.bytes[KV_SEC_V]        = toks * v.kv_tok_bytes;
        L.bytes[KV_SEC_K_SCALES] = toks * v.scale_tok_bytes;
        L.bytes[KV_SEC_V_SCALES] = toks * v.scale_tok_bytes;
        L.bytes[KV_SEC_IDX_GRP]  = groups * v.idx_grp_bytes;
        L.bytes[KV_SEC_IDX_SC]   = groups * v.idx_sc_bytes;
        size_t cur = 0;
        for (int sec = 0; sec < KV_SECTIONS; ++sec) {
            L.off[sec] = cur;
            cur += align_up(L.bytes[sec]);
        }
        L.layer_bytes = cur;
        L.total_bytes = cur * (size_t)v.n_layers;
        return L;
    }

    static void* kv_device_ptr(const KvView& v, int sec, int q) {
        switch (sec) {
            case KV_SEC_K:        return v.k[q];
            case KV_SEC_V:        return v.v[q];
            case KV_SEC_K_SCALES: return v.k_scales[q];
            case KV_SEC_V_SCALES: return v.v_scales[q];
            case KV_SEC_IDX_GRP:  return v.idx_k_grp[q];
            default:              return v.idx_k_sc[q];
        }
    }

    // Free a slot's host KV copy. The slot's checkpoint itself is left as it is.
    void release_kv(Slot& s) {
        if (s.h_kv != nullptr) {
            mem.release(s.h_kv);
            s.h_kv = nullptr;
            bytes_used -= std::min(bytes_used, s.kv_bytes);
        }
        s.kv_bytes = 0;
        s.kv_pos = 0;
    }

    void clear_slot(Slot& s) {
        release_kv(s);
        s.pos = 0;
        s.prefix_ids.clear();
    }

    bool slot_is_prefix_of(const Slot& s, const int64_t* toks, size_t n) const {
        if (s.pos <= 0 || (size_t)s.pos > n || (int)s.prefix_ids.size() != s.pos) return false;
        return std::memcmp(s.prefix_ids.data(), toks, (size_t)s.pos * sizeof(int64_t)) == 0;
    }

    void destroy() {
        for (auto& s : slots) {
            if (s.h_blob != nullptr) {
                mem.release(s.h_blob);
                s.h_blob = nullptr;
            }
            release_kv(s);
        }
        slots.clear();
        regions.clear();
        region_off.clear();
        live_tokens.clear();
        blob_bytes = 0;
        bytes_used = 0;
        enabled = false;
    }

    // Drop everything, KV-holding slots included. For anything that changes what a stored KV means (weights, KV mode).
    void invalidate_all() {
        for (auto& s : slots) clear_slot(s);
        live_tokens.clear();
    }

    // The live KV is about to stop meaning anything (a reset): drop the slots that depend on it. Slots that hold
    // their own KV stay. With no budget no slot holds KV, so this is invalidate_all().
    void invalidate_live() {
        live_tokens.clear();
        invalidate_after(0);
    }

    // Invalidate any live-dependent checkpoint that is no longer a prefix of live_tokens[0..valid_len-1].
    // Call it AFTER live_tokens has been set to what the live KV now holds. Slots that hold their own KV are not
    // touched, whichever conversation they belong to: their copy does not depend on the live buffers.
    void invalidate_after(int valid_len) {
        const size_t n = std::min((size_t)std::max(valid_len, 0), live_tokens.size());
        for (auto& s : slots) {
            if (s.pos <= 0 || s.kv_pos != 0) continue;
            if (!slot_is_prefix_of(s, live_tokens.data(), n)) clear_slot(s);
        }
    }

    // Find the deepest checkpoint the new request can resume from, strictly leaving at least 1 token in new_ids to
    // run through the target. A slot qualifies if
    //   (a) it is a prefix of both live_tokens (what the live KV holds now) and new_ids: nothing to copy; or
    //   (b) it holds its own KV and is a prefix of new_ids: *need_kv_restore is set, and the caller must restore_kv().
    // At equal depth (a) wins.
    int find_best_slot(const std::vector<int64_t>& new_ids, bool* need_kv_restore = nullptr) const {
        if (need_kv_restore != nullptr) *need_kv_restore = false;
        if (!enabled || new_ids.size() <= (size_t)MIN_PREFIX_TOKENS) return -1;
        const size_t max_pos = new_ids.size() - 1;
        size_t max_cmp = std::min(live_tokens.size(), max_pos);
        size_t lcp = 0;
        while (lcp < max_cmp && live_tokens[lcp] == new_ids[lcp]) ++lcp;
        const bool live_usable = (lcp >= (size_t)MIN_PREFIX_TOKENS);

        int best_idx = -1;
        int best_pos = 0;
        bool best_restore = false;
        for (int i = 0; i < (int)slots.size(); ++i) {
            const Slot& s = slots[i];
            if (s.pos <= 0 || (size_t)s.pos > max_pos) continue;
            if ((int)s.prefix_ids.size() != s.pos) continue;
            const bool on_live = live_usable && (size_t)s.pos <= lcp;
            const bool holds_kv = (s.h_kv != nullptr && s.kv_pos == s.pos);
            if (!on_live && !holds_kv) continue;
            // Verify exact token identity against new_ids
            if (std::memcmp(s.prefix_ids.data(), new_ids.data(), (size_t)s.pos * sizeof(int64_t)) != 0) continue;
            const bool restore = !on_live;
            if (s.pos > best_pos || (s.pos == best_pos && best_restore && !restore)) {
                best_pos = s.pos;
                best_idx = i;
                best_restore = restore;
            }
        }
        if (need_kv_restore != nullptr) *need_kv_restore = (best_idx >= 0 && best_restore);
        return best_idx;
    }

    // The deepest slot that is a prefix of live_tokens, i.e. whose KV rows [0, pos) are in the live buffers right now.
    int deepest_live_slot() const {
        int best_idx = -1;
        int best_pos = 0;
        for (int i = 0; i < (int)slots.size(); ++i) {
            const Slot& s = slots[i];
            if (!slot_is_prefix_of(s, live_tokens.data(), live_tokens.size())) continue;
            if (s.pos > best_pos || (s.pos == best_pos && s.kv_pos != 0)) {
                best_pos = s.pos;
                best_idx = i;
            }
        }
        return best_idx;
    }

    // Call BEFORE live KV rows at or above `keep_pos` are overwritten: before a reset (keep_pos 0), before
    // restore_kv() of another slot (keep_pos 0), and before resuming the live conversation from a checkpoint at
    // keep_pos (rows below it stay as they are).
    // If the deepest checkpoint of the live conversation lies above keep_pos and does not hold its KV yet, copy rows
    // [0, pos) and groups [0, pos / idx_group_tokens) of every layer device -> host. Other KV-holding slots are
    // evicted, least recently used first, to stay within budget_bytes; `protect_idx` (the slot about to be resumed)
    // is never evicted. If the copy cannot fit, nothing is evicted and nothing is copied: that conversation will miss
    // later. Returns true iff a copy was taken. Does nothing when budget_bytes == 0.
    bool spill_live_kv(const KvView& v, int protect_idx = -1, int keep_pos = 0) {
        if (!enabled || budget_bytes == 0 || live_tokens.empty()) return false;
        const int idx = deepest_live_slot();
        if (idx < 0) return false;
        Slot& s = slots[idx];
        if (s.kv_pos != 0 || s.pos <= keep_pos) return false;

        const KvLayout L = kv_layout(s.pos, v);
        size_t reclaimable = 0;
        for (int i = 0; i < (int)slots.size(); ++i) {
            if (i != idx && i != protect_idx && slots[i].h_kv != nullptr) reclaimable += slots[i].kv_bytes;
        }
        if (L.total_bytes > budget_bytes || bytes_used - reclaimable + L.total_bytes > budget_bytes) {
            spill_skips++;
            return false;
        }
        while (bytes_used + L.total_bytes > budget_bytes) {
            int victim = -1;
            for (int i = 0; i < (int)slots.size(); ++i) {
                if (i == idx || i == protect_idx || slots[i].h_kv == nullptr) continue;
                if (victim < 0 || slots[i].stamp < slots[victim].stamp) victim = i;
            }
            if (victim < 0) { // cannot happen: `reclaimable` covered the shortfall
                spill_skips++;
                return false;
            }
            clear_slot(slots[victim]);
            kv_evictions++;
        }

        uint8_t* buf = static_cast<uint8_t*>(mem.alloc(L.total_bytes));
        if (buf == nullptr) {
            std::fprintf(stderr, "WARNING: prefix cache could not allocate %.1f MiB for a slot's KV; this conversation will miss.\n",
                         (double)L.total_bytes / BYTES_PER_MIB);
            spill_skips++;
            return false;
        }
        for (int q = 0; q < v.n_layers; ++q) {
            uint8_t* layer = buf + (size_t)q * L.layer_bytes;
            for (int sec = 0; sec < KV_SECTIONS; ++sec) {
                if (L.bytes[sec] == 0) continue;
                mem.to_host(layer + L.off[sec], kv_device_ptr(v, sec, q), L.bytes[sec]);
            }
        }
        mem.sync();
        s.h_kv = buf;
        s.kv_bytes = L.total_bytes;
        s.kv_pos = s.pos;
        bytes_used += L.total_bytes;
        spills++;
        return true;
    }

    // Copy a KV-holding slot's rows [0, pos) and groups host -> device, into the same buffers they were read from.
    // The caller then runs restore_checkpoint() and sets its position exactly as on a hit that needs no copy.
    // Returns false (nothing copied) if the slot holds no KV or was saved under another layout.
    bool restore_kv(int slot_idx, const KvView& v) {
        Slot& s = slots[slot_idx];
        if (s.h_kv == nullptr || s.kv_pos <= 0 || s.kv_pos != s.pos) return false;
        const KvLayout L = kv_layout(s.kv_pos, v);
        if (L.total_bytes != s.kv_bytes) return false;
        for (int q = 0; q < v.n_layers; ++q) {
            const uint8_t* layer = s.h_kv + (size_t)q * L.layer_bytes;
            for (int sec = 0; sec < KV_SECTIONS; ++sec) {
                if (L.bytes[sec] == 0) continue;
                mem.to_device(kv_device_ptr(v, sec, q), layer + L.off[sec], L.bytes[sec]);
            }
        }
        mem.sync();
        restores++;
        return true;
    }

    int choose_victim_slot(int pos, const int64_t* tokens_ptr) const {
        // Reuse existing slot at exact same pos if present. A slot that holds its own KV may belong to another
        // conversation that happens to have a checkpoint at the same depth: reuse it only for the same tokens.
        for (int i = 0; i < (int)slots.size(); ++i) {
            if (slots[i].pos != pos) continue;
            if (slots[i].kv_pos == 0 || slot_is_prefix_of(slots[i], tokens_ptr, (size_t)pos)) return i;
        }
        // Otherwise pick an empty slot first
        for (int i = 0; i < (int)slots.size(); ++i) {
            if (slots[i].pos == 0) return i;
        }
        // Otherwise evict the least recently used slot
        int victim = 0;
        uint64_t min_stamp = slots[0].stamp;
        for (int i = 1; i < (int)slots.size(); ++i) {
            if (slots[i].stamp < min_stamp) {
                min_stamp = slots[i].stamp;
                victim = i;
            }
        }
        return victim;
    }

    // Save the recurrent state as it stands after exactly `pos` tokens of `tokens_ptr`.
    void save_checkpoint(int pos, const int64_t* tokens_ptr) {
        if (!enabled || pos <= 0 || (pos % align_tokens) != 0) return;
        int idx = choose_victim_slot(pos, tokens_ptr);
        Slot& s = slots[idx];
        // The new checkpoint depends on the live KV; whatever host KV the slot carried goes with the old one.
        if (s.h_kv != nullptr) {
            release_kv(s);
            kv_evictions++;
        }
        if (s.h_blob == nullptr) {
            s.h_blob = static_cast<uint8_t*>(mem.alloc(blob_bytes));
            if (s.h_blob == nullptr) {
                std::fprintf(stderr, "WARNING: prefix cache could not allocate %.1f MiB for a checkpoint; not saved.\n",
                             (double)blob_bytes / BYTES_PER_MIB);
                clear_slot(s);
                return;
            }
        }
        s.pos = pos;
        s.stamp = ++clock_tick;
        s.prefix_ids.assign(tokens_ptr, tokens_ptr + pos);
        for (size_t r = 0; r < regions.size(); ++r) {
            mem.to_host(s.h_blob + region_off[r], regions[r].ptr, regions[r].bytes);
        }
        mem.sync();
    }

    // Copy a slot's recurrent state back. Returns the position to resume reading from.
    int restore_checkpoint(int slot_idx) {
        Slot& s = slots[slot_idx];
        s.stamp = ++clock_tick;
        for (size_t r = 0; r < regions.size(); ++r) {
            mem.to_device(regions[r].ptr, s.h_blob + region_off[r], regions[r].bytes);
        }
        mem.sync();
        hits++;
        saved_tokens_total += (uint64_t)s.pos;
        return s.pos;
    }

    // Everything a request does before its first chunk, in order: pick the slot, let the conversation that is about
    // to be overwritten keep its KV, bring the chosen slot's KV and recurrent state back, and record what the live
    // KV now holds. On a miss (slot == -1) the caller must reset its recurrent state and start at 0; on a hit it
    // must set its position counters to start_pos and read ids[start_pos..] in chunks of the same size as ever.
    Resume begin_request(const std::vector<int64_t>& ids, const KvView& v) {
        Resume r;
        if (!enabled) return r;
        bool need_kv_restore = false;
        int slot_idx = find_best_slot(ids, &need_kv_restore);
        if (budget_bytes > 0) {
            // This request is about to overwrite live KV rows: all of them on a miss or on a restore of another
            // conversation, those above the checkpoint when resuming the live one. Let the live conversation's
            // deepest checkpoint take its copy first.
            const int keep_pos = (slot_idx >= 0 && !need_kv_restore) ? slots[slot_idx].pos : 0;
            spill_live_kv(v, slot_idx, keep_pos);
            if (slot_idx >= 0 && need_kv_restore && !restore_kv(slot_idx, v)) slot_idx = -1;
        }
        if (slot_idx >= 0) {
            r.slot = slot_idx;
            r.kv_restored = need_kv_restore;
            r.start_pos = restore_checkpoint(slot_idx);
            live_tokens.assign(ids.begin(), ids.begin() + r.start_pos);
            invalidate_after(r.start_pos);
        } else {
            misses++;
            invalidate_live();
        }
        return r;
    }

    // The position the request's checkpoint is taken at: the last chunk boundary strictly below n_tokens, which the
    // chunk loop reaches anyway on a cold read and on a resumed one. 0 = none.
    int checkpoint_target(int n_tokens) const {
        return (enabled && n_tokens > 0) ? (((n_tokens - 1) / align_tokens) * align_tokens) : 0;
    }

    // The prompt has been read to its end: the live KV rows [0, ids.size()) are this prompt's.
    void set_live(const std::vector<int64_t>& ids) {
        if (enabled) live_tokens.assign(ids.begin(), ids.end());
    }

    // One more token has been committed to the live KV (a decoded token that was fed back, or an accepted draft token).
    void push_live(int64_t tok) {
        if (enabled) live_tokens.push_back(tok);
    }
};

} // namespace q4pc
