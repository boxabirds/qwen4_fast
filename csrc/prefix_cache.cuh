#pragma once

#include "model_format_iq.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// The KV copies below are checked with the including engine's CUDA_CHECK, so this header must be included after
// that macro is defined.
#ifndef CUDA_CHECK
#error "prefix_cache.cuh must be included after CUDA_CHECK is defined"
#endif

namespace q4iq {

// The engine's QSA attention KV and pooled index, as the prefix cache needs to see them: one device pointer per QSA
// layer and the bytes one token occupies in each buffer. The cache copies rows [0, pos) and groups [0, pos / 4) and
// nothing else, so it needs no other knowledge of the KV mode.
struct PrefixKvView {
    void* const*   d_k         = nullptr; // [NUM_QSA_LAYERS] -> [max_seq * kv_tok_bytes]
    void* const*   d_v         = nullptr; // [NUM_QSA_LAYERS] -> [max_seq * kv_tok_bytes]
    half* const*   d_k_scales  = nullptr; // [NUM_QSA_LAYERS] -> [max_seq * scale_tok_bytes] (unused when 0)
    half* const*   d_v_scales  = nullptr; // [NUM_QSA_LAYERS] -> [max_seq * scale_tok_bytes] (unused when 0)
    int8_t* const* d_idx_k_grp = nullptr; // [NUM_QSA_LAYERS] -> [max_groups * IDX_GRP_BYTES]
    float* const*  d_idx_k_sc  = nullptr; // [NUM_QSA_LAYERS] -> [max_groups * IDX_GRP_SC_BYTES]
    size_t kv_tok_bytes    = 0;           // bytes of K (and of V) per token per layer
    size_t scale_tok_bytes = 0;           // bytes of K scales (and of V scales) per token per layer; 0 for BF16
};

// ============================================================================
// Hybrid Prefix Cache for Qwen4-35B-A3B (30x GDN + PLE + 10x QSA tail + DF2)
//
// Checkpoints are strictly 64-token aligned (pos % 64 == 0), matching both
// ElasticKV's KV_PAGE_TOKENS=64 and QSA's compress_ratio=4. Therefore all QSA
// KV pages and compressed indexer groups for tokens [0..pos-1] remain valid
// in-place in VRAM/ElasticKV without needing any KV-cache copy!
//
// Host RAM footprint per slot (~73 MiB pinned):
//   - 30 x GDN recurrent states : 30 * 32 * 128 * 128 * 4B = 60.00 MiB
//   - 30 x GDN conv1d states    : 30 * 3 * 8192 * 4B       =  2.81 MiB
//   - PLE conv + prev tokens    : 9 * 8192 * 2B + 16B      =  0.14 MiB
//   - 10 x QSA indexer tail     : 10 * 3 * 128 * 2B        =  0.01 MiB
//   - 5 x DFlash2 KV ring (2048): 5 * 2 * 2048 * 256 * 2B  = 10.00 MiB
//
// Several conversations (budget_bytes > 0, off by default)
// ---------------------------------------------------------
// The paragraph above holds for ONE conversation: a checkpoint is only usable while the KV in VRAM still belongs to
// its conversation. With a budget, a slot can also carry its own copy of the KV rows [0, pos) and index groups
// [0, pos / 4) in pinned host RAM. The copy is lazy: it is taken by spill_live_kv() just before another request
// overwrites the KV, which is safe because nothing writes below a checkpoint's position after the checkpoint is taken
// (every store, tree compaction and group commit lands at or above the current position). A slot is therefore in
// one of two states:
//   - live-dependent (kv_pos == 0): valid only while prefix_ids is a prefix of live_tokens;
//   - KV-holding     (kv_pos == pos): self-contained; survives other requests until it is evicted (least recently
//     used first) or overwritten by a new checkpoint.
// With budget_bytes == 0 no slot ever holds KV and every function below behaves as it did before the budget existed.
// ============================================================================
struct HybridPrefixCache {
    static constexpr size_t GDN_STATE_BYTES = 32ULL * 128 * 128 * sizeof(float);       // 2 MiB
    static constexpr size_t GDN_CONV_BYTES  = 3ULL * GDN_QKV_DIM * sizeof(float);      // 96 KiB
    static constexpr size_t PLE_CONV_BYTES  = 9ULL * HC_DIM * sizeof(__nv_bfloat16);   // 144 KiB
    static constexpr size_t PLE_PREV_BYTES  = 2ULL * sizeof(int64_t);                  // 16 B
    static constexpr size_t IDX_TAIL_BYTES  = 3ULL * 128 * sizeof(__nv_bfloat16);      // 768 B
    static constexpr size_t DF_KV_BYTES     = (size_t)DF_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16); // 1 MiB

    static constexpr int    MIN_PREFIX_TOKENS = 64;                    // shortest prefix worth resuming from
    static constexpr int    IDX_GROUP_TOKENS  = 4;                     // QSA compress_ratio: tokens per index group
    static constexpr size_t IDX_GRP_BYTES     = 128 * sizeof(int8_t);  // pooled index key per group
    static constexpr size_t IDX_GRP_SC_BYTES  = sizeof(float);         // its scale
    static constexpr double BYTES_PER_MIB     = 1024.0 * 1024.0;
    static constexpr double BYTES_PER_GIB     = 1024.0 * 1024.0 * 1024.0;

    // The six per-layer ranges a KV-holding slot carries, in the order they are laid out in Slot::h_kv.
    enum KvSection { KV_SEC_K = 0, KV_SEC_V, KV_SEC_K_SCALES, KV_SEC_V_SCALES, KV_SEC_IDX_GRP, KV_SEC_IDX_SC, KV_SECTIONS };

    struct KvLayout {
        size_t bytes[KV_SECTIONS] = {}; // bytes copied per layer for each section
        size_t off[KV_SECTIONS]   = {}; // offset of each section inside one layer's block
        size_t layer_bytes = 0;         // size of one layer's block
        size_t total_bytes = 0;         // NUM_QSA_LAYERS * layer_bytes
    };

    struct Slot {
        int pos = 0; // token count captured (always > 0 and pos % 64 == 0 when valid)
        uint64_t stamp = 0;
        std::vector<int64_t> prefix_ids;
        uint8_t* h_blob = nullptr;
        size_t blob_bytes = 0;
        bool has_df = false;

        // Offsets inside h_blob
        size_t off_gdn_state = 0;
        size_t off_gdn_conv  = 0;
        size_t off_ple_conv  = 0;
        size_t off_ple_prev  = 0;
        size_t off_idx_tail  = 0;
        size_t off_df_k      = 0;
        size_t off_df_v      = 0;

        // Optional host copy of the attention KV for [0, kv_pos). kv_pos is 0 (not held) or equal to pos.
        uint8_t* h_kv = nullptr;
        size_t kv_bytes = 0;
        int kv_pos = 0;
    };

    std::vector<Slot> slots;
    std::vector<int64_t> live_tokens; // Exact tokens currently reflected in QSA KV [0..live_tokens.size()-1]
    uint64_t clock_tick = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t saved_tokens_total = 0;
    uint64_t spills = 0;        // device -> host KV copies taken
    uint64_t spill_skips = 0;   // copies not taken because the budget (or the host allocation) did not allow it
    uint64_t restores = 0;      // host -> device KV copies
    uint64_t kv_evictions = 0;  // KV-holding slots dropped to make room
    size_t bytes_used = 0;      // pinned host bytes held by KV copies (the per-slot state blobs are not counted)
    size_t budget_bytes = 0;    // 0 = slots never hold KV (one conversation)
    bool enabled = false;

    static size_t align64(size_t n) { return (n + 63ULL) & ~63ULL; }

    void init(int num_slots, bool with_dflash, size_t kv_budget_bytes = 0) {
        destroy();
        budget_bytes = 0;
        if (num_slots <= 0) {
            enabled = false;
            return;
        }
        budget_bytes = kv_budget_bytes;
        slots.resize(num_slots);
        for (int i = 0; i < num_slots; ++i) {
            Slot& s = slots[i];
            s.has_df = with_dflash;
            size_t cur = 0;
            s.off_gdn_state = cur; cur += align64(30ULL * GDN_STATE_BYTES);
            s.off_gdn_conv  = cur; cur += align64(30ULL * GDN_CONV_BYTES);
            s.off_ple_conv  = cur; cur += align64(PLE_CONV_BYTES);
            s.off_ple_prev  = cur; cur += align64(PLE_PREV_BYTES);
            s.off_idx_tail  = cur; cur += align64((size_t)NUM_QSA_LAYERS * IDX_TAIL_BYTES);
            if (with_dflash) {
                s.off_df_k = cur; cur += align64((size_t)DF_NUM_LAYERS * DF_KV_BYTES);
                s.off_df_v = cur; cur += align64((size_t)DF_NUM_LAYERS * DF_KV_BYTES);
            }
            s.blob_bytes = cur;
            cudaError_t rc = cudaHostAlloc(&s.h_blob, s.blob_bytes, cudaHostAllocDefault);
            if (rc != cudaSuccess) {
                cudaGetLastError();
                fprintf(stderr, "WARNING: HybridPrefixCache failed to allocate %.1f MiB pinned RAM for slot %d; truncating to %d slots.\n",
                        (double)s.blob_bytes / (1024.0 * 1024.0), i, i);
                slots.resize(i);
                break;
            }
        }
        enabled = !slots.empty();
        if (enabled) {
            double mb_each = (double)slots[0].blob_bytes / (1024.0 * 1024.0);
            printf("HybridPrefixCache initialized: %zu slots x %.1f MiB = %.1f MiB pinned RAM\n",
                   slots.size(), mb_each, mb_each * (double)slots.size());
            if (budget_bytes > 0) {
                printf("HybridPrefixCache KV budget: %.2f GiB pinned RAM (slots keep their KV; conversations can alternate)\n",
                       (double)budget_bytes / BYTES_PER_GIB);
            } else {
                printf("HybridPrefixCache KV budget: 0 (off; the cache serves one conversation at a time)\n");
            }
        } else {
            budget_bytes = 0;
        }
    }

    void print_stats(FILE* f) const {
        if (!enabled) return;
        int held = 0;
        for (const auto& s : slots) if (s.h_kv != nullptr) ++held;
        fprintf(f, "[PrefixCache] hits=%llu misses=%llu spills=%llu restores=%llu spill_skips=%llu kv_evictions=%llu "
                   "kv_slots=%d/%zu bytes_used=%zu (%.1f MiB of %.1f MiB budget) saved_tokens=%llu\n",
                (unsigned long long)hits, (unsigned long long)misses, (unsigned long long)spills,
                (unsigned long long)restores, (unsigned long long)spill_skips, (unsigned long long)kv_evictions,
                held, slots.size(), bytes_used, (double)bytes_used / BYTES_PER_MIB,
                (double)budget_bytes / BYTES_PER_MIB, (unsigned long long)saved_tokens_total);
    }

    static KvLayout kv_layout(int pos, const PrefixKvView& v) {
        KvLayout L;
        const size_t toks = (size_t)pos;
        const size_t groups = toks / IDX_GROUP_TOKENS;
        L.bytes[KV_SEC_K]        = toks * v.kv_tok_bytes;
        L.bytes[KV_SEC_V]        = toks * v.kv_tok_bytes;
        L.bytes[KV_SEC_K_SCALES] = toks * v.scale_tok_bytes;
        L.bytes[KV_SEC_V_SCALES] = toks * v.scale_tok_bytes;
        L.bytes[KV_SEC_IDX_GRP]  = groups * IDX_GRP_BYTES;
        L.bytes[KV_SEC_IDX_SC]   = groups * IDX_GRP_SC_BYTES;
        size_t cur = 0;
        for (int sec = 0; sec < KV_SECTIONS; ++sec) {
            L.off[sec] = cur;
            cur += align64(L.bytes[sec]);
        }
        L.layer_bytes = cur;
        L.total_bytes = cur * (size_t)NUM_QSA_LAYERS;
        return L;
    }

    static void* kv_device_ptr(const PrefixKvView& v, int sec, int q) {
        switch (sec) {
            case KV_SEC_K:        return v.d_k[q];
            case KV_SEC_V:        return v.d_v[q];
            case KV_SEC_K_SCALES: return v.d_k_scales[q];
            case KV_SEC_V_SCALES: return v.d_v_scales[q];
            case KV_SEC_IDX_GRP:  return v.d_idx_k_grp[q];
            default:              return v.d_idx_k_sc[q];
        }
    }

    // Free a slot's host KV copy. The slot's checkpoint itself is left as it is.
    void release_kv(Slot& s) {
        if (s.h_kv != nullptr) {
            cudaError_t rc = cudaFreeHost(s.h_kv);
            if (rc != cudaSuccess && rc != cudaErrorCudartUnloading) cudaGetLastError();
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
            if (s.h_blob) {
                cudaError_t rc = cudaFreeHost(s.h_blob);
                if (rc != cudaSuccess && rc != cudaErrorCudartUnloading) cudaGetLastError();
                s.h_blob = nullptr;
            }
        }
        for (auto& s : slots) release_kv(s);
        slots.clear();
        live_tokens.clear();
        bytes_used = 0;
        enabled = false;
    }

    ~HybridPrefixCache() { destroy(); }

    // Drop everything, KV-holding slots included. For anything that changes what a stored KV means (weights, KV mode).
    void invalidate_all() {
        for (auto& s : slots) clear_slot(s);
        live_tokens.clear();
    }

    // The KV in VRAM is about to stop meaning anything (a reset): drop the slots that depend on it. Slots that hold
    // their own KV stay. With no budget no slot holds KV, so this is invalidate_all().
    void invalidate_live() {
        live_tokens.clear();
        invalidate_after(0);
    }

    // Invalidate any live-dependent checkpoint that is no longer a prefix of live_tokens[0..valid_len-1].
    // Call it AFTER live_tokens has been set to what the KV in VRAM now holds. Slots that hold their own KV are not
    // touched, whichever conversation they belong to: their copy does not depend on VRAM.
    void invalidate_after(int valid_len) {
        const size_t n = std::min((size_t)std::max(valid_len, 0), live_tokens.size());
        for (auto& s : slots) {
            if (s.pos <= 0 || s.kv_pos != 0) continue;
            if (!slot_is_prefix_of(s, live_tokens.data(), n)) clear_slot(s);
        }
    }

    // Find the deepest checkpoint the new request can resume from, strictly leaving at least 1 token in new_ids to
    // run through forward_target_body. A slot qualifies if
    //   (a) it is a prefix of both live_tokens (what the QSA KV in VRAM holds now) and new_ids: nothing to copy; or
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

    // The deepest slot that is a prefix of live_tokens, i.e. whose KV rows [0, pos) are in VRAM right now.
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

    // Call BEFORE rows of the KV in VRAM at or above `keep_pos` are overwritten: before a reset (keep_pos 0), before
    // restore_kv() of another slot (keep_pos 0), and before resuming the live conversation from a checkpoint at
    // keep_pos (rows below it stay as they are).
    // If the deepest checkpoint of the live conversation lies above keep_pos and does not hold its KV yet, copy rows
    // [0, pos) and groups [0, pos / 4) of every QSA layer device -> host, synchronously on `stream` (the stream every
    // KV write is ordered on; the copy is queued behind them and waited for). Other KV-holding slots are evicted, least
    // recently used first, to stay within budget_bytes; `protect_idx` (the slot about to be resumed) is never evicted.
    // If the copy cannot fit, nothing is evicted and nothing is copied: that conversation will miss later.
    // Returns true iff a copy was taken. Does nothing when budget_bytes == 0.
    bool spill_live_kv(const PrefixKvView& v, cudaStream_t stream, int protect_idx = -1, int keep_pos = 0) {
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

        uint8_t* buf = nullptr;
        cudaError_t rc = cudaHostAlloc(&buf, L.total_bytes, cudaHostAllocDefault);
        if (rc != cudaSuccess) {
            cudaGetLastError();
            fprintf(stderr, "WARNING: HybridPrefixCache could not pin %.1f MiB for a slot's KV; this conversation will miss.\n",
                    (double)L.total_bytes / BYTES_PER_MIB);
            spill_skips++;
            return false;
        }
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            uint8_t* layer = buf + (size_t)q * L.layer_bytes;
            for (int sec = 0; sec < KV_SECTIONS; ++sec) {
                if (L.bytes[sec] == 0) continue;
                CUDA_CHECK(cudaMemcpyAsync(layer + L.off[sec], kv_device_ptr(v, sec, q), L.bytes[sec],
                                           cudaMemcpyDeviceToHost, stream));
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        s.h_kv = buf;
        s.kv_bytes = L.total_bytes;
        s.kv_pos = s.pos;
        bytes_used += L.total_bytes;
        spills++;
        return true;
    }

    // Copy a KV-holding slot's rows [0, pos) and groups [0, pos / 4) host -> device, into the same buffers they were
    // read from, and wait for it. The caller then runs restore_checkpoint() and sets its position exactly as on a hit
    // that needs no copy. Returns false (nothing copied) if the slot holds no KV or was saved under another layout.
    bool restore_kv(int slot_idx, const PrefixKvView& v, cudaStream_t stream) {
        Slot& s = slots[slot_idx];
        if (s.h_kv == nullptr || s.kv_pos <= 0 || s.kv_pos != s.pos) return false;
        const KvLayout L = kv_layout(s.kv_pos, v);
        if (L.total_bytes != s.kv_bytes) return false;
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            const uint8_t* layer = s.h_kv + (size_t)q * L.layer_bytes;
            for (int sec = 0; sec < KV_SECTIONS; ++sec) {
                if (L.bytes[sec] == 0) continue;
                CUDA_CHECK(cudaMemcpyAsync(kv_device_ptr(v, sec, q), layer + L.off[sec], L.bytes[sec],
                                           cudaMemcpyHostToDevice, stream));
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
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
        // Otherwise evict LRU slot (keeping slot 0 if it's the earliest shared prefix? LRU naturally keeps hot ones)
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

    void save_checkpoint(
        int pos,
        const int64_t* tokens_ptr,
        float* const* d_gdn_state,
        float* const* d_gdn_conv_state,
        const __nv_bfloat16* d_ple_conv_state,
        const int64_t* d_ple_prev,
        __nv_bfloat16* const* d_idx_tail,
        __nv_bfloat16* const* d_df_k_cache,
        __nv_bfloat16* const* d_df_v_cache,
        bool has_dflash,
        cudaStream_t stream
    ) {
        if (!enabled || pos <= 0 || (pos & 63) != 0) return;
        int idx = choose_victim_slot(pos, tokens_ptr);
        Slot& s = slots[idx];
        // The new checkpoint depends on the KV in VRAM; whatever host KV the slot carried goes with the old one.
        if (s.h_kv != nullptr) {
            release_kv(s);
            kv_evictions++;
        }
        s.pos = pos;
        s.stamp = ++clock_tick;
        s.prefix_ids.assign(tokens_ptr, tokens_ptr + pos);

        for (int i = 0; i < 30; ++i) {
            cudaMemcpyAsync(s.h_blob + s.off_gdn_state + (size_t)i * GDN_STATE_BYTES,
                            d_gdn_state[i], GDN_STATE_BYTES, cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(s.h_blob + s.off_gdn_conv + (size_t)i * GDN_CONV_BYTES,
                            d_gdn_conv_state[i], GDN_CONV_BYTES, cudaMemcpyDeviceToHost, stream);
        }
        cudaMemcpyAsync(s.h_blob + s.off_ple_conv, d_ple_conv_state, PLE_CONV_BYTES, cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(s.h_blob + s.off_ple_prev, d_ple_prev, PLE_PREV_BYTES, cudaMemcpyDeviceToHost, stream);
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            cudaMemcpyAsync(s.h_blob + s.off_idx_tail + (size_t)q * IDX_TAIL_BYTES,
                            d_idx_tail[q], IDX_TAIL_BYTES, cudaMemcpyDeviceToHost, stream);
        }
        if (has_dflash && s.has_df) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                cudaMemcpyAsync(s.h_blob + s.off_df_k + (size_t)l * DF_KV_BYTES,
                                d_df_k_cache[l], DF_KV_BYTES, cudaMemcpyDeviceToHost, stream);
                cudaMemcpyAsync(s.h_blob + s.off_df_v + (size_t)l * DF_KV_BYTES,
                                d_df_v_cache[l], DF_KV_BYTES, cudaMemcpyDeviceToHost, stream);
            }
        }
    }

    int restore_checkpoint(
        int slot_idx,
        float* const* d_gdn_state,
        float* const* d_gdn_conv_state,
        __nv_bfloat16* d_ple_conv_state,
        int64_t* d_ple_prev,
        __nv_bfloat16* const* d_idx_tail,
        __nv_bfloat16* const* d_df_k_cache,
        __nv_bfloat16* const* d_df_v_cache,
        bool has_dflash,
        cudaStream_t stream
    ) {
        Slot& s = slots[slot_idx];
        s.stamp = ++clock_tick;
        for (int i = 0; i < 30; ++i) {
            cudaMemcpyAsync(d_gdn_state[i], s.h_blob + s.off_gdn_state + (size_t)i * GDN_STATE_BYTES,
                            GDN_STATE_BYTES, cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_gdn_conv_state[i], s.h_blob + s.off_gdn_conv + (size_t)i * GDN_CONV_BYTES,
                            GDN_CONV_BYTES, cudaMemcpyHostToDevice, stream);
        }
        cudaMemcpyAsync(d_ple_conv_state, s.h_blob + s.off_ple_conv, PLE_CONV_BYTES, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_ple_prev, s.h_blob + s.off_ple_prev, PLE_PREV_BYTES, cudaMemcpyHostToDevice, stream);
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            cudaMemcpyAsync(d_idx_tail[q], s.h_blob + s.off_idx_tail + (size_t)q * IDX_TAIL_BYTES,
                            IDX_TAIL_BYTES, cudaMemcpyHostToDevice, stream);
        }
        if (has_dflash && s.has_df) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                cudaMemcpyAsync(d_df_k_cache[l], s.h_blob + s.off_df_k + (size_t)l * DF_KV_BYTES,
                                DF_KV_BYTES, cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_df_v_cache[l], s.h_blob + s.off_df_v + (size_t)l * DF_KV_BYTES,
                                DF_KV_BYTES, cudaMemcpyHostToDevice, stream);
            }
        }
        hits++;
        saved_tokens_total += (uint64_t)s.pos;
        return s.pos;
    }
};

} // namespace q4iq
