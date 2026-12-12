// Host-side test of the prefix cache bookkeeping in csrc/prefix_cache_core.hpp. No weights, no GPU.
//
//   make -f Makefile.metal test-prefix-cache
//   (or: clang++ -O2 -std=c++17 -Wall -Wextra tools/test_prefix_cache_host.cpp -o test_prefix_cache_host && ./test_prefix_cache_host)
//
// A fake engine owns buffers shaped like the Metal engine's (attention KV rows, scales, pooled index groups,
// recurrent state, the PLE previous-token pair, a drafter ring) and a toy "model" in which everything written
// depends on everything a real forward pass would read: a chunk's output is a hash of the recurrent state and of
// every KV row and index group below it. So a wrong byte anywhere in what a checkpoint or a KV copy brings back
// changes the reply and every later buffer.
//
// FakeEngine::prefill / generate follow Qwen4MetalEngine::prefill / generate_spec / generate_nospec in
// csrc/metal/engine_metal.mm step for step (where the cache is asked, where the checkpoint is taken, what is pushed
// to the live token list, that verify passes scribble above the committed position). If that wiring changes there,
// change it here.
//
// Each scenario runs the same requests through a cached engine and through an engine with the cache off (a cold
// read of every prompt), in the order  A1 B1 A2 B2 T A3 B3  followed by  B4 C1 Cshort C1again, and asserts after
// every prefill and every reply that
//   - the reply tokens and the drafter's view of its ring are identical,
//   - KV rows [0, pos), scales, index groups [0, pos / 4) and the recurrent state are byte-identical,
//   - the request hit or missed, and copied KV back or not, exactly as expected for the budget.

#include "../csrc/prefix_cache_core.hpp"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

// ---- Shapes. The per-token sizes are the Metal engine's (csrc/metal/engine_metal.mm, KV_TOK_BYTES_*). ----
constexpr int    N_LAYERS          = 10;   // attention layers
constexpr size_t KV_TOK_BYTES_BF16 = 1024;
constexpr size_t KV_TOK_BYTES_INT8 = 512;
constexpr size_t KV_TOK_BYTES_INT4 = 256;
constexpr size_t SCALE_TOK_BYTES   = 32;   // INT8 / INT4 only
constexpr size_t IDX_GRP_BYTES     = 128;
constexpr size_t IDX_SC_BYTES      = 4;
constexpr int    IDX_GROUP_TOKENS  = 4;
constexpr int    MAX_SEQ           = 1024;
constexpr size_t UNUSED_SCALE_BUF  = 256;  // BF16 binds a dummy buffer for the scales, as the engine does

// Recurrent state, much smaller than the real one (the cache treats it as opaque regions).
constexpr int    N_STATE_BUFS      = 5;
constexpr size_t STATE_BUF_BYTES   = 4096;
constexpr size_t TAIL_BYTES        = 96;
constexpr int    RING_WIN          = 128;  // drafter sliding window, tokens (2048 in the engine); a power of two
constexpr size_t RING_ROW_BYTES    = 32;
constexpr int64_t EOS_ID           = 248044;

// ---- Conversation shapes ----
constexpr int LEN_A             = 150;
constexpr int LEN_B             = 260;
constexpr int LEN_C             = 200;
constexpr int LEN_TITLE         = 20;   // at most MIN_PREFIX_TOKENS: never checkpointed, never resumed
constexpr int LEN_QUESTION      = 40;
constexpr int REPLY_TOKENS      = 30;
constexpr int SHORT_PAST_CKPT   = 3;    // Cshort = C1 cut this many tokens past C1's checkpoint
constexpr int VERIFY_BLOCK      = 8;    // rows a verify pass writes
constexpr int DECODE_HASH_ROWS  = 16;   // KV rows a single-token step hashes (a chunk hashes all of them)
constexpr int VOCAB             = 5000;
constexpr int64_t TOKEN_BASE    = 1000;
constexpr int SLOTS_ONE_CONV    = 4;    // engine defaults
constexpr int SLOTS_WITH_BUDGET = 8;
constexpr size_t BUDGET_LARGE   = 512ull << 20;

constexpr uint64_t SPLITMIX_GAMMA = 0x9E3779B97F4A7C15ull;
constexpr uint64_t SPLITMIX_M1    = 0xBF58476D1CE4E5B9ull;
constexpr uint64_t SPLITMIX_M2    = 0x94D049BB133111EBull;

uint64_t mix(uint64_t x) {
    x += SPLITMIX_GAMMA;
    x = (x ^ (x >> 30)) * SPLITMIX_M1;
    x = (x ^ (x >> 27)) * SPLITMIX_M2;
    return x ^ (x >> 31);
}
uint64_t mix2(uint64_t a, uint64_t b) { return mix(a ^ mix(b)); }

void fill(void* dst, size_t n, uint64_t seed) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    uint64_t s = seed;
    size_t i = 0;
    for (; i + sizeof(uint64_t) <= n; i += sizeof(uint64_t)) {
        s = mix(s);
        std::memcpy(p + i, &s, sizeof(uint64_t));
    }
    if (i < n) {
        s = mix(s);
        std::memcpy(p + i, &s, n - i);
    }
}

uint64_t hash_bytes(const void* src, size_t n, uint64_t h) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    size_t i = 0;
    for (; i + sizeof(uint64_t) <= n; i += sizeof(uint64_t)) {
        uint64_t w;
        std::memcpy(&w, p + i, sizeof(uint64_t));
        h = (h ^ w) * SPLITMIX_M1;
        h ^= h >> 29;
    }
    for (; i < n; ++i) h = (h ^ p[i]) * SPLITMIX_M2;
    return mix(h);
}

int g_checks = 0;
int g_failures = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("    FAIL: %s\n", what.c_str());
    }
}

struct KvShape {
    const char* name;
    size_t kv_tok_bytes;
    size_t scale_tok_bytes;
};

using Cache = q4pc::PrefixCacheCore<q4pc::SharedMemory>;

struct FakeEngine {
    KvShape shape;
    int chunk;
    uint64_t scribble_salt; // differs per engine, so scratch rows above the committed position never match by luck

    std::vector<uint8_t> k[N_LAYERS], v[N_LAYERS], ks[N_LAYERS], vs[N_LAYERS], grp[N_LAYERS], sc[N_LAYERS];
    std::vector<uint8_t> state[N_STATE_BUFS];
    std::vector<uint8_t> tail;
    int64_t prev_toks[2] = {EOS_ID, EOS_ID};
    std::vector<uint8_t> ring;
    std::vector<uint64_t> taps; // per token of the last forward: what the drafter context is built from

    void* p_k[N_LAYERS]; void* p_v[N_LAYERS]; void* p_ks[N_LAYERS]; void* p_vs[N_LAYERS];
    void* p_grp[N_LAYERS]; void* p_sc[N_LAYERS];
    q4pc::KvView view;
    Cache cache;

    int cur_pos = 0;
    int df_ctx_len = 0;
    int64_t next_tok = 0;
    uint64_t scribbles = 0;

    FakeEngine(const KvShape& s, int chunk_tokens, int slots, size_t budget, uint64_t salt)
        : shape(s), chunk(chunk_tokens), scribble_salt(salt) {
        for (int q = 0; q < N_LAYERS; ++q) {
            k[q].assign((size_t)MAX_SEQ * s.kv_tok_bytes, 0);
            v[q].assign((size_t)MAX_SEQ * s.kv_tok_bytes, 0);
            ks[q].assign(s.scale_tok_bytes ? (size_t)MAX_SEQ * s.scale_tok_bytes : UNUSED_SCALE_BUF, 0);
            vs[q].assign(s.scale_tok_bytes ? (size_t)MAX_SEQ * s.scale_tok_bytes : UNUSED_SCALE_BUF, 0);
            grp[q].assign((size_t)(MAX_SEQ / IDX_GROUP_TOKENS) * IDX_GRP_BYTES, 0);
            sc[q].assign((size_t)(MAX_SEQ / IDX_GROUP_TOKENS) * IDX_SC_BYTES, 0);
            p_k[q] = k[q].data(); p_v[q] = v[q].data(); p_ks[q] = ks[q].data(); p_vs[q] = vs[q].data();
            p_grp[q] = grp[q].data(); p_sc[q] = sc[q].data();
        }
        for (auto& b : state) b.assign(STATE_BUF_BYTES, 0);
        tail.assign(TAIL_BYTES, 0);
        ring.assign((size_t)RING_WIN * RING_ROW_BYTES, 0);

        view.n_layers = N_LAYERS;
        view.k = p_k; view.v = p_v; view.k_scales = p_ks; view.v_scales = p_vs;
        view.idx_k_grp = p_grp; view.idx_k_sc = p_sc;
        view.kv_tok_bytes = s.kv_tok_bytes;
        view.scale_tok_bytes = s.scale_tok_bytes;
        view.idx_grp_bytes = IDX_GRP_BYTES;
        view.idx_sc_bytes = IDX_SC_BYTES;
        view.idx_group_tokens = IDX_GROUP_TOKENS;

        // Same order as Qwen4MetalEngine::init_prefix_cache: state, PLE conv (folded into `state` here), the PLE
        // previous-token pair, index tail, drafter ring.
        std::vector<q4pc::StateRegion> regions;
        for (auto& b : state) regions.push_back({b.data(), b.size()});
        regions.push_back({prev_toks, sizeof(prev_toks)});
        regions.push_back({tail.data(), tail.size()});
        regions.push_back({ring.data(), ring.size()});
        cache.init(slots, budget, chunk, regions);
    }

    // What a target forward pass at `base_pos` reads: the recurrent state and the KV rows and index groups below it.
    uint64_t context_hash(int base_pos, bool all_rows) const {
        uint64_t h = (uint64_t)base_pos;
        for (const auto& b : state) h = hash_bytes(b.data(), b.size(), h);
        h = hash_bytes(tail.data(), tail.size(), h);
        h = hash_bytes(prev_toks, sizeof(prev_toks), h);
        const int row0 = all_rows ? 0 : std::max(0, base_pos - DECODE_HASH_ROWS);
        const int g0 = row0 / IDX_GROUP_TOKENS, g1 = base_pos / IDX_GROUP_TOKENS;
        for (int q = 0; q < N_LAYERS; ++q) {
            h = hash_bytes(k[q].data() + (size_t)row0 * shape.kv_tok_bytes, (size_t)(base_pos - row0) * shape.kv_tok_bytes, h);
            h = hash_bytes(v[q].data() + (size_t)row0 * shape.kv_tok_bytes, (size_t)(base_pos - row0) * shape.kv_tok_bytes, h);
            h = hash_bytes(ks[q].data() + (size_t)row0 * shape.scale_tok_bytes, (size_t)(base_pos - row0) * shape.scale_tok_bytes, h);
            h = hash_bytes(vs[q].data() + (size_t)row0 * shape.scale_tok_bytes, (size_t)(base_pos - row0) * shape.scale_tok_bytes, h);
            h = hash_bytes(grp[q].data() + (size_t)g0 * IDX_GRP_BYTES, (size_t)(g1 - g0) * IDX_GRP_BYTES, h);
            h = hash_bytes(sc[q].data() + (size_t)g0 * IDX_SC_BYTES, (size_t)(g1 - g0) * IDX_SC_BYTES, h);
        }
        return h;
    }

    void write_row(int pos, uint64_t seed) {
        for (int q = 0; q < N_LAYERS; ++q) {
            const uint64_t s = mix2(seed, (uint64_t)q);
            fill(k[q].data() + (size_t)pos * shape.kv_tok_bytes, shape.kv_tok_bytes, mix2(s, 1));
            fill(v[q].data() + (size_t)pos * shape.kv_tok_bytes, shape.kv_tok_bytes, mix2(s, 2));
            if (shape.scale_tok_bytes) {
                fill(ks[q].data() + (size_t)pos * shape.scale_tok_bytes, shape.scale_tok_bytes, mix2(s, 3));
                fill(vs[q].data() + (size_t)pos * shape.scale_tok_bytes, shape.scale_tok_bytes, mix2(s, 4));
            }
            // As k_qsa_qkv_rope_store_kv: the pooled group is written when its last token is.
            if ((pos % IDX_GROUP_TOKENS) == IDX_GROUP_TOKENS - 1) {
                const int g = pos / IDX_GROUP_TOKENS;
                fill(grp[q].data() + (size_t)g * IDX_GRP_BYTES, IDX_GRP_BYTES, mix2(s, 5));
                fill(sc[q].data() + (size_t)g * IDX_SC_BYTES, IDX_SC_BYTES, mix2(s, 6));
            }
        }
    }

    // forward_target(..., is_verify = false): reads the context, writes B rows and the new recurrent state.
    void forward(const int64_t* toks, int B, int base_pos) {
        uint64_t h = context_hash(base_pos, /*all_rows=*/B > 1);
        taps.resize((size_t)B);
        for (int b = 0; b < B; ++b) {
            h = mix2(h, (uint64_t)toks[b] * SPLITMIX_GAMMA + (uint64_t)(base_pos + b));
            write_row(base_pos + b, h);
            taps[(size_t)b] = h;
        }
        for (int i = 0; i < N_STATE_BUFS; ++i) fill(state[i].data(), state[i].size(), mix2(h, 100 + (uint64_t)i));
        fill(tail.data(), tail.size(), mix2(h, 200));
        if (B >= 2) { prev_toks[0] = toks[B - 2]; prev_toks[1] = toks[B - 1]; }
        else        { prev_toks[0] = prev_toks[1]; prev_toks[1] = toks[0]; }
        next_tok = TOKEN_BASE + (int64_t)(mix2(h, 300) % VOCAB);
    }

    // encode_dflash2_commit_ctx: ring rows for positions [base_pos, base_pos + n) from the last forward's taps.
    void commit_ring(int n, int skip, int base_pos) {
        for (int i = 0; i < n; ++i) {
            const int slot = (base_pos + i) & (RING_WIN - 1);
            fill(ring.data() + (size_t)slot * RING_ROW_BYTES, RING_ROW_BYTES, mix2(taps[(size_t)(skip + i)], 400));
        }
    }

    // What dflash2_draft reads (k_df_attn): the ring rows of its sliding window below ctx_len.
    uint64_t draft_view(int ctx_len) const {
        uint64_t h = (uint64_t)ctx_len;
        for (int pos = std::max(0, ctx_len - RING_WIN + 1); pos < ctx_len; ++pos) {
            h = hash_bytes(ring.data() + (size_t)(pos & (RING_WIN - 1)) * RING_ROW_BYTES, RING_ROW_BYTES, h);
        }
        return h;
    }

    void reset_state() {
        cur_pos = 0;
        df_ctx_len = 0;
        cache.invalidate_live();
        prev_toks[0] = prev_toks[1] = EOS_ID;
        for (auto& b : state) std::fill(b.begin(), b.end(), 0);
        std::fill(tail.begin(), tail.end(), 0);
        // As the engine: KV rows, index groups and the drafter ring are not cleared.
    }

    // Qwen4MetalEngine::prefill.
    void prefill(const std::vector<int64_t>& ids) {
        const int N = (int)ids.size();
        const auto resume = cache.begin_request(ids, view);
        const int start_pos = resume.start_pos;
        if (resume.slot >= 0) {
            cur_pos = start_pos;
            df_ctx_len = start_pos;
        } else {
            reset_state();
        }
        const int ckpt_target = cache.checkpoint_target(N);
        // With the cache the ring is filled from one window below the checkpoint, not below the end of the prompt.
        const int df_win_start = std::max(0, (cache.enabled ? ckpt_target : N) - RING_WIN);
        for (int p = start_pos; p < N; p += chunk) {
            const int B = std::min(chunk, N - p);
            forward(ids.data() + p, B, p);
            if (p + B > df_win_start) {
                const int skip = std::max({0, df_win_start - p, B - RING_WIN});
                commit_ring(B - skip, skip, p + skip);
                df_ctx_len = p + B;
            }
            cur_pos = p + B;
            if (cur_pos == ckpt_target && cur_pos > start_pos) cache.save_checkpoint(cur_pos, ids.data());
        }
        cache.set_live(ids);
    }

    // A verify pass over a rejected draft: rows and groups at and above cur_pos are overwritten with scratch.
    void scribble_above() {
        for (int pos = cur_pos; pos < std::min(MAX_SEQ, cur_pos + VERIFY_BLOCK); ++pos) {
            write_row(pos, mix2(scribble_salt, ++scribbles));
        }
    }

    // generate_spec (spec = true) / generate_nospec. Returns the reply; *draft_fp folds what the drafter saw.
    std::vector<int64_t> generate(int max_new, bool spec, uint64_t* draft_fp) {
        std::vector<int64_t> out;
        int64_t tok = next_tok;
        out.push_back(tok);
        uint64_t fp = 0;
        while ((int)out.size() < max_new) {
            if (spec) {
                fp = mix2(fp, draft_view(df_ctx_len));
                scribble_above();
                const int n_acc = 1 + (int)(mix((uint64_t)tok) % 3);
                for (int j = 0; j < n_acc; ++j) {
                    forward(&tok, 1, cur_pos);   // the accepted row, as the verify pass left it
                    commit_ring(1, 0, cur_pos);  // commit_verify_state
                    cache.push_live(tok);
                    cur_pos += 1;
                    tok = next_tok;
                    if ((int)out.size() < max_new) out.push_back(tok);
                }
                df_ctx_len = cur_pos;
            } else {
                forward(&tok, 1, cur_pos);
                cache.push_live(tok);
                cur_pos += 1;
                tok = next_tok;
                out.push_back(tok);
            }
        }
        *draft_fp = fp;
        return out;
    }
};

// Everything below the committed position, and the recurrent state, must be what a cold read produced.
void compare_engines(const FakeEngine& a, const FakeEngine& cold, const std::string& where) {
    check(a.cur_pos == cold.cur_pos, where + ": position");
    check(a.df_ctx_len == cold.df_ctx_len, where + ": drafter context length");
    check(a.next_tok == cold.next_tok, where + ": next token");
    const size_t pos = (size_t)cold.cur_pos;
    const size_t groups = pos / IDX_GROUP_TOKENS;
    bool kv_ok = true;
    for (int q = 0; q < N_LAYERS; ++q) {
        kv_ok = kv_ok
            && std::memcmp(a.k[q].data(), cold.k[q].data(), pos * a.shape.kv_tok_bytes) == 0
            && std::memcmp(a.v[q].data(), cold.v[q].data(), pos * a.shape.kv_tok_bytes) == 0
            && std::memcmp(a.ks[q].data(), cold.ks[q].data(), pos * a.shape.scale_tok_bytes) == 0
            && std::memcmp(a.vs[q].data(), cold.vs[q].data(), pos * a.shape.scale_tok_bytes) == 0
            && std::memcmp(a.grp[q].data(), cold.grp[q].data(), groups * IDX_GRP_BYTES) == 0
            && std::memcmp(a.sc[q].data(), cold.sc[q].data(), groups * IDX_SC_BYTES) == 0;
    }
    check(kv_ok, where + ": KV rows, scales and index groups below the position");
    bool st_ok = (a.tail == cold.tail) && std::memcmp(a.prev_toks, cold.prev_toks, sizeof(a.prev_toks)) == 0;
    for (int i = 0; i < N_STATE_BUFS; ++i) st_ok = st_ok && (a.state[i] == cold.state[i]);
    check(st_ok, where + ": recurrent state and previous-token pair");
    check(a.draft_view(a.df_ctx_len) == cold.draft_view(cold.df_ctx_len), where + ": drafter ring window");
}

std::vector<int64_t> random_tokens(int n, uint64_t seed) {
    std::vector<int64_t> t((size_t)n);
    uint64_t s = seed;
    for (auto& x : t) { s = mix(s); x = TOKEN_BASE + (int64_t)(s % VOCAB); }
    return t;
}

enum Expect { MISS, HIT, HIT_RESTORED, ANY };

struct Scenario {
    KvShape shape;
    int chunk;
    int slots;
    size_t budget;
    bool spec;
    bool interleave_hits;   // the budget is large enough for both conversations
    bool check_expectations;
    const char* budget_name;
};

void run_scenario(const Scenario& sc) {
    const int failures_before = g_failures;
    FakeEngine eng(sc.shape, sc.chunk, sc.slots, sc.budget, /*salt=*/11);
    FakeEngine cold(sc.shape, sc.chunk, /*slots=*/0, /*budget=*/0, /*salt=*/22);
    std::string pattern;

    auto request = [&](const char* name, const std::vector<int64_t>& prompt, Expect expect) -> std::vector<int64_t> {
        const uint64_t h0 = eng.cache.hits, m0 = eng.cache.misses, r0 = eng.cache.restores;
        const std::string where = std::string(name);
        eng.prefill(prompt);
        cold.prefill(prompt);
        compare_engines(eng, cold, where + " after prefill");
        uint64_t fp_e = 0, fp_c = 0;
        const auto reply = eng.generate(REPLY_TOKENS, sc.spec, &fp_e);
        const auto reply_cold = cold.generate(REPLY_TOKENS, sc.spec, &fp_c);
        check(reply == reply_cold, where + ": reply tokens");
        check(fp_e == fp_c, where + ": what the drafter read while decoding");
        compare_engines(eng, cold, where + " after reply");
        check((int)eng.cache.live_tokens.size() == eng.cur_pos, where + ": live token list length equals the position");

        const bool hit = (eng.cache.hits == h0 + 1);
        const bool restored = (eng.cache.restores == r0 + 1);
        check(eng.cache.hits + eng.cache.misses == h0 + m0 + 1, where + ": counted as exactly one hit or miss");
        check(eng.cache.bytes_used <= sc.budget, where + ": KV copies within the budget");
        pattern += std::string(" ") + name + (hit ? (restored ? "=HIT+kv" : "=HIT") : "=MISS");
        if (sc.check_expectations && expect != ANY) {
            check(hit == (expect != MISS), where + (expect == MISS ? ": expected MISS" : ": expected HIT"));
            check(restored == (expect == HIT_RESTORED), where + ": KV copied back iff expected");
        }
        return reply;
    };
    auto next_turn = [](std::vector<int64_t> prompt, const std::vector<int64_t>& reply, uint64_t seed) {
        prompt.insert(prompt.end(), reply.begin(), reply.end());
        const auto q = random_tokens(LEN_QUESTION, seed);
        prompt.insert(prompt.end(), q.begin(), q.end());
        return prompt;
    };

    const Expect back = sc.interleave_hits ? HIT_RESTORED : MISS; // a conversation returning after another one ran

    const auto a1 = random_tokens(LEN_A, 1);
    const auto b1 = random_tokens(LEN_B, 2);
    const auto title = random_tokens(LEN_TITLE, 3);
    const auto c1 = random_tokens(LEN_C, 4);

    const auto ra1 = request("A1", a1, MISS);
    const auto rb1 = request("B1", b1, MISS);
    const auto a2 = next_turn(a1, ra1, 5);
    const auto ra2 = request("A2", a2, back);
    const auto b2 = next_turn(b1, rb1, 6);
    const auto rb2 = request("B2", b2, back);
    request("T", title, MISS);
    const auto a3 = next_turn(a2, ra2, 7);
    request("A3", a3, back);
    const auto b3 = next_turn(b2, rb2, 8);
    const auto rb3 = request("B3", b3, back);

    // The same conversation again, with nothing in between: a hit on the live KV, nothing to copy, at any budget.
    const auto b4 = next_turn(b3, rb3, 9);
    request("B4", b4, HIT);

    // A prompt SHORTER than the one that left the checkpoint, and longer than the drafter window: it resumes from
    // that checkpoint, and the drafter must see the ring rows a cold read of the short prompt writes. That holds only
    // because prefill fills the ring from one window below the checkpoint, whatever the prompt's length.
    request("C1", c1, MISS);
    const int c1_ckpt = eng.cache.checkpoint_target((int)c1.size());
    std::vector<int64_t> c_short(c1.begin(), c1.begin() + c1_ckpt + SHORT_PAST_CKPT);
    request("Cshort", c_short, HIT);
    // The full prompt again, from the same checkpoint.
    request("C1again", c1, HIT);

    if (sc.budget == 0) {
        check(eng.cache.spills == 0 && eng.cache.restores == 0 && eng.cache.bytes_used == 0,
              "budget 0: no KV was ever copied");
    } else if (!sc.interleave_hits) {
        check(eng.cache.spill_skips + eng.cache.kv_evictions > 0, "tight budget: the budget was actually binding");
    }
    std::printf("  %-4s chunk=%-3d %-6s budget=%-5s:%s\n", sc.shape.name, sc.chunk, sc.spec ? "spec" : "nospec",
                sc.budget_name, pattern.c_str());
    std::printf("       ");
    eng.cache.print_stats(stdout);
    if (g_failures != failures_before) std::printf("       ^^^ %d check(s) FAILED in this scenario\n", g_failures - failures_before);
}

} // namespace

int main() {
    const KvShape shapes[] = {
        {"INT8", KV_TOK_BYTES_INT8, SCALE_TOK_BYTES},
        {"BF16", KV_TOK_BYTES_BF16, 0},
        {"INT4", KV_TOK_BYTES_INT4, SCALE_TOK_BYTES},
    };
    const int chunks[] = {64, 128}; // the Metal engine's two prefill chunk sizes

    std::printf("prefix cache host test: A1 B1 A2 B2 T A3 B3, then B4 C1 Cshort C1again; every request against a cold read\n");
    for (const auto& shape : shapes) {
        for (int chunk : chunks) {
            for (bool spec : {true, false}) {
                run_scenario({shape, chunk, SLOTS_ONE_CONV, 0, spec, false, true, "0"});
                run_scenario({shape, chunk, SLOTS_WITH_BUDGET, BUDGET_LARGE, spec, true, true, "large"});
                // Room for about one copy of conversation B: evictions and skipped spills, replies still identical.
                FakeEngine probe(shape, chunk, 1, 0, 0);
                const size_t one_b = Cache::kv_layout(LEN_B, probe.view).total_bytes;
                run_scenario({shape, chunk, SLOTS_WITH_BUDGET, one_b, spec, false, false, "tight"});
            }
        }
    }
    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    std::printf(g_failures == 0 ? "PASS\n" : "FAIL\n");
    return g_failures == 0 ? 0 : 1;
}
