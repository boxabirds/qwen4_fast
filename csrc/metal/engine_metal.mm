// qwen4_fast_metal: Zero-Python, Single-Binary Objective-C++ / Metal 3.1 Inference Engine
// for Qwen4-35B-A3B (GSQ-RCO-IQ3_XXS) + DFlash2 on Apple Silicon (M1 / M2 / M3 / M4, 16 GB - 512 GB).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <sys/sysctl.h>
#include <mach/mach.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <array>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>

#include "../model_format_iq.hpp"
#include "nvme_store.hpp"
#include "sam_lookup.hpp"
#include "../prefix_cache_core.hpp"
#include "shaders_embedded.hpp"

using namespace q4iq;
using namespace q4metal;

static inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }

static inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

static inline const char* gtype_suffix(uint32_t gtype) {
    switch (gtype) {
        case GGML_TYPE_Q8_0:    return "q8_0";
        case GGML_TYPE_Q4_0:    return "q4_0";
        case GGML_TYPE_IQ4_NL:  return "iq4_nl";
        case GGML_TYPE_IQ4_XS:  return "iq4_xs";
        case GGML_TYPE_Q4_K:    return "q4_k";
        case GGML_TYPE_Q5_K:    return "q5_k";
        case GGML_TYPE_Q6_K:    return "q6_k";
        case GGML_TYPE_IQ3_S:   return "iq3_s";
        case GGML_TYPE_IQ3_XXS: return "iq3_xxs";
        case GGML_TYPE_IQ2_S:   return "iq2_s";
        case GGML_TYPE_IQ2_XS:  return "iq2_xs";
        case GGML_TYPE_IQ2_XXS: return "iq2_xxs";
        case GGML_TYPE_IQ1_M:   return "iq1_m";
        case GGML_TYPE_BF16:    return "bf16";
        case GGML_TYPE_F32:     return "f32";
        default:                return nullptr;
    }
}

// ============================================================================
// .q4iq Flat Binary Reader (mirrors csrc/engine_iq.cu)
// ============================================================================
struct Q4IQFile {
    std::string path;
    FILE* fp = nullptr;
    Q4IQHeader hdr{};
    std::unordered_map<std::string, Q4IQTensorEntry> map;

    void open(const std::string& p) {
        path = p;
        fp = std::fopen(p.c_str(), "rb");
        if (!fp) { std::fprintf(stderr, "Cannot open %s\n", p.c_str()); std::exit(1); }
        if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != Q4IQ_MAGIC) {
            std::fprintf(stderr, "Invalid .q4iq header in %s\n", p.c_str()); std::exit(1);
        }
        std::vector<Q4IQTensorEntry> ents(hdr.n_tensors);
        if (std::fread(ents.data(), sizeof(Q4IQTensorEntry), hdr.n_tensors, fp) != hdr.n_tensors) {
            std::fprintf(stderr, "Truncated .q4iq table in %s\n", p.c_str()); std::exit(1);
        }
        for (const auto& e : ents) map[std::string(e.name)] = e;
    }

    const Q4IQTensorEntry& entry(const std::string& name) const {
        auto it = map.find(name);
        if (it == map.end()) {
            std::fprintf(stderr, "Missing tensor '%s' in %s\n", name.c_str(), path.c_str());
            std::exit(1);
        }
        return it->second;
    }

    bool has(const std::string& name) const { return map.find(name) != map.end(); }

    void read_slice(uint64_t file_off, void* dst, size_t nbytes) {
        fseeko(fp, (off_t)file_off, SEEK_SET);
        size_t done = 0;
        uint8_t* p = reinterpret_cast<uint8_t*>(dst);
        while (done < nbytes) {
            size_t chunk = std::min<size_t>(nbytes - done, 64ULL << 20);
            size_t got = std::fread(p + done, 1, chunk, fp);
            if (got == 0) { std::fprintf(stderr, "Short read in %s\n", path.c_str()); std::exit(1); }
            done += got;
        }
    }

    void read_tensor_host(const std::string& name, void* dst) {
        const auto& e = entry(name);
        read_slice(e.offset, dst, e.nbytes);
    }

    void close() { if (fp) { std::fclose(fp); fp = nullptr; } }
};

// Metal buffer slice descriptor
struct MSlice {
    id<MTLBuffer> buf = nil;
    size_t offset     = 0;
    uint32_t gtype    = 0;
    int N             = 0;
    int K             = 0;
    size_t row_bytes  = 0;
    size_t nbytes     = 0;

    MSlice slice_rows(int row0, int new_N) const {
        MSlice m = *this;
        m.N = new_N;
        m.offset += (size_t)row0 * row_bytes;
        m.nbytes = (size_t)new_N * row_bytes;
        return m;
    }
};

struct LayerWeightsMetal {
    MSlice ahc_norm, mhc_norm;
    MSlice ahc_down_inj, ahc_up, mhc_down_inj, mhc_up;

    // GDN (l % 4 != 3)
    MSlice gdn_qkvz, gdn_ba, gdn_out;
    MSlice gdn_conv, gdn_neg_A, gdn_dt_bias, gdn_norm;

    // QSA (l % 4 == 3)
    MSlice attn_q, attn_k, attn_v, attn_o, attn_idx_qk;
    MSlice attn_q_norm, attn_k_norm, attn_idx_qn, attn_idx_kn;

    // MoE Router + Shared Expert
    MSlice moe_router, moe_sh_g, moe_sh_u, moe_sh_d, moe_sh_gate;

    // MoE Routed Experts
    uint32_t gu_type = 0, dn_type = 0;
    uint32_t gu_row_bytes = 0, dn_row_bytes = 0, up_off = 0, dn_off = 0, blob_bytes = 0;
    bool all_static = false;
    id<MTLBuffer> exp_locs = nil; // [256] ColdExpertCache::ExpLoc (shared!)
};

struct DFlashLayerMetal {
    MSlice in_norm, post_norm, q_norm, k_norm;
    MSlice aconv_base, aconv_proj, mconv_base, mconv_proj;
    MSlice qkv, o, gu, dn;
};

// Shader parameter structs matching kernels_iq.metal layout byte-for-byte
struct MmvParams       { int N; int K; uint32_t row_bytes; int B; };
struct HcCombineParams { int is_moe; int has_cvec; float cvec_scale; int has_next_norm; };
struct PleConvParams   { int B; int commit_n; int write_hyper; };
struct GdnConvParams   { int B; int commit_n; int save_preconv; };
struct GdnRecParams    { int B; int write_state; int write_out; };
struct QsaStoreParams  { int base_pos; int kv_mode; int save_idx_raw; };
struct IdxTailParams   { int raw_stride; int raw_off; int base_pos; int commit_n; };
struct IdxScoreParams  { int base_pos; int scores_stride; int n_groups; };
struct QsaAttnParams   { int base_pos; int n_splits; int use_sparse; int kv_mode; };
struct MoeParams       { uint32_t gu_row_bytes; uint32_t dn_row_bytes; uint32_t up_off; uint32_t dn_off; };
struct LmHeadParams    { uint32_t row_bytes; int active_B; int vocab_limit; int n_parts; };

static constexpr int LM_PARTS       = 512;
static constexpr int DF_TOPK_BLOCKS = 512;

// ============================================================================
// Main Qwen4 Metal 3.1 Engine
// ============================================================================
struct Qwen4MetalEngine {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLBinaryArchive> bin_archive = nil;
    std::string bin_archive_path;
    bool bin_archive_dirty = false;
    std::unordered_map<std::string, id<MTLComputePipelineState>> psos;

    uint64_t hw_mem_bytes = 0;
    uint64_t rec_ws_bytes = 0;
    uint64_t max_buf_bytes = 0;
    uint64_t total_wired_bytes = 0;

    int max_seq = 16384;
    int max_groups = 4096;
    int kv_mode = 1; // 0=BF16, 1=INT8, 2=INT4
    int pf_chunk = 64;
    int max_verify_T = 16;
    int df_vocab_limit = VOCAB_SIZE;
    int cold_lru_slots_opt = 0; // 0 = auto
    bool has_dflash = false;
    bool has_cvec = false;
    bool need_cold_stream = false;
    float cvec_scale_mult = 1.0f;

    // Weight slabs
    id<MTLBuffer> dense_slab = nil;
    id<MTLBuffer> df_slab = nil;
    id<MTLBuffer> exp_slabs[3] = {nil, nil, nil};
    id<MTLBuffer> exp_stage = nil; // dynamic LRU staging buffer for cold experts (16 GB tier)
    id<MTLBuffer> dummy_buf = nil; // 256-byte dummy buffer for unused bindings

    // NVMe Stores
    PleNvmeStore ple_store;
    EmbedNvmeStore embed_store;
    DFlashCodebookStore df_cb_store;
    ColdExpertCache cold_cache;

    // Global model slices
    MSlice w_lm_head, w_out_hc_down, w_out_hc_up, w_out_hc_norm;
    MSlice w_ple_key, w_ple_val, w_ple_nk, w_ple_nq, w_ple_nc, w_ple_conv;
    LayerWeightsMetal layers[NUM_LAYERS];

    // Control vector
    id<MTLBuffer> cvec_dirs = nil;
    float h_cvec_scales[NUM_LAYERS]{};

    // DFlash2 weights
    MSlice df_fc, df_hnorm, df_norm, df_sel_hproj;
    DFlashLayerMetal df_layers[DF_NUM_LAYERS];

    // RoPE precomputed FP64 tables
    id<MTLBuffer> rope_cos_qsa = nil;
    id<MTLBuffer> rope_sin_qsa = nil;
    id<MTLBuffer> rope_inv_df  = nil;

    // Persistent states
    id<MTLBuffer> b_ple_conv_state = nil;
    id<MTLBuffer> b_gdn_state[30]{};
    id<MTLBuffer> b_gdn_conv_state[30]{};
    id<MTLBuffer> b_gdn_preconv[30]{};
    id<MTLBuffer> b_gdn_ba_save[30]{};
    id<MTLBuffer> b_gdn_qkvz_save[30]{};

    id<MTLBuffer> b_k_cache[NUM_QSA_LAYERS]{};
    id<MTLBuffer> b_v_cache[NUM_QSA_LAYERS]{};
    id<MTLBuffer> b_k_scales[NUM_QSA_LAYERS]{};
    id<MTLBuffer> b_v_scales[NUM_QSA_LAYERS]{};
    id<MTLBuffer> b_idx_k_grp[NUM_QSA_LAYERS]{};
    id<MTLBuffer> b_idx_k_sc[NUM_QSA_LAYERS]{};
    id<MTLBuffer> b_idx_tail[NUM_QSA_LAYERS]{};
    id<MTLBuffer> b_idx_raw_save[NUM_QSA_LAYERS]{};

    id<MTLBuffer> b_df_k_cache[DF_NUM_LAYERS]{};
    id<MTLBuffer> b_df_v_cache[DF_NUM_LAYERS]{};

    // Scratch activations
    id<MTLBuffer> b_emb_in = nil, b_hyper = nil, b_normed = nil;
    id<MTLBuffer> b_hc_down_inj_f32 = nil, b_hc_down = nil, b_hc_up = nil, b_mixed = nil, b_inj_w = nil;
    id<MTLBuffer> b_ple_emb = nil, b_ple_k = nil, b_ple_kn = nil, b_ple_qn = nil;
    id<MTLBuffer> b_ple_v = nil, b_ple_gv = nil, b_ple_gvn = nil;
    id<MTLBuffer> b_gdn_qkvz = nil, b_gdn_ba_f32 = nil, b_gdn_core = nil, b_block_out = nil;

    id<MTLBuffer> b_q_raw = nil, b_k_raw = nil, b_v_raw = nil, b_idx_qk = nil;
    id<MTLBuffer> b_q_rot = nil, b_q_gate = nil, b_attn_out = nil;
    id<MTLBuffer> b_idx_q_s8 = nil, b_idx_q_sc = nil;
    id<MTLBuffer> b_qsa_scores = nil, b_qsa_topk = nil;
    id<MTLBuffer> b_part_O = nil, b_part_m = nil, b_part_l = nil;

    id<MTLBuffer> b_router_logits = nil, b_topk_ids = nil, b_topk_w = nil;
    id<MTLBuffer> b_exp_off = nil, b_act_exp = nil, b_n_act = nil;
    id<MTLBuffer> b_sorted_tok = nil, b_sorted_slot = nil;
    id<MTLBuffer> b_moe_inter = nil, b_moe_part8 = nil;
    id<MTLBuffer> b_sh_g = nil, b_sh_u = nil, b_sh_act = nil, b_sh_out = nil, b_sh_gate_f32 = nil;

    id<MTLBuffer> b_lm_part_v = nil, b_lm_part_i = nil, b_out_ids = nil;
    id<MTLBuffer> b_exp_hist = nil;

    // DFlash2 scratch
    id<MTLBuffer> b_df_taps = nil, b_df_ctx_h = nil, b_df_ctx_kv = nil;
    id<MTLBuffer> b_df_x = nil, b_df_xn = nil, b_df_c1 = nil, b_df_coeffs = nil;
    id<MTLBuffer> b_df_qkv = nil, b_df_attn = nil, b_df_o = nil, b_df_gu = nil, b_df_act = nil, b_df_dn = nil;
    id<MTLBuffer> b_df_hproj = nil;
    id<MTLBuffer> b_df_part_v = nil, b_df_part_i = nil, b_df_top16_v = nil, b_df_top16_i = nil;

    int cur_pos = 0;
    int df_ctx_len = 0;

    // ---- Prefix cache (csrc/prefix_cache_core.hpp) ----
    // KV cache row geometry, per token per QSA layer (see allocate_states_and_scratch and k_qsa_qkv_rope_store_kv).
    static constexpr size_t BF16_BYTES         = sizeof(uint16_t);
    static constexpr size_t FP16_BYTES         = sizeof(uint16_t);
    static constexpr size_t KV_INT4_PACK       = 2;  // INT4 packs two values per byte
    static constexpr size_t KV_SCALE_BLOCK     = 32; // INT8 / INT4 keep one FP16 scale per 32 values
    static constexpr size_t KV_TOK_BYTES_BF16  = (size_t)ATTN_KV_HEADS * ATTN_HEAD_DIM * BF16_BYTES;
    static constexpr size_t KV_TOK_BYTES_INT8  = (size_t)ATTN_KV_HEADS * ATTN_HEAD_DIM * sizeof(int8_t);
    static constexpr size_t KV_TOK_BYTES_INT4  = (size_t)ATTN_KV_HEADS * ATTN_HEAD_DIM / KV_INT4_PACK;
    static constexpr size_t KV_SCALE_TOK_BYTES = (size_t)ATTN_KV_HEADS * (ATTN_HEAD_DIM / KV_SCALE_BLOCK) * FP16_BYTES;
    static constexpr int    IDX_GROUP_TOKENS   = 4;                                // QSA compress_ratio
    static constexpr size_t IDX_GRP_BYTES      = (size_t)IDX_HEAD_DIM * sizeof(int8_t); // pooled index key per group
    static constexpr size_t IDX_GRP_SC_BYTES   = sizeof(float);                    // its scale
    static constexpr int    PREFIX_CACHE_DEFAULT_SLOTS     = 4; // one conversation: its last few checkpoints
    static constexpr int    PREFIX_CACHE_SLOTS_WITH_BUDGET = 8; // about two slots per conversation
    // Unified memory: the KV copies come out of the same RAM the engine wires for Metal. The budget is capped at this
    // share of what the engine leaves unwired, after the slots' own state blobs.
    static constexpr uint64_t PREFIX_CACHE_UNWIRED_SHARE_DIV = 2;
    static constexpr double   BYTES_PER_MIB = 1024.0 * 1024.0;
    static constexpr double   BYTES_PER_GIB = 1024.0 * 1024.0 * 1024.0;

    int    prefix_cache_slots = PREFIX_CACHE_DEFAULT_SLOTS;
    size_t prefix_cache_kv_budget_bytes = 0; // 0 = slots never hold KV: the cache serves one conversation
    bool   log_prefix_cache = false;         // QWEN4_LOG_CACHE: one HIT / MISS line per request on stderr
    q4pc::PrefixCacheCore<q4pc::SharedMemory> prefix_cache;
    // `contents` of the KV buffers, in the shape q4pc::KvView wants. Filled once by init_prefix_cache().
    void* pc_k[NUM_QSA_LAYERS]{};
    void* pc_v[NUM_QSA_LAYERS]{};
    void* pc_k_scales[NUM_QSA_LAYERS]{};
    void* pc_v_scales[NUM_QSA_LAYERS]{};
    void* pc_idx_k_grp[NUM_QSA_LAYERS]{};
    void* pc_idx_k_sc[NUM_QSA_LAYERS]{};
    q4pc::KvView pc_kv_view;

    int static_experts = 0;
    int total_experts = NUM_LAYERS * NUM_EXPERTS;
    double accum_gpu_sec = 0.0;
    uint64_t accum_gpu_cbs = 0;

    id<MTLBuffer> alloc_shared(size_t bytes) {
        size_t sz = std::max<size_t>(bytes, 256ULL);
        id<MTLBuffer> b = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (!b) {
            std::fprintf(stderr, "[Metal] Failed to allocate %.2f MiB shared buffer!\n", sz / 1048576.0);
            std::exit(1);
        }
        total_wired_bytes += sz;
        return b;
    }

    id<MTLComputePipelineState> pso(const std::string& name) {
        auto it = psos.find(name);
        if (it != psos.end()) return it->second;
        NSString* ns = [NSString stringWithUTF8String:name.c_str()];
        id<MTLFunction> fn = [library newFunctionWithName:ns];
        if (!fn) {
            std::fprintf(stderr, "[Metal] Missing shader function '%s'\n", name.c_str());
            std::exit(1);
        }
        NSError* err = nil;
        MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = fn;
        id<MTLComputePipelineState> st = nil;
        if (bin_archive) {
            desc.binaryArchives = @[bin_archive];
            // Fast path: load directly from pre-compiled binary archive without recompiling!
            NSError* miss_err = nil;
            st = [device newComputePipelineStateWithDescriptor:desc
                                                       options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                    reflection:nil
                                                         error:&miss_err];
        }
        if (!st) {
            st = [device newComputePipelineStateWithDescriptor:desc
                                                       options:MTLPipelineOptionNone
                                                    reflection:nil
                                                         error:&err];
            if (!st) {
                std::fprintf(stderr, "[Metal] PSO error for '%s': %s\n", name.c_str(), err.localizedDescription.UTF8String);
                std::exit(1);
            }
            if (bin_archive) {
                NSError* aerr = nil;
                if ([bin_archive addComputePipelineFunctionsWithDescriptor:desc error:&aerr]) {
                    bin_archive_dirty = true;
                }
            }
        }
        psos[name] = st;
        return st;
    }

    void flush_binary_archive() {
        if (bin_archive && bin_archive_dirty && !bin_archive_path.empty()) {
            NSError* err = nil;
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:bin_archive_path.c_str()]];
            [bin_archive serializeToURL:url error:&err];
            bin_archive_dirty = false;
        }
    }

    void commit_and_wait(id<MTLCommandBuffer> cb) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            std::fprintf(stderr, "[Metal] CommandBuffer error: %s\n",
                         cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
            std::exit(1);
        }
        double dt = cb.GPUEndTime - cb.GPUStartTime;
        if (dt > 0.0 && dt < 60.0) accum_gpu_sec += dt;
        accum_gpu_cbs++;
    }

    // Universal Matrix Multiply Dispatcher (Wave 8: Wave 6 sgMMA + low-tgMem splitk for Dense/DFlash2!)
    // Guarantees 100% bit-exact 0-DIFF across B=1, B=8, B=16, B=32, B=64!
    void encode_matmul(
        id<MTLComputeCommandEncoder> enc,
        const MSlice& W,
        id<MTLBuffer> X_buf, size_t X_off,
        id<MTLBuffer> Y_buf, size_t Y_off,
        int B, bool out_f32
    ) {
        const char* suf = gtype_suffix(W.gtype);
        if (!suf) { std::fprintf(stderr, "Unsupported gtype %u\n", W.gtype); std::exit(1); }
        MmvParams p{W.N, W.K, (uint32_t)W.row_bytes, B};
        if (W.N <= 2048 && W.K >= 1024) {
            if (B > 8) {
                std::string kname = std::string("sgmma_sk_pf32_") + suf + (out_f32 ? "_f32" : "_bf16");
                [enc setComputePipelineState:pso(kname)];
                [enc setBuffer:W.buf offset:W.offset atIndex:0];
                [enc setBuffer:X_buf offset:X_off atIndex:1];
                [enc setBuffer:Y_buf offset:Y_off atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                NSUInteger gx = (NSUInteger)((W.N + 7) / 8);
                NSUInteger gy = (NSUInteger)((B + 15) / 16);
                [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                std::string kname = std::string("sgmma_sk_") + suf + (out_f32 ? "_f32" : "_bf16");
                [enc setComputePipelineState:pso(kname)];
                [enc setBuffer:W.buf offset:W.offset atIndex:0];
                [enc setBuffer:X_buf offset:X_off atIndex:1];
                [enc setBuffer:Y_buf offset:Y_off atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                NSUInteger gx = (NSUInteger)((W.N + 7) / 8);
                NSUInteger gy = (NSUInteger)((B + 7) / 8);
                [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else if (B > 8) {
            std::string kname = std::string("sgmma_pf32_") + suf + (out_f32 ? "_f32" : "_bf16");
            [enc setComputePipelineState:pso(kname)];
            [enc setBuffer:W.buf offset:W.offset atIndex:0];
            [enc setBuffer:X_buf offset:X_off atIndex:1];
            [enc setBuffer:Y_buf offset:Y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            NSUInteger gx = (NSUInteger)((W.N + 63) / 64);
            NSUInteger gy = (NSUInteger)((B + 15) / 16);
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            std::string kname = std::string("sgmma_") + suf + "_b8_" + (out_f32 ? "f32" : "bf16");
            [enc setComputePipelineState:pso(kname)];
            [enc setBuffer:W.buf offset:W.offset atIndex:0];
            [enc setBuffer:X_buf offset:X_off atIndex:1];
            [enc setBuffer:Y_buf offset:Y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            NSUInteger gx = (NSUInteger)((W.N + 63) / 64);
            NSUInteger gy = (NSUInteger)((B + 7) / 8);
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_copy_u32(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> src, size_t src_off,
        id<MTLBuffer> dst, size_t dst_off,
        size_t nbytes
    ) {
        uint32_t cnt = (uint32_t)(nbytes / 4);
        [enc setComputePipelineState:pso("k_copy_u32")];
        [enc setBuffer:src offset:src_off atIndex:0];
        [enc setBuffer:dst offset:dst_off atIndex:1];
        [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((cnt + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // ========================================================================
    // Init: Detect Apple Silicon RAM Tier, Compile Metal 3.1 Shaders, Load Weights
    // ========================================================================
    void init(
        const std::string& model_path,
        const std::string& ple_gguf_path,
        const std::string& dflash_path,
        const std::string& cvec_path,
        const std::string& exp_prof_path,
        int req_max_seq,
        int req_kv_mode,
        int reserve_mb,
        int force_budget_mb,
        float cvec_scale
    ) {
        @autoreleasepool {
            cvec_scale_mult = cvec_scale;

            size_t len = sizeof(hw_mem_bytes);
            sysctlbyname("hw.memsize", &hw_mem_bytes, &len, nullptr, 0);
            device = MTLCreateSystemDefaultDevice();
            if (!device) { std::fprintf(stderr, "No Metal GPU device found!\n"); std::exit(1); }
            queue = [device newCommandQueue];
            rec_ws_bytes  = (uint64_t)device.recommendedMaxWorkingSetSize;
            max_buf_bytes = (uint64_t)device.maxBufferLength;

            std::printf("[Metal] Device: %s | hw.memsize=%.2f GiB | recommendedMaxWorkingSetSize=%.2f GiB | maxBufferLength=%.2f GiB\n",
                        device.name.UTF8String,
                        hw_mem_bytes / 1073741824.0,
                        rec_ws_bytes / 1073741824.0,
                        max_buf_bytes / 1073741824.0);

            // Compile embedded Metal 3.1 shader library
            double ts0 = now_sec();
            NSError* err = nil;
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = MTLLanguageVersion3_1;
            NSString* src = [NSString stringWithUTF8String:QWEN4_METAL_SHADER_SRC];
            library = [device newLibraryWithSource:src options:opts error:&err];
            if (!library) {
                std::fprintf(stderr, "[Metal] Shader compile error:\n%s\n",
                             err ? err.localizedDescription.UTF8String : "unknown");
                std::exit(1);
            }
            // Load/create disk-cached MTLBinaryArchive keyed by shader hash for instant cold start!
            {
                uint64_t h = 14695981039346656037ULL;
                for (const char* p = QWEN4_METAL_SHADER_SRC; *p; ++p) {
                    h ^= (uint8_t)(*p);
                    h *= 1099511628211ULL;
                }
                const char* home = std::getenv("HOME");
                std::string cache_dir = std::string(home ? home : "/tmp") + "/.cache/qwen4_fast_metal";
                ::mkdir((std::string(home ? home : "/tmp") + "/.cache").c_str(), 0755);
                ::mkdir(cache_dir.c_str(), 0755);
                char fname[64];
                std::snprintf(fname, sizeof(fname), "/pso_%016llx.metallib_bin", (unsigned long long)h);
                bin_archive_path = cache_dir + fname;
                MTLBinaryArchiveDescriptor* adesc = [[MTLBinaryArchiveDescriptor alloc] init];
                struct stat st{};
                if (::stat(bin_archive_path.c_str(), &st) == 0 && st.st_size > 0) {
                    adesc.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:bin_archive_path.c_str()]];
                }
                NSError* aerr = nil;
                bin_archive = [device newBinaryArchiveWithDescriptor:adesc error:&aerr];
                if (!bin_archive) {
                    adesc.url = nil;
                    bin_archive = [device newBinaryArchiveWithDescriptor:adesc error:&aerr];
                }
            }
            std::printf("[Metal] Compiled Metal 3.1 shader library in %.2fs\n", now_sec() - ts0);

            dummy_buf = alloc_shared(256);
            std::memset(dummy_buf.contents, 0, 256);

            // Auto-configure RAM tier
            uint64_t eff_mem = (force_budget_mb > 0) ? ((uint64_t)force_budget_mb << 20) : hw_mem_bytes;
            bool ple_resident   = (eff_mem >= (48ULL << 30));
            bool embed_resident = (eff_mem >= (24ULL << 30));
            bool df_cb_resident = (eff_mem >= (24ULL << 30));
            size_t ple_cache_mb = (eff_mem < (20ULL << 30)) ? 48 : ((eff_mem < (30ULL << 30)) ? 256 : 1024);

            max_seq = req_max_seq;
            max_groups = (max_seq + 3) / 4;
            if (req_kv_mode >= 0) {
                kv_mode = req_kv_mode;
            } else {
                kv_mode = (eff_mem >= (30ULL << 30) && max_seq <= 65536) ? 0 : 1;
            }
            if (eff_mem >= (30ULL << 30))      { max_verify_T = 64; pf_chunk = 128; }
            else if (eff_mem >= (20ULL << 30)) { max_verify_T = 64; pf_chunk = 128; }
            else                               { max_verify_T = 64; pf_chunk = 64;  }

            // 1. Open main .q4iq file & load dense weights into single shared MTLBuffer
            Q4IQFile mf;
            mf.open(model_path);

            double t0 = now_sec();
            size_t dense_bytes = 0;
            std::vector<std::string> dense_names;
            for (const auto& kv : mf.map) {
                const std::string& name = kv.first;
                if (name.find(".moe.blobs") != std::string::npos) continue;
                if (name.find(".moe.meta")  != std::string::npos) continue;
                if (name == "embed_tokens") continue; // handled by EmbedNvmeStore
                dense_names.push_back(name);
                dense_bytes += align256(kv.second.nbytes);
            }
            std::sort(dense_names.begin(), dense_names.end());

            dense_slab = alloc_shared(dense_bytes);
            uint8_t* dense_ptr = reinterpret_cast<uint8_t*>(dense_slab.contents);
            std::unordered_map<std::string, size_t> dense_offs;
            {
                size_t cur = 0;
                for (const auto& name : dense_names) {
                    const auto& e = mf.entry(name);
                    mf.read_tensor_host(name, dense_ptr + cur);
                    dense_offs[name] = cur;
                    cur += align256(e.nbytes);
                }
            }
            // Init embed_tokens store (NVMe + 16 MiB cache on 16 GB, RAM-resident on >=24 GB)
            {
                const auto& ee = mf.entry("embed_tokens");
                embed_store.init(model_path, ee.offset, ee.nbytes, embed_resident, 4096);
            }

            auto get_mslice = [&](const std::string& name) -> MSlice {
                const auto& e = mf.entry(name);
                MSlice m;
                m.buf = dense_slab;
                m.offset = dense_offs.at(name);
                m.gtype = e.ggml_type;
                m.N = (int)e.shape[0];
                m.K = (e.ndim >= 2) ? (int)e.shape[1] : 1;
                m.nbytes = e.nbytes;
                m.row_bytes = (m.N > 0) ? (e.nbytes / (size_t)m.N) : 0;
                return m;
            };

            w_lm_head     = get_mslice("lm_head");
            w_out_hc_norm = get_mslice("output_hc.norm");
            w_out_hc_down = get_mslice("output_hc.down");
            w_out_hc_up   = get_mslice("output_hc.up");
            w_ple_key     = get_mslice("ple.key_proj");
            w_ple_val     = get_mslice("ple.value_proj");
            w_ple_nk      = get_mslice("ple.norm_key");
            w_ple_nq      = get_mslice("ple.norm_query");
            w_ple_nc      = get_mslice("ple.norm_conv");
            w_ple_conv    = get_mslice("ple.conv1d");

            const int64_t* ple_mult_h = reinterpret_cast<const int64_t*>(dense_ptr + dense_offs.at("ple.multipliers"));
            const int64_t* ple_offs_h = reinterpret_cast<const int64_t*>(dense_ptr + dense_offs.at("ple.offsets"));
            const int64_t* ple_vsz_h  = reinterpret_cast<const int64_t*>(dense_ptr + dense_offs.at("ple.vocab_sizes"));
            ple_store.init(ple_gguf_path, ple_mult_h, ple_offs_h, ple_vsz_h, ple_resident, ple_cache_mb);

            size_t total_exp_bytes = 0, max_blob_bytes = 0;
            for (int l = 0; l < NUM_LAYERS; ++l) {
                auto& lw = layers[l];
                std::string lp = "L" + std::to_string(l) + ".";
                lw.ahc_norm     = get_mslice(lp + "ahc.norm");
                lw.ahc_down_inj = get_mslice(lp + "ahc.down_inj");
                lw.ahc_up       = get_mslice(lp + "ahc.up");
                lw.mhc_norm     = get_mslice(lp + "mhc.norm");
                lw.mhc_down_inj = get_mslice(lp + "mhc.down_inj");
                lw.mhc_up       = get_mslice(lp + "mhc.up");
                if (l % 4 != 3) {
                    lw.gdn_qkvz    = get_mslice(lp + "gdn.qkvz");
                    lw.gdn_ba      = get_mslice(lp + "gdn.ba");
                    lw.gdn_conv    = get_mslice(lp + "gdn.conv");
                    lw.gdn_neg_A   = get_mslice(lp + "gdn.neg_A");
                    lw.gdn_dt_bias = get_mslice(lp + "gdn.dt_bias");
                    lw.gdn_norm    = get_mslice(lp + "gdn.norm");
                    lw.gdn_out     = get_mslice(lp + "gdn.out");
                } else {
                    lw.attn_q      = get_mslice(lp + "attn.q");
                    lw.attn_k      = get_mslice(lp + "attn.k");
                    lw.attn_v      = get_mslice(lp + "attn.v");
                    lw.attn_q_norm = get_mslice(lp + "attn.q_norm");
                    lw.attn_k_norm = get_mslice(lp + "attn.k_norm");
                    lw.attn_o      = get_mslice(lp + "attn.o");
                    lw.attn_idx_qk = get_mslice(lp + "attn.idx_qk");
                    lw.attn_idx_qn = get_mslice(lp + "attn.idx_qn");
                    lw.attn_idx_kn = get_mslice(lp + "attn.idx_kn");
                }
                lw.moe_router  = get_mslice(lp + "moe.router");
                lw.moe_sh_gate = get_mslice(lp + "moe.sh_gate");
                lw.moe_sh_g    = get_mslice(lp + "moe.sh_g");
                lw.moe_sh_u    = get_mslice(lp + "moe.sh_u");
                lw.moe_sh_d    = get_mslice(lp + "moe.sh_d");

                int64_t meta[7];
                mf.read_tensor_host(lp + "moe.meta", meta);
                lw.gu_type      = (uint32_t)meta[0];
                lw.dn_type      = (uint32_t)meta[1];
                lw.gu_row_bytes = (uint32_t)meta[2];
                lw.dn_row_bytes = (uint32_t)meta[3];
                lw.up_off       = (uint32_t)meta[4];
                lw.dn_off       = (uint32_t)meta[5];
                lw.blob_bytes   = (uint32_t)meta[6];
                total_exp_bytes += align256(lw.blob_bytes) * NUM_EXPERTS;
                if (lw.blob_bytes > max_blob_bytes) max_blob_bytes = lw.blob_bytes;

                const auto& be = mf.entry(lp + "moe.blobs");
                cold_cache.blob_bytes[l] = lw.blob_bytes;
                for (int e = 0; e < NUM_EXPERTS; ++e) {
                    cold_cache.file_off[l][e] = be.offset + (uint64_t)e * lw.blob_bytes;
                }
            }
            std::printf("[Metal] Loaded dense weights (%.2f GiB) in %.2fs | PLE=%s | embed=%s\n",
                        dense_bytes / 1073741824.0, now_sec() - t0,
                        ple_resident ? "RAM mmap" : "NVMe pread+LRU",
                        embed_resident ? "RAM" : "NVMe pread+16MiB cache");

            // 2. Load DFlash2 drafter
            size_t df_bytes = 0;
            if (!dflash_path.empty()) {
                Q4IQFile df;
                df.open(dflash_path);
                std::vector<std::string> df_names;
                for (const auto& kv : df.map) {
                    if (kv.first == "sel.pred_cb" || kv.first == "sel.succ_cb") continue;
                    df_names.push_back(kv.first);
                    df_bytes += align256(kv.second.nbytes);
                }
                std::sort(df_names.begin(), df_names.end());
                df_slab = alloc_shared(df_bytes);
                uint8_t* df_ptr = reinterpret_cast<uint8_t*>(df_slab.contents);
                std::unordered_map<std::string, size_t> df_offs;
                size_t cur = 0;
                for (const auto& name : df_names) {
                    const auto& e = df.entry(name);
                    df.read_tensor_host(name, df_ptr + cur);
                    df_offs[name] = cur;
                    cur += align256(e.nbytes);
                }
                const auto& ep = df.entry("sel.pred_cb");
                const auto& es = df.entry("sel.succ_cb");
                df_cb_store.init(dflash_path, ep.offset, es.offset, ep.nbytes, df_cb_resident);

                auto get_df = [&](const std::string& name) -> MSlice {
                    const auto& e = df.entry(name);
                    MSlice m;
                    m.buf = df_slab; m.offset = df_offs.at(name);
                    m.gtype = e.ggml_type; m.N = (int)e.shape[0];
                    m.K = (e.ndim >= 2) ? (int)e.shape[1] : 1;
                    m.nbytes = e.nbytes; m.row_bytes = (m.N > 0) ? (e.nbytes / (size_t)m.N) : 0;
                    return m;
                };
                df_fc        = get_df("fc");
                df_hnorm     = get_df("hidden_norm");
                df_norm      = get_df("norm");
                df_sel_hproj = get_df("sel.hproj");
                for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                    std::string dp = "D" + std::to_string(l) + ".";
                    auto& dl = df_layers[l];
                    dl.in_norm    = get_df(dp + "in_norm");
                    dl.post_norm  = get_df(dp + "post_norm");
                    dl.q_norm     = get_df(dp + "q_norm");
                    dl.k_norm     = get_df(dp + "k_norm");
                    dl.qkv        = get_df(dp + "qkv");
                    dl.o          = get_df(dp + "o");
                    dl.gu         = get_df(dp + "gu");
                    dl.dn         = get_df(dp + "dn");
                    dl.aconv_base = get_df(dp + "aconv.base");
                    dl.aconv_proj = get_df(dp + "aconv.proj");
                    dl.mconv_base = get_df(dp + "mconv.base");
                    dl.mconv_proj = get_df(dp + "mconv.proj");
                }
                df.close();
                has_dflash = true;
                std::printf("[Metal] Loaded DFlash2 drafter (%.1f MiB wired + %s codebooks)\n",
                            df_bytes / 1048576.0, df_cb_resident ? "RAM" : "NVMe+8MiB cache");
            }

            // 3. Optional Control Vector
            if (!cvec_path.empty()) {
                Q4IQFile cf;
                cf.open(cvec_path);
                cvec_dirs = alloc_shared(NUM_LAYERS * HIDDEN_SIZE * sizeof(float));
                cf.read_tensor_host("cvec.dirs", cvec_dirs.contents);
                cf.read_tensor_host("cvec.scales", h_cvec_scales);
                cf.close();
                has_cvec = true;
            }

            // 4. Allocate states, KV cache, RoPE tables, and scratch buffers
            allocate_states_and_scratch();

            // 5. Auto-Budget MoE Expert Placement (Profile-Guided Hot Wired + Dynamic LRU Stage on 16 GB!)
            // Query live macOS VM stats so we NEVER push our Metal slabs into swap when other apps hold RAM!
            uint64_t sys_wired = 0, sys_comp = 0, sys_active = 0, sys_free_inact = 0;
            {
                vm_size_t psz = 16384;
                host_page_size(mach_host_self(), &psz);
                vm_statistics64_data_t vms{};
                mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
                if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vms, &cnt) == KERN_SUCCESS) {
                    sys_wired      = (uint64_t)vms.wire_count * psz;
                    sys_comp       = (uint64_t)vms.compressor_page_count * psz;
                    sys_active     = (uint64_t)vms.active_count * psz;
                    sys_free_inact = (uint64_t)(vms.free_count + vms.inactive_count + vms.speculative_count + vms.purgeable_count) * psz;
                }
            }
            uint64_t target_budget = 0;
            if (force_budget_mb > 0) {
                target_budget = (uint64_t)force_budget_mb << 20;
            } else {
                uint64_t res_b = (uint64_t)std::max(reserve_mb, 768) << 20;
                uint64_t ws_cap = (rec_ws_bytes > res_b) ? (rec_ws_bytes - res_b) : (rec_ws_bytes * 8 / 10);
                uint64_t ram_cap = (hw_mem_bytes <= (18ULL << 30))
                                 ? (uint64_t)(hw_mem_bytes * 0.61) // ~9.76 GiB safe ceiling on 16 GB Mac
                                 : (uint64_t)(hw_mem_bytes * 0.78);
                // Live headroom: physical RAM minus already-wired and active non-reclaimable compressed pages
                uint64_t comp_eff = std::min<uint64_t>(sys_comp / 2, 1536ULL << 20);
                uint64_t busy_b = sys_wired + comp_eff + (2048ULL << 20);
                uint64_t live_cap = (hw_mem_bytes > busy_b) ? (hw_mem_bytes - busy_b) : (4608ULL << 20);
                live_cap = std::max<uint64_t>(live_cap, 4608ULL << 20);
                target_budget = std::min({ws_cap, ram_cap, live_cap});
            }
            std::printf("[Metal] SysVM: wired=%.2f GiB | comp=%.2f GiB | active=%.2f GiB | avail=%.2f GiB -> target_budget=%.2f GiB\n",
                        sys_wired / 1073741824.0, sys_comp / 1073741824.0,
                        sys_active / 1073741824.0, sys_free_inact / 1073741824.0,
                        target_budget / 1073741824.0);
            size_t avail_for_exp = (target_budget > total_wired_bytes) ? (size_t)(target_budget - total_wired_bytes) : 0;

            // Load hot-expert profile order
            std::vector<std::pair<int, int>> order;
            order.reserve(NUM_LAYERS * NUM_EXPERTS);
            bool loaded_prof = false;
            if (!exp_prof_path.empty()) {
                FILE* ef = std::fopen(exp_prof_path.c_str(), "rb");
                if (ef) {
                    uint32_t magic = 0;
                    if (std::fread(&magic, 4, 1, ef) == 1 && magic == 0x50453451u) {
                        std::vector<uint32_t> cnts(NUM_LAYERS * NUM_EXPERTS);
                        if (std::fread(cnts.data(), 4, cnts.size(), ef) == cnts.size()) {
                            std::vector<std::pair<uint32_t, int>> ranked;
                            ranked.reserve(cnts.size());
                            for (int idx = 0; idx < NUM_LAYERS * NUM_EXPERTS; ++idx) ranked.push_back({cnts[idx], idx});
                            std::stable_sort(ranked.begin(), ranked.end(),
                                             [](const auto& a, const auto& b) { return a.first > b.first; });
                            for (const auto& r : ranked) order.push_back({r.second / NUM_EXPERTS, r.second % NUM_EXPERTS});
                            loaded_prof = true;
                        }
                    }
                    std::fclose(ef);
                }
            }
            if (!loaded_prof) {
                for (int e = 0; e < NUM_EXPERTS; ++e)
                    for (int l = 0; l < NUM_LAYERS; ++l)
                        order.push_back({l, e});
            }

            // Allow up to 16 GiB per static slab (3 slabs = 48 GiB max -> fits IQ4_XS/Q4_K_M/Q6_K/Q8_0 on 32-512 GB Macs!)
            size_t max_slab_bytes = std::min<size_t>((size_t)(max_buf_bytes * 7 / 8), 16ULL << 30);
            size_t max_static_cap = 3ULL * max_slab_bytes;

            size_t stage_stride = align256(max_blob_bytes);
            int stage_slots = 0;
            size_t stage_bytes = 0;
            if (avail_for_exp >= total_exp_bytes && total_exp_bytes <= max_static_cap) {
                need_cold_stream = false;
                exp_stage = dummy_buf;
            } else {
                need_cold_stream = true;
                // Dynamic cold-expert LRU cache (pre-warmed with Q4EP hot ranks so it adapts to active prompt domain!)
                int max_safe_slots = (int)std::min<size_t>(
                    (avail_for_exp * 8 / 10) / stage_stride,
                    ((size_t)(max_buf_bytes * 7 / 8)) / stage_stride
                );
                int req_slots = (cold_lru_slots_opt > 0) ? cold_lru_slots_opt : 1536;
                stage_slots = std::max(256, std::min(req_slots, max_safe_slots));
                stage_bytes = (size_t)stage_slots * stage_stride;
                exp_stage = alloc_shared(stage_bytes);
                cold_cache.init(model_path, reinterpret_cast<uint8_t*>(exp_stage.contents), stage_stride, stage_slots);
                avail_for_exp = (avail_for_exp > stage_bytes) ? (avail_for_exp - stage_bytes) : 0;
            }

            // Assign static hot experts across <= 3 slabs (respecting maxBufferLength!)
            size_t slab_sizes[3] = {0, 0, 0};
            std::vector<int> exp_slab_id(NUM_LAYERS * NUM_EXPERTS, -1);
            std::vector<uint64_t> exp_slab_off(NUM_LAYERS * NUM_EXPERTS, 0);
            std::vector<int> exp_lru_slot(NUM_LAYERS * NUM_EXPERTS, -1);

            int cur_slab = 0;
            size_t static_exp_bytes = 0;
            static_experts = 0;
            int prewarm_lru = 0;
            for (const auto& le : order) {
                int key = le.first * NUM_EXPERTS + le.second;
                size_t bsz = align256(layers[le.first].blob_bytes);
                if (static_exp_bytes + bsz <= avail_for_exp) {
                    if (slab_sizes[cur_slab] + bsz > max_slab_bytes) {
                        if (cur_slab + 1 < 3) cur_slab++;
                        else goto try_prewarm;
                    }
                    exp_slab_id[key] = cur_slab;
                    exp_slab_off[key] = slab_sizes[cur_slab];
                    slab_sizes[cur_slab] += bsz;
                    static_exp_bytes += bsz;
                    cold_cache.is_static[le.first][le.second] = true;
                    static_experts++;
                    continue;
                }
                try_prewarm:
                if (need_cold_stream && prewarm_lru < stage_slots) {
                    exp_lru_slot[key] = prewarm_lru;
                    cold_cache.slot_key[prewarm_lru] = key;
                    cold_cache.slot_lru[prewarm_lru] = 1;
                    cold_cache.slot_of[key] = prewarm_lru;
                    prewarm_lru++;
                }
            }
            if (!need_cold_stream && static_experts != total_experts) {
                std::fprintf(stderr,
                    "[Metal] FATAL: static expert slab overflow (%d/%d placed, max_slab=%.2f GiB). Enable cold stream or lower quant.\n",
                    static_experts, total_experts, max_slab_bytes / 1073741824.0);
                std::exit(1);
            }
            if (prewarm_lru > 0) cold_cache.tick = 2;

            double te = now_sec();
            for (int s = 0; s < 3; ++s) {
                exp_slabs[s] = (slab_sizes[s] > 0) ? alloc_shared(slab_sizes[s]) : dummy_buf;
            }

            // Stream static hot experts + pre-warmed LRU experts from disk into wired Metal slabs layer by layer!
            std::vector<uint8_t> layer_buf;
            for (int l = 0; l < NUM_LAYERS; ++l) {
                layers[l].exp_locs = alloc_shared(NUM_EXPERTS * sizeof(ColdExpertCache::ExpLoc));
                auto* locs = reinterpret_cast<ColdExpertCache::ExpLoc*>(layers[l].exp_locs.contents);
                std::memset(locs, 0, NUM_EXPERTS * sizeof(ColdExpertCache::ExpLoc));

                // Check if any / all experts in layer l are static (or pre-warmed in LRU)
                bool any_load = false, all_st = true;
                for (int e = 0; e < NUM_EXPERTS; ++e) {
                    int key = l * NUM_EXPERTS + e;
                    if (exp_slab_id[key] >= 0) any_load = true;
                    else {
                        all_st = false;
                        if (exp_lru_slot[key] >= 0) any_load = true;
                    }
                }
                layers[l].all_static = all_st;
                if (any_load) {
                    std::string bname = "L" + std::to_string(l) + ".moe.blobs";
                    const auto& e_ent = mf.entry(bname);
                    if (layer_buf.size() < e_ent.nbytes) layer_buf.resize(e_ent.nbytes);
                    mf.read_tensor_host(bname, layer_buf.data());
                    size_t bsz = layers[l].blob_bytes;
                    for (int e = 0; e < NUM_EXPERTS; ++e) {
                        int key = l * NUM_EXPERTS + e;
                        int sid = exp_slab_id[key];
                        if (sid >= 0) {
                            uint64_t off = exp_slab_off[key];
                            std::memcpy(reinterpret_cast<uint8_t*>(exp_slabs[sid].contents) + off,
                                        layer_buf.data() + (size_t)e * bsz, bsz);
                            locs[e].slab = (uint32_t)sid;
                            locs[e].offset = off;
                        } else if (exp_lru_slot[key] >= 0) {
                            int slot = exp_lru_slot[key];
                            uint64_t off = (uint64_t)slot * stage_stride;
                            std::memcpy(reinterpret_cast<uint8_t*>(exp_stage.contents) + off,
                                        layer_buf.data() + (size_t)e * bsz, bsz);
                            locs[e].slab = 3;
                            locs[e].offset = off;
                        }
                    }
                }
            }
            mf.close();

            const char* kv_str = (kv_mode == 0) ? "BF16" : (kv_mode == 1 ? "INT8" : "INT4");
            std::printf("[Metal] Experts wired: %d/%d (%.1f%% = %.2f GiB, profile=%s) + cold_lru=%d slots (%.2f GiB) in %.2fs\n",
                        static_experts, total_experts, 100.0 * static_experts / total_experts,
                        static_exp_bytes / 1073741824.0, loaded_prof ? "Q4EP" : "round-robin",
                        stage_slots, stage_bytes / 1073741824.0, now_sec() - te);
            std::printf("[Metal] Ready! max_seq=%d (%s KV) | Total wired Metal=%.2f / %.2f GiB recWS (%.2f GiB RAM)\n",
                        max_seq, kv_str, total_wired_bytes / 1073741824.0,
                        rec_ws_bytes / 1073741824.0, hw_mem_bytes / 1073741824.0);

            init_prefix_cache();
            reset_state();
        }
    }

    // ========================================================================
    // Prefix cache wiring. Every buffer below is a shared-storage MTLBuffer and every command buffer in this file is
    // committed through commit_and_wait(), so between calls into Metal the GPU is idle and `contents` is current:
    // a checkpoint, a spill and a restore are plain memcpy (q4pc::SharedMemory).
    // ========================================================================
    void init_prefix_cache() {
        const size_t kv_tok_bytes    = (kv_mode == 0) ? KV_TOK_BYTES_BF16 : (kv_mode == 1 ? KV_TOK_BYTES_INT8 : KV_TOK_BYTES_INT4);
        const size_t scale_tok_bytes = (kv_mode == 0) ? 0 : KV_SCALE_TOK_BYTES;
        if (prefix_cache_slots <= 0) {
            std::printf("[Metal] Prefix cache: off (--no-prefix-cache)\n");
            return;
        }
        // The cache copies `tokens * bytes-per-token` out of these buffers: refuse to run if the geometry above ever
        // stops matching what allocate_states_and_scratch() allocated.
        // A checkpoint falls on a multiple of pf_chunk: it must also fall on an index-group boundary, and (for the
        // drafter's ring, see prefill) pf_chunk must divide the drafter's window.
        bool geometry_ok = (pf_chunk % IDX_GROUP_TOKENS == 0) && (DF_SLIDING_WIN % pf_chunk == 0);
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            geometry_ok = geometry_ok
                && b_k_cache[q].length >= (size_t)max_seq * kv_tok_bytes
                && b_v_cache[q].length >= (size_t)max_seq * kv_tok_bytes
                && b_k_scales[q].length >= (size_t)max_seq * scale_tok_bytes
                && b_v_scales[q].length >= (size_t)max_seq * scale_tok_bytes
                && b_idx_k_grp[q].length >= (size_t)(max_seq / IDX_GROUP_TOKENS) * IDX_GRP_BYTES
                && b_idx_k_sc[q].length >= (size_t)(max_seq / IDX_GROUP_TOKENS) * IDX_GRP_SC_BYTES;
        }
        if (!geometry_ok) {
            std::fprintf(stderr, "[Metal] WARNING: prefix cache disabled: the KV buffer sizes or the prefill chunk do not match its layout.\n");
            prefix_cache_slots = 0;
            return;
        }

        // The recurrent state a checkpoint carries. KV rows, index groups and the scratch buffers are not in it.
        std::vector<q4pc::StateRegion> state;
        auto add = [&](id<MTLBuffer> b) { state.push_back({b.contents, (size_t)b.length}); };
        for (int i = 0; i < 30; ++i) add(b_gdn_state[i]);
        for (int i = 0; i < 30; ++i) add(b_gdn_conv_state[i]);
        add(b_ple_conv_state);
        state.push_back({ple_store.prev_toks, sizeof(ple_store.prev_toks)}); // the PLE n-gram context (CPU side)
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) add(b_idx_tail[q]);
        if (has_dflash) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) add(b_df_k_cache[l]);
            for (int l = 0; l < DF_NUM_LAYERS; ++l) add(b_df_v_cache[l]);
        }
        size_t blob_bytes = 0;
        for (const auto& r : state) blob_bytes += r.bytes;

        // Cap the KV budget: half of the RAM the engine has left unwired, after the slots' own blobs.
        size_t budget = prefix_cache_kv_budget_bytes;
        if (budget > 0) {
            const uint64_t unwired = (hw_mem_bytes > total_wired_bytes) ? (hw_mem_bytes - total_wired_bytes) : 0;
            const uint64_t blobs = (uint64_t)prefix_cache_slots * blob_bytes;
            const uint64_t share = unwired / PREFIX_CACHE_UNWIRED_SHARE_DIV;
            const uint64_t cap = (share > blobs) ? (share - blobs) : 0;
            if ((uint64_t)budget > cap) {
                std::fprintf(stderr, "[Metal] WARNING: --prefix-cache-ram-gib %.2f exceeds what this Mac can spare; capped to %.2f GiB "
                                     "(half of the %.2f GiB not wired for Metal, minus %.2f GiB of checkpoint slots).\n",
                             (double)budget / BYTES_PER_GIB, (double)cap / BYTES_PER_GIB,
                             (double)unwired / BYTES_PER_GIB, (double)blobs / BYTES_PER_GIB);
                budget = (size_t)cap;
            }
        }

        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            pc_k[q]         = b_k_cache[q].contents;
            pc_v[q]         = b_v_cache[q].contents;
            pc_k_scales[q]  = b_k_scales[q].contents;
            pc_v_scales[q]  = b_v_scales[q].contents;
            pc_idx_k_grp[q] = b_idx_k_grp[q].contents;
            pc_idx_k_sc[q]  = b_idx_k_sc[q].contents;
        }
        pc_kv_view.n_layers         = NUM_QSA_LAYERS;
        pc_kv_view.k                = pc_k;
        pc_kv_view.v                = pc_v;
        pc_kv_view.k_scales         = pc_k_scales;
        pc_kv_view.v_scales         = pc_v_scales;
        pc_kv_view.idx_k_grp        = pc_idx_k_grp;
        pc_kv_view.idx_k_sc         = pc_idx_k_sc;
        pc_kv_view.kv_tok_bytes     = kv_tok_bytes;
        pc_kv_view.scale_tok_bytes  = scale_tok_bytes;
        pc_kv_view.idx_grp_bytes    = IDX_GRP_BYTES;
        pc_kv_view.idx_sc_bytes     = IDX_GRP_SC_BYTES;
        pc_kv_view.idx_group_tokens = IDX_GROUP_TOKENS;

        prefix_cache.init(prefix_cache_slots, budget, pf_chunk, state);
        log_prefix_cache = (std::getenv("QWEN4_LOG_CACHE") != nullptr);
        const size_t kv_per_tok = (size_t)NUM_QSA_LAYERS
            * (2 * kv_tok_bytes + 2 * scale_tok_bytes + (IDX_GRP_BYTES + IDX_GRP_SC_BYTES) / IDX_GROUP_TOKENS);
        std::printf("[Metal] Prefix cache: %d slots x %.1f MiB host RAM (allocated on first use) | checkpoint every %d tokens | "
                    "KV budget %.2f GiB (%s; %.1f KiB per kept token)\n",
                    prefix_cache_slots, (double)blob_bytes / BYTES_PER_MIB, pf_chunk,
                    (double)budget / BYTES_PER_GIB,
                    (budget > 0) ? "conversations can alternate" : "off: one conversation at a time",
                    (double)kv_per_tok / 1024.0);
    }

    void allocate_states_and_scratch() {
        // Precompute exact FP64 RoPE tables on CPU (zero transcendental ops on GPU + bit-exact CUDA parity!)
        int rope_len = max_seq + 128;
        rope_cos_qsa = alloc_shared((size_t)rope_len * 32 * sizeof(float));
        rope_sin_qsa = alloc_shared((size_t)rope_len * 32 * sizeof(float));
        float* rcos = reinterpret_cast<float*>(rope_cos_qsa.contents);
        float* rsin = reinterpret_cast<float*>(rope_sin_qsa.contents);
        double inv_qsa[32];
        for (int pair = 0; pair < 32; ++pair) {
            inv_qsa[pair] = 1.0 / std::pow((double)ROPE_THETA, (2.0 * pair) / (double)ATTN_ROPE_DIM);
        }
        for (int pos = 0; pos < rope_len; ++pos) {
            for (int pair = 0; pair < 32; ++pair) {
                double ang = (double)pos * inv_qsa[pair];
                rcos[(size_t)pos * 32 + pair] = (float)std::cos(ang);
                rsin[(size_t)pos * 32 + pair] = (float)std::sin(ang);
            }
        }
        rope_inv_df = alloc_shared(64 * sizeof(float));
        float* rinv_df = reinterpret_cast<float*>(rope_inv_df.contents);
        for (int pair = 0; pair < 64; ++pair) {
            rinv_df[pair] = (float)(1.0 / std::pow((double)ROPE_THETA, (2.0 * pair) / 128.0));
        }

        // Persistent States
        b_ple_conv_state = alloc_shared(9 * HC_DIM * 2);
        for (int i = 0; i < 30; ++i) {
            b_gdn_state[i]      = alloc_shared(32 * 128 * 128 * sizeof(float));
            b_gdn_conv_state[i] = alloc_shared(3 * GDN_QKV_DIM * sizeof(float));
            b_gdn_preconv[i]    = alloc_shared((size_t)max_verify_T * GDN_QKV_DIM * sizeof(float));
            b_gdn_ba_save[i]    = alloc_shared((size_t)max_verify_T * 64 * sizeof(float));
            b_gdn_qkvz_save[i]  = alloc_shared((size_t)max_verify_T * 12288 * 2);
        }

        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            if (kv_mode == 0) {
                size_t kb = (size_t)max_seq * 2 * 256 * 2;
                b_k_cache[q]  = alloc_shared(kb);
                b_v_cache[q]  = alloc_shared(kb);
                b_k_scales[q] = dummy_buf;
                b_v_scales[q] = dummy_buf;
            } else if (kv_mode == 1) {
                size_t kb = (size_t)max_seq * 2 * 256;
                size_t sb = (size_t)max_seq * 2 * 8 * 2;
                b_k_cache[q]  = alloc_shared(kb);
                b_v_cache[q]  = alloc_shared(kb);
                b_k_scales[q] = alloc_shared(sb);
                b_v_scales[q] = alloc_shared(sb);
            } else {
                size_t kb = (size_t)max_seq * 2 * 128;
                size_t sb = (size_t)max_seq * 2 * 8 * 2;
                b_k_cache[q]  = alloc_shared(kb);
                b_v_cache[q]  = alloc_shared(kb);
                b_k_scales[q] = alloc_shared(sb);
                b_v_scales[q] = alloc_shared(sb);
            }
            b_idx_k_grp[q]    = alloc_shared((size_t)max_groups * 128);
            b_idx_k_sc[q]     = alloc_shared((size_t)max_groups * sizeof(float));
            b_idx_tail[q]     = alloc_shared(3 * 128 * 2);
            b_idx_raw_save[q] = alloc_shared((size_t)max_verify_T * 128 * 2);
        }

        if (has_dflash) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                b_df_k_cache[l] = alloc_shared((size_t)DF_SLIDING_WIN * 2 * 128 * 2);
                b_df_v_cache[l] = alloc_shared((size_t)DF_SLIDING_WIN * 2 * 128 * 2);
            }
        }

        // Scratch activations
        int C = pf_chunk;
        b_emb_in          = alloc_shared((size_t)C * HIDDEN_SIZE * 2);
        b_hyper           = alloc_shared((size_t)C * HC_DIM * 2);
        b_normed          = alloc_shared((size_t)C * HC_DIM * 2);
        b_hc_down_inj_f32 = alloc_shared((size_t)C * 264 * sizeof(float));
        b_hc_down         = alloc_shared((size_t)C * 256 * 2);
        b_hc_up           = alloc_shared((size_t)C * HC_DIM * 2);
        b_mixed           = alloc_shared((size_t)C * HIDDEN_SIZE * 2);
        b_inj_w           = alloc_shared((size_t)C * 4 * sizeof(float));

        b_ple_emb         = alloc_shared((size_t)C * PLE_IN_DIM * 2);
        b_ple_k           = alloc_shared((size_t)C * HC_DIM * 2);
        b_ple_kn          = alloc_shared((size_t)C * HC_DIM * 2);
        b_ple_qn          = alloc_shared((size_t)C * HC_DIM * 2);
        b_ple_v           = alloc_shared((size_t)C * HIDDEN_SIZE * 2);
        b_ple_gv          = alloc_shared((size_t)C * HC_DIM * 2);
        b_ple_gvn         = alloc_shared((size_t)C * HC_DIM * 2);

        b_gdn_qkvz        = alloc_shared((size_t)C * 12288 * 2);
        b_gdn_ba_f32      = alloc_shared((size_t)C * 64 * sizeof(float));
        b_gdn_core        = alloc_shared((size_t)C * 4096 * 2);
        b_block_out       = alloc_shared((size_t)C * HIDDEN_SIZE * 2);

        b_q_raw           = alloc_shared((size_t)C * 8192 * 2);
        b_k_raw           = alloc_shared((size_t)C * 512 * 2);
        b_v_raw           = alloc_shared((size_t)C * 512 * 2);
        b_idx_qk          = alloc_shared((size_t)C * 640 * 2);
        b_q_rot           = alloc_shared((size_t)C * 4096 * 2);
        b_q_gate          = alloc_shared((size_t)C * 4096 * 2);
        b_attn_out        = alloc_shared((size_t)C * 4096 * 2);
        b_idx_q_s8        = alloc_shared((size_t)C * 4 * 128);
        b_idx_q_sc        = alloc_shared((size_t)C * 4 * sizeof(float));
        b_qsa_scores      = alloc_shared((size_t)C * max_groups * sizeof(float));
        b_qsa_topk        = alloc_shared((size_t)C * 512 * sizeof(int));

        size_t max_part_slots = std::max<size_t>((size_t)max_verify_T * 16 * 8, (size_t)C * 16 * 1);
        b_part_O          = alloc_shared(max_part_slots * 256 * sizeof(float));
        b_part_m          = alloc_shared(max_part_slots * sizeof(float));
        b_part_l          = alloc_shared(max_part_slots * sizeof(float));

        b_router_logits   = alloc_shared((size_t)C * 256 * sizeof(float));
        b_topk_ids        = alloc_shared((size_t)C * 8 * sizeof(int));
        b_topk_w          = alloc_shared((size_t)C * 8 * sizeof(float));
        b_exp_off         = alloc_shared(257 * sizeof(int));
        b_act_exp         = alloc_shared(256 * sizeof(int));
        b_n_act           = alloc_shared(sizeof(int));
        b_sorted_tok      = alloc_shared((size_t)C * 8 * sizeof(int));
        b_sorted_slot     = alloc_shared((size_t)C * 8 * sizeof(int));
        b_moe_inter       = alloc_shared((size_t)C * 8 * MOE_INTER * 2);
        b_moe_part8       = alloc_shared((size_t)C * 8 * HIDDEN_SIZE * sizeof(float));

        b_sh_g            = alloc_shared((size_t)C * 512 * 2);
        b_sh_u            = alloc_shared((size_t)C * 512 * 2);
        b_sh_act          = alloc_shared((size_t)C * 512 * 2);
        b_sh_out          = alloc_shared((size_t)C * HIDDEN_SIZE * 2);
        b_sh_gate_f32     = alloc_shared((size_t)C * sizeof(float));

        b_lm_part_v       = alloc_shared((size_t)max_verify_T * LM_PARTS * sizeof(float));
        b_lm_part_i       = alloc_shared((size_t)max_verify_T * LM_PARTS * sizeof(int));
        b_out_ids         = alloc_shared((size_t)max_verify_T * sizeof(int64_t));

        if (has_dflash) {
            b_df_taps    = alloc_shared((size_t)C * 10240 * 2);
            b_df_ctx_h   = alloc_shared((size_t)C * 2048 * 2);
            b_df_ctx_kv  = alloc_shared((size_t)C * 512 * 2);
            b_df_x       = alloc_shared(8 * 2048 * 2);
            b_df_xn      = alloc_shared(8 * 2048 * 2);
            b_df_c1      = alloc_shared(8 * 2048 * 2);
            b_df_coeffs  = alloc_shared(8 * 512 * 2);
            b_df_qkv     = alloc_shared(8 * 2560 * 2);
            b_df_attn    = alloc_shared(8 * 2048 * 2);
            b_df_o       = alloc_shared(8 * 2048 * 2);
            b_df_gu      = alloc_shared(8 * 12288 * 2);
            b_df_act     = alloc_shared(8 * 6144 * 2);
            b_df_dn      = alloc_shared(8 * 2048 * 2);
            b_df_hproj   = alloc_shared(8 * 256 * 2);
            b_df_part_v  = alloc_shared(7 * DF_TOPK_BLOCKS * 16 * sizeof(float));
            b_df_part_i  = alloc_shared(7 * DF_TOPK_BLOCKS * 16 * sizeof(int));
            b_df_top16_v = alloc_shared(7 * 16 * sizeof(float));
            b_df_top16_i = alloc_shared(7 * 16 * sizeof(int64_t));
        }
    }

    // Clears the live sequence state. Checkpoints that depend on the live KV go with it; slots that hold their own KV
    // (--prefix-cache-ram-gib) stay, because nothing here changes the weights or the KV mode they were taken under.
    void reset_state() {
        cur_pos = 0;
        df_ctx_len = 0;
        prefix_cache.invalidate_live();
        ple_store.reset();
        std::memset(b_ple_conv_state.contents, 0, b_ple_conv_state.length);
        for (int i = 0; i < 30; ++i) {
            std::memset(b_gdn_state[i].contents, 0, b_gdn_state[i].length);
            std::memset(b_gdn_conv_state[i].contents, 0, b_gdn_conv_state[i].length);
        }
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            std::memset(b_idx_tail[q].contents, 0, b_idx_tail[q].length);
        }
    }

    void enable_expert_profiler() {
        if (!b_exp_hist) {
            b_exp_hist = alloc_shared(NUM_LAYERS * NUM_EXPERTS * sizeof(uint32_t));
            std::memset(b_exp_hist.contents, 0, b_exp_hist.length);
        }
    }

    void dump_expert_profile(const std::string& path) {
        if (!b_exp_hist) return;
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) { std::fprintf(stderr, "Cannot write %s\n", path.c_str()); return; }
        uint32_t magic = 0x50453451u;
        std::fwrite(&magic, 4, 1, f);
        std::fwrite(b_exp_hist.contents, 4, NUM_LAYERS * NUM_EXPERTS, f);
        std::fclose(f);
        std::printf("Dumped measured expert profile (%s)\n", path.c_str());
    }

    // ========================================================================
    // Core Target Forward Pass (B=1, B=8..64 verify, or B<=128 prefill!)
    //   - On 24GB+ Macs (need_cold_stream=false): ONE single MTLCommandBuffer
    //     + ONE MTLComputeCommandEncoder for the ENTIRE 40-layer forward pass!
    //   - On 16GB Macs (need_cold_stream=true): syncs right after router(l)
    //     to fetch any cold LRU-miss expert via parallel NVMe pread() while
    //     keeping all other ops per layer fused in one encoder!
    // ========================================================================
    void forward_target(const int64_t* tok_ids, int B, bool is_verify, bool use_sparse, int base_pos, bool run_lm_head) {
        @autoreleasepool {
            // 1. CPU zero-copy NVMe lookups for embed_tokens & PLE (written directly into shared MTLBuffers!)
            embed_store.lookup_batch(tok_ids, B, reinterpret_cast<uint16_t*>(b_emb_in.contents));
            ple_store.lookup_batch(tok_ids, B, reinterpret_cast<uint16_t*>(b_ple_emb.contents));
            if (!is_verify) ple_store.commit_tokens(tok_ids, B);

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // Widen embed [B, 2048] -> hyper [B, 8192]
            [enc setComputePipelineState:pso("k_embed_widen")];
            [enc setBuffer:b_emb_in offset:0 atIndex:0];
            [enc setBuffer:b_hyper  offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(8, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Layer 0 initial grouped RMSNorm
            [enc setComputePipelineState:pso("k_grouped_rmsnorm_2048")];
            [enc setBuffer:b_hyper offset:0 atIndex:0];
            [enc setBuffer:layers[0].ahc_norm.buf offset:layers[0].ahc_norm.offset atIndex:1];
            [enc setBuffer:b_normed offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(B, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            int gdn_idx = 0, qsa_idx = 0, tap_idx = 0;

            for (int l = 0; l < NUM_LAYERS; ++l) {
                const auto& lw = layers[l];

                // Layer 1 PLE (BEFORE Layer 1 attn_hyper_connection!)
                if (l == 1) {
                    encode_matmul(enc, w_ple_key, b_ple_emb, 0, b_ple_k, 0, B, false);
                    encode_matmul(enc, w_ple_val, b_ple_emb, 0, b_ple_v, 0, B, false);

                    [enc setComputePipelineState:pso("k_grouped_rmsnorm_2048")];
                    [enc setBuffer:b_ple_k offset:0 atIndex:0];
                    [enc setBuffer:w_ple_nk.buf offset:w_ple_nk.offset atIndex:1];
                    [enc setBuffer:b_ple_kn offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setBuffer:b_hyper offset:0 atIndex:0];
                    [enc setBuffer:w_ple_nq.buf offset:w_ple_nq.offset atIndex:1];
                    [enc setBuffer:b_ple_qn offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso("k_ple_gate_streams")];
                    [enc setBuffer:b_ple_kn offset:0 atIndex:0];
                    [enc setBuffer:b_ple_qn offset:0 atIndex:1];
                    [enc setBuffer:b_ple_v  offset:0 atIndex:2];
                    [enc setBuffer:w_ple_nc.buf offset:w_ple_nc.offset atIndex:3];
                    [enc setBuffer:b_ple_gv  offset:0 atIndex:4];
                    [enc setBuffer:b_ple_gvn offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso("k_ple_dilated_conv_add")];
                    [enc setBuffer:b_hyper offset:0 atIndex:0];
                    [enc setBuffer:b_ple_gv offset:0 atIndex:1];
                    [enc setBuffer:b_ple_gvn offset:0 atIndex:2];
                    [enc setBuffer:w_ple_conv.buf offset:w_ple_conv.offset atIndex:3];
                    [enc setBuffer:b_ple_conv_state offset:0 atIndex:4];
                    PleConvParams pcp{B, is_verify ? 0 : B, 1};
                    [enc setBytes:&pcp length:sizeof(pcp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    // Re-norm hyper after PLE residual add
                    [enc setComputePipelineState:pso("k_grouped_rmsnorm_2048")];
                    [enc setBuffer:b_hyper offset:0 atIndex:0];
                    [enc setBuffer:lw.ahc_norm.buf offset:lw.ahc_norm.offset atIndex:1];
                    [enc setBuffer:b_normed offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // Attention Hyper-Connection Input Mix
                encode_matmul(enc, lw.ahc_down_inj, b_normed, 0, b_hc_down_inj_f32, 0, B, true);
                {
                    int in_stride = lw.ahc_down_inj.N;
                    [enc setComputePipelineState:pso("k_hc_down_silu_inj")];
                    [enc setBuffer:b_hc_down_inj_f32 offset:0 atIndex:0];
                    [enc setBuffer:b_hc_down offset:0 atIndex:1];
                    [enc setBuffer:b_inj_w offset:0 atIndex:2];
                    [enc setBytes:&in_stride length:sizeof(in_stride) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                encode_matmul(enc, lw.ahc_up, b_hc_down, 0, b_hc_up, 0, B, false);
                [enc setComputePipelineState:pso("k_hc_mix_finalize")];
                [enc setBuffer:b_normed offset:0 atIndex:0];
                [enc setBuffer:b_hc_up  offset:0 atIndex:1];
                [enc setBuffer:b_mixed  offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // Capture DFlash2 target taps at layers {20, 24, 28, 32, 36}
                if (has_dflash && tap_idx < DF_NUM_TAPS && l == DF_TAP_LAYERS[tap_idx]) {
                    [enc setComputePipelineState:pso("k_df_capture_tap")];
                    [enc setBuffer:b_mixed offset:0 atIndex:0];
                    [enc setBuffer:b_df_taps offset:0 atIndex:1];
                    [enc setBytes:&tap_idx length:sizeof(tap_idx) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(8, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    tap_idx++;
                }

                // Attention / GDN Sub-Block
                if (l % 4 != 3) {
                    int gi = gdn_idx++;
                    encode_matmul(enc, lw.gdn_qkvz, b_mixed, 0, b_gdn_qkvz, 0, B, false);
                    encode_matmul(enc, lw.gdn_ba,   b_mixed, 0, b_gdn_ba_f32, 0, B, true);

                    [enc setComputePipelineState:pso("k_gdn_conv1d_silu")];
                    [enc setBuffer:b_gdn_qkvz offset:0 atIndex:0];
                    [enc setBuffer:lw.gdn_conv.buf offset:lw.gdn_conv.offset atIndex:1];
                    [enc setBuffer:b_gdn_conv_state[gi] offset:0 atIndex:2];
                    [enc setBuffer:b_gdn_preconv[gi] offset:0 atIndex:3];
                    GdnConvParams gcp{B, is_verify ? 0 : B, is_verify ? 1 : 0};
                    [enc setBytes:&gcp length:sizeof(gcp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    if (is_verify) {
                        encode_copy_u32(enc, b_gdn_qkvz, 0, b_gdn_qkvz_save[gi], 0, (size_t)B * 12288 * 2);
                        encode_copy_u32(enc, b_gdn_ba_f32, 0, b_gdn_ba_save[gi], 0, (size_t)B * 64 * sizeof(float));
                    }

                    [enc setComputePipelineState:pso("k_gdn_recurrence")];
                    [enc setBuffer:b_gdn_qkvz offset:0 atIndex:0];
                    [enc setBuffer:b_gdn_ba_f32 offset:0 atIndex:1];
                    [enc setBuffer:lw.gdn_neg_A.buf offset:lw.gdn_neg_A.offset atIndex:2];
                    [enc setBuffer:lw.gdn_dt_bias.buf offset:lw.gdn_dt_bias.offset atIndex:3];
                    [enc setBuffer:b_gdn_state[gi] offset:0 atIndex:4];
                    [enc setBuffer:b_gdn_core offset:0 atIndex:5];
                    GdnRecParams grp{B, is_verify ? 0 : 1, 1};
                    [enc setBytes:&grp length:sizeof(grp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso("k_gdn_norm_gate")];
                    [enc setBuffer:b_gdn_core offset:0 atIndex:0];
                    [enc setBuffer:b_gdn_qkvz offset:0 atIndex:1];
                    [enc setBuffer:lw.gdn_norm.buf offset:lw.gdn_norm.offset atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    encode_matmul(enc, lw.gdn_out, b_gdn_core, 0, b_block_out, 0, B, false);
                } else {
                    int qi = qsa_idx++;
                    encode_matmul(enc, lw.attn_q,      b_mixed, 0, b_q_raw,  0, B, false);
                    encode_matmul(enc, lw.attn_k,      b_mixed, 0, b_k_raw,  0, B, false);
                    encode_matmul(enc, lw.attn_v,      b_mixed, 0, b_v_raw,  0, B, false);
                    encode_matmul(enc, lw.attn_idx_qk, b_mixed, 0, b_idx_qk, 0, B, false);

                    [enc setComputePipelineState:pso("k_qsa_qkv_rope_store_kv")];
                    [enc setBuffer:b_q_raw offset:0 atIndex:0];
                    [enc setBuffer:b_k_raw offset:0 atIndex:1];
                    [enc setBuffer:b_v_raw offset:0 atIndex:2];
                    [enc setBuffer:b_idx_qk offset:0 atIndex:3];
                    [enc setBuffer:lw.attn_q_norm.buf offset:lw.attn_q_norm.offset atIndex:4];
                    [enc setBuffer:lw.attn_k_norm.buf offset:lw.attn_k_norm.offset atIndex:5];
                    [enc setBuffer:lw.attn_idx_qn.buf offset:lw.attn_idx_qn.offset atIndex:6];
                    [enc setBuffer:lw.attn_idx_kn.buf offset:lw.attn_idx_kn.offset atIndex:7];
                    [enc setBuffer:b_idx_tail[qi] offset:0 atIndex:8];
                    [enc setBuffer:rope_cos_qsa offset:0 atIndex:9];
                    [enc setBuffer:rope_sin_qsa offset:0 atIndex:10];
                    [enc setBuffer:b_q_rot offset:0 atIndex:11];
                    [enc setBuffer:b_q_gate offset:0 atIndex:12];
                    [enc setBuffer:b_idx_q_s8 offset:0 atIndex:13];
                    [enc setBuffer:b_idx_q_sc offset:0 atIndex:14];
                    [enc setBuffer:b_k_cache[qi] offset:0 atIndex:15];
                    [enc setBuffer:b_v_cache[qi] offset:0 atIndex:16];
                    [enc setBuffer:b_k_scales[qi] offset:0 atIndex:17];
                    [enc setBuffer:b_v_scales[qi] offset:0 atIndex:18];
                    [enc setBuffer:b_idx_k_grp[qi] offset:0 atIndex:19];
                    [enc setBuffer:b_idx_k_sc[qi] offset:0 atIndex:20];
                    [enc setBuffer:b_idx_raw_save[qi] offset:0 atIndex:21];
                    QsaStoreParams qsp{base_pos, kv_mode, is_verify ? 1 : 0};
                    [enc setBytes:&qsp length:sizeof(qsp) atIndex:22];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 25, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    if (!is_verify) {
                        [enc setComputePipelineState:pso("k_qsa_idx_tail_commit")];
                        [enc setBuffer:b_idx_tail[qi] offset:0 atIndex:0];
                        [enc setBuffer:b_idx_qk offset:0 atIndex:1];
                        IdxTailParams itp{640, 512, base_pos, B};
                        [enc setBytes:&itp length:sizeof(itp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }

                    if (use_sparse) {
                        int n_groups = (base_pos + B) >> 2;
                        IdxScoreParams isp{base_pos, max_groups, n_groups};
                        if (n_groups > 0) {
                            [enc setComputePipelineState:pso("k_qsa_idx_score")];
                            [enc setBuffer:b_idx_q_s8 offset:0 atIndex:0];
                            [enc setBuffer:b_idx_q_sc offset:0 atIndex:1];
                            [enc setBuffer:b_idx_k_grp[qi] offset:0 atIndex:2];
                            [enc setBuffer:b_idx_k_sc[qi] offset:0 atIndex:3];
                            [enc setBuffer:b_qsa_scores offset:0 atIndex:4];
                            [enc setBytes:&isp length:sizeof(isp) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake((n_groups + 3) / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        [enc setComputePipelineState:pso("k_qsa_topk_512grp")];
                        [enc setBuffer:b_qsa_scores offset:0 atIndex:0];
                        [enc setBuffer:b_qsa_topk offset:0 atIndex:1];
                        [enc setBytes:&isp length:sizeof(isp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    }

                    // Keep n_splits=8 across ALL decode/verify sizes (B=1, 8, 16, 32, 64) for 100% 0-diff parity!
                    int n_splits = (is_verify || B == 1) ? 8 : 1;
                    [enc setComputePipelineState:pso("k_qsa_splitkv_gqa8")];
                    [enc setBuffer:b_q_rot offset:0 atIndex:0];
                    [enc setBuffer:b_k_cache[qi] offset:0 atIndex:1];
                    [enc setBuffer:b_v_cache[qi] offset:0 atIndex:2];
                    [enc setBuffer:b_k_scales[qi] offset:0 atIndex:3];
                    [enc setBuffer:b_v_scales[qi] offset:0 atIndex:4];
                    [enc setBuffer:b_qsa_topk offset:0 atIndex:5];
                    [enc setBuffer:b_part_O offset:0 atIndex:6];
                    [enc setBuffer:b_part_m offset:0 atIndex:7];
                    [enc setBuffer:b_part_l offset:0 atIndex:8];
                    QsaAttnParams qap{base_pos, n_splits, use_sparse ? 1 : 0, kv_mode};
                    [enc setBytes:&qap length:sizeof(qap) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 2, n_splits) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso("k_qsa_splitkv_stage2_gate")];
                    [enc setBuffer:b_part_O offset:0 atIndex:0];
                    [enc setBuffer:b_part_m offset:0 atIndex:1];
                    [enc setBuffer:b_part_l offset:0 atIndex:2];
                    [enc setBuffer:b_q_gate offset:0 atIndex:3];
                    [enc setBuffer:b_attn_out offset:0 atIndex:4];
                    [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 16, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    encode_matmul(enc, lw.attn_o, b_attn_out, 0, b_block_out, 0, B, false);
                }

                // Attn HC Combine + FFN HC Norm
                {
                    [enc setComputePipelineState:pso("k_hc_combine_cvec_norm")];
                    [enc setBuffer:b_hyper offset:0 atIndex:0];
                    [enc setBuffer:b_block_out offset:0 atIndex:1];
                    [enc setBuffer:dummy_buf offset:0 atIndex:2];
                    [enc setBuffer:dummy_buf offset:0 atIndex:3];
                    [enc setBuffer:dummy_buf offset:0 atIndex:4];
                    [enc setBuffer:b_inj_w offset:0 atIndex:5];
                    [enc setBuffer:dummy_buf offset:0 atIndex:6];
                    [enc setBuffer:lw.mhc_norm.buf offset:lw.mhc_norm.offset atIndex:7];
                    [enc setBuffer:b_normed offset:0 atIndex:8];
                    HcCombineParams hcp{0, 0, 0.0f, 1};
                    [enc setBytes:&hcp length:sizeof(hcp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // FFN Hyper-Connection Input Mix
                encode_matmul(enc, lw.mhc_down_inj, b_normed, 0, b_hc_down_inj_f32, 0, B, true);
                {
                    int in_stride = lw.mhc_down_inj.N;
                    [enc setComputePipelineState:pso("k_hc_down_silu_inj")];
                    [enc setBuffer:b_hc_down_inj_f32 offset:0 atIndex:0];
                    [enc setBuffer:b_hc_down offset:0 atIndex:1];
                    [enc setBuffer:b_inj_w offset:0 atIndex:2];
                    [enc setBytes:&in_stride length:sizeof(in_stride) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                encode_matmul(enc, lw.mhc_up, b_hc_down, 0, b_hc_up, 0, B, false);
                [enc setComputePipelineState:pso("k_hc_mix_finalize")];
                [enc setBuffer:b_normed offset:0 atIndex:0];
                [enc setBuffer:b_hc_up  offset:0 atIndex:1];
                [enc setBuffer:b_mixed  offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // MoE Router -> Top-8 Softmax!
                encode_matmul(enc, lw.moe_router, b_mixed, 0, b_router_logits, 0, B, true);
                [enc setComputePipelineState:pso("k_router_topk8")];
                [enc setBuffer:b_router_logits offset:0 atIndex:0];
                [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                [enc setBuffer:b_topk_w offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (b_exp_hist != nil && !is_verify) {
                    uint32_t cnt = (uint32_t)(B * TOP_K);
                    [enc setComputePipelineState:pso("k_acc_exp_hist")];
                    [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                    [enc setBuffer:b_exp_hist offset:(size_t)l * NUM_EXPERTS * sizeof(uint32_t) atIndex:1];
                    [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((cnt + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // Shared Expert (runs inside the same CB before sync, so ZERO extra CB split!)
                [enc setComputePipelineState:pso("k_sh_gate_dot_f32")];
                [enc setBuffer:lw.moe_sh_gate.buf offset:lw.moe_sh_gate.offset atIndex:0];
                [enc setBuffer:b_mixed offset:0 atIndex:1];
                [enc setBuffer:b_sh_gate_f32 offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_matmul(enc, lw.moe_sh_g, b_mixed, 0, b_sh_g, 0, B, false);
                encode_matmul(enc, lw.moe_sh_u, b_mixed, 0, b_sh_u, 0, B, false);
                [enc setComputePipelineState:pso("k_swiglu_512")];
                [enc setBuffer:b_sh_g offset:0 atIndex:0];
                [enc setBuffer:b_sh_u offset:0 atIndex:1];
                [enc setBuffer:b_sh_act offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(2, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_matmul(enc, lw.moe_sh_d, b_sh_act, 0, b_sh_out, 0, B, false);

                // Sync ONLY for ColdExpertCache::ensure_layer() on 16GB tier (1 CB per layer instead of 2!)
                if (need_cold_stream && !lw.all_static) {
                    [enc endEncoding];
                    commit_and_wait(cb);
                    auto* locs = reinterpret_cast<ColdExpertCache::ExpLoc*>(lw.exp_locs.contents);
                    cold_cache.ensure_layer(l, reinterpret_cast<const int*>(b_topk_ids.contents), B * TOP_K, locs);
                    cb = [queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                }

                // MoE Routed Experts (Unified 7.5 KB tgMem sgMMA for ALL B >= 1 -> 100% 0-DIFF B=1..64!)
                MoeParams mp{lw.gu_row_bytes, lw.dn_row_bytes, lw.up_off, lw.dn_off};
                const char* gu_suf = gtype_suffix(lw.gu_type);
                const char* dn_suf = gtype_suffix(lw.dn_type);
                int is_t1 = (B == 1) ? 1 : 0;
                int max_exp_grid = (B == 1) ? TOP_K : std::min(256, B * TOP_K);
                if (B > 1) {
                    [enc setComputePipelineState:pso("k_moe_group_tokens")];
                    [enc setBuffer:b_topk_ids    offset:0 atIndex:0];
                    [enc setBuffer:b_exp_off     offset:0 atIndex:1];
                    [enc setBuffer:b_act_exp     offset:0 atIndex:2];
                    [enc setBuffer:b_n_act       offset:0 atIndex:3];
                    [enc setBuffer:b_sorted_tok  offset:0 atIndex:4];
                    [enc setBuffer:b_sorted_slot offset:0 atIndex:5];
                    [enc setBytes:&B length:sizeof(B) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc setComputePipelineState:pso(std::string("moe_gu_sgmma_") + gu_suf)];
                [enc setBuffer:lw.exp_locs  offset:0 atIndex:0];
                [enc setBuffer:exp_slabs[0] offset:0 atIndex:1];
                [enc setBuffer:exp_slabs[1] offset:0 atIndex:2];
                [enc setBuffer:exp_slabs[2] offset:0 atIndex:3];
                [enc setBuffer:exp_stage    offset:0 atIndex:4];
                [enc setBuffer:(B == 1 ? b_topk_ids : b_act_exp) offset:0 atIndex:5];
                [enc setBuffer:b_n_act      offset:0 atIndex:6];
                [enc setBuffer:b_exp_off    offset:0 atIndex:7];
                [enc setBuffer:b_sorted_tok offset:0 atIndex:8];
                [enc setBuffer:b_mixed      offset:0 atIndex:9];
                [enc setBuffer:b_moe_inter  offset:0 atIndex:10];
                [enc setBytes:&mp length:sizeof(mp) atIndex:11];
                [enc setBytes:&is_t1 length:sizeof(is_t1) atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(max_exp_grid, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso(std::string("moe_dn_sgmma_") + dn_suf)];
                [enc setBuffer:lw.exp_locs   offset:0 atIndex:0];
                [enc setBuffer:exp_slabs[0]  offset:0 atIndex:1];
                [enc setBuffer:exp_slabs[1]  offset:0 atIndex:2];
                [enc setBuffer:exp_slabs[2]  offset:0 atIndex:3];
                [enc setBuffer:exp_stage     offset:0 atIndex:4];
                [enc setBuffer:(B == 1 ? b_topk_ids : b_act_exp) offset:0 atIndex:5];
                [enc setBuffer:b_n_act       offset:0 atIndex:6];
                [enc setBuffer:b_exp_off     offset:0 atIndex:7];
                [enc setBuffer:b_sorted_tok  offset:0 atIndex:8];
                [enc setBuffer:b_sorted_slot offset:0 atIndex:9];
                [enc setBuffer:b_topk_w      offset:0 atIndex:10];
                [enc setBuffer:b_moe_inter   offset:0 atIndex:11];
                [enc setBuffer:b_moe_part8   offset:0 atIndex:12];
                [enc setBytes:&mp length:sizeof(mp) atIndex:13];
                [enc setBytes:&is_t1 length:sizeof(is_t1) atIndex:14];
                [enc dispatchThreadgroups:MTLSizeMake(max_exp_grid, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // FFN HC Combine (+ optional cvec) + Next Layer Attn HC Norm!
                {
                    const MSlice& next_nw = (l + 1 < NUM_LAYERS) ? layers[l + 1].ahc_norm : w_out_hc_norm;
                    int use_cv = (has_cvec && h_cvec_scales[l] != 0.0f) ? 1 : 0;
                    float cv_s = use_cv ? (h_cvec_scales[l] * cvec_scale_mult) : 0.0f;
                    [enc setComputePipelineState:pso("k_hc_combine_cvec_norm")];
                    [enc setBuffer:b_hyper offset:0 atIndex:0];
                    [enc setBuffer:dummy_buf offset:0 atIndex:1];
                    [enc setBuffer:b_moe_part8 offset:0 atIndex:2];
                    [enc setBuffer:b_sh_out offset:0 atIndex:3];
                    [enc setBuffer:b_sh_gate_f32 offset:0 atIndex:4];
                    [enc setBuffer:b_inj_w offset:0 atIndex:5];
                    [enc setBuffer:(use_cv ? cvec_dirs : dummy_buf) offset:(use_cv ? (size_t)l * HIDDEN_SIZE * sizeof(float) : 0) atIndex:6];
                    [enc setBuffer:next_nw.buf offset:next_nw.offset atIndex:7];
                    [enc setBuffer:b_normed offset:0 atIndex:8];
                    HcCombineParams hcp{1, use_cv, cv_s, 1};
                    [enc setBytes:&hcp length:sizeof(hcp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            // Final Output HC Collapse + Fused Zero-Logit-Buffer LM-Head Argmax
            if (run_lm_head) {
                int lm_B = is_verify ? B : 1;
                size_t norm_off = (size_t)(B - lm_B) * HC_DIM * 2;
                encode_matmul(enc, w_out_hc_down, b_normed, norm_off, b_hc_down_inj_f32, 0, lm_B, true);
                [enc setComputePipelineState:pso("k_out_hc_silu_256")];
                [enc setBuffer:b_hc_down_inj_f32 offset:0 atIndex:0];
                [enc setBuffer:b_hc_down offset:0 atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(lm_B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_matmul(enc, w_out_hc_up, b_hc_down, 0, b_hc_up, 0, lm_B, false);
                [enc setComputePipelineState:pso("k_hc_mix_finalize")];
                [enc setBuffer:b_normed offset:norm_off atIndex:0];
                [enc setBuffer:b_hc_up  offset:0 atIndex:1];
                [enc setBuffer:b_mixed  offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(lm_B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                const char* lm_suf = gtype_suffix(w_lm_head.gtype);
                [enc setComputePipelineState:pso(std::string("lm_sgmma_") + lm_suf)];
                [enc setBuffer:w_lm_head.buf offset:w_lm_head.offset atIndex:0];
                [enc setBuffer:b_mixed offset:0 atIndex:1];
                [enc setBuffer:b_lm_part_v offset:0 atIndex:2];
                [enc setBuffer:b_lm_part_i offset:0 atIndex:3];
                LmHeadParams lmp{(uint32_t)w_lm_head.row_bytes, lm_B, VOCAB_SIZE, LM_PARTS};
                [enc setBytes:&lmp length:sizeof(lmp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(LM_PARTS, (NSUInteger)((lm_B + 7) / 8), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                int nparts = LM_PARTS;
                [enc setComputePipelineState:pso("k_lm_head_argmax_stage2")];
                [enc setBuffer:b_lm_part_v offset:0 atIndex:0];
                [enc setBuffer:b_lm_part_i offset:0 atIndex:1];
                [enc setBuffer:b_out_ids   offset:0 atIndex:2];
                [enc setBytes:&nparts length:sizeof(nparts) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(lm_B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc endEncoding];
            commit_and_wait(cb);
        }
    }

    // ========================================================================
    // DFlash2 Context Commit & Draft Block (1 single CommandBuffer!)
    // ========================================================================
    void encode_dflash2_commit_ctx(id<MTLComputeCommandEncoder> enc, int n_tok, size_t taps_off_tok, int base_pos) {
        if (!has_dflash || n_tok <= 0) return;
        encode_matmul(enc, df_fc, b_df_taps, taps_off_tok * 10240 * 2, b_df_ctx_h, 0, n_tok, false);
        [enc setComputePipelineState:pso("k_df_plain_rmsnorm")];
        [enc setBuffer:b_df_ctx_h offset:0 atIndex:0];
        [enc setBuffer:df_hnorm.buf offset:df_hnorm.offset atIndex:1];
        [enc setBuffer:b_df_ctx_h offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_tok, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            MSlice kv_m = df_layers[l].qkv.slice_rows(2048, 512);
            encode_matmul(enc, kv_m, b_df_ctx_h, 0, b_df_ctx_kv, 0, n_tok, false);
            [enc setComputePipelineState:pso("k_df_store_ctx_kv")];
            [enc setBuffer:b_df_ctx_kv offset:0 atIndex:0];
            [enc setBuffer:df_layers[l].k_norm.buf offset:df_layers[l].k_norm.offset atIndex:1];
            [enc setBuffer:rope_inv_df offset:0 atIndex:2];
            [enc setBuffer:b_df_k_cache[l] offset:0 atIndex:3];
            [enc setBuffer:b_df_v_cache[l] offset:0 atIndex:4];
            [enc setBytes:&base_pos length:sizeof(base_pos) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_tok, 2, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void dflash2_draft(int64_t anchor_tok, int ctx_len, int64_t out_block[8]) {
        @autoreleasepool {
            int64_t blk_in[8];
            blk_in[0] = anchor_tok;
            for (int i = 1; i < 8; ++i) blk_in[i] = DF_MASK_TOKEN_ID;
            embed_store.lookup_batch(blk_in, 8, reinterpret_cast<uint16_t*>(b_df_x.contents));

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:pso("k_df_plain_rmsnorm")];
            [enc setBuffer:b_df_x offset:0 atIndex:0];
            [enc setBuffer:df_layers[0].in_norm.buf offset:df_layers[0].in_norm.offset atIndex:1];
            [enc setBuffer:b_df_xn offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                const auto& dl = df_layers[l];
                encode_matmul(enc, dl.aconv_proj, b_df_xn, 0, b_df_coeffs, 0, 8, false);
                int side0 = 0, side1 = 1;
                [enc setComputePipelineState:pso("k_df_grouped_conv")];
                [enc setBuffer:b_df_xn offset:0 atIndex:0];
                [enc setBuffer:b_df_coeffs offset:0 atIndex:1];
                [enc setBuffer:dl.aconv_base.buf offset:dl.aconv_base.offset atIndex:2];
                [enc setBuffer:b_df_c1 offset:0 atIndex:3];
                [enc setBytes:&side0 length:sizeof(side0) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_matmul(enc, dl.qkv, b_df_c1, 0, b_df_qkv, 0, 8, false);
                [enc setComputePipelineState:pso("k_df_attn")];
                [enc setBuffer:b_df_qkv offset:0 atIndex:0];
                [enc setBuffer:dl.q_norm.buf offset:dl.q_norm.offset atIndex:1];
                [enc setBuffer:dl.k_norm.buf offset:dl.k_norm.offset atIndex:2];
                [enc setBuffer:rope_inv_df offset:0 atIndex:3];
                [enc setBuffer:b_df_k_cache[l] offset:0 atIndex:4];
                [enc setBuffer:b_df_v_cache[l] offset:0 atIndex:5];
                [enc setBuffer:b_df_attn offset:0 atIndex:6];
                [enc setBytes:&ctx_len length:sizeof(ctx_len) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(8, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                encode_matmul(enc, dl.o, b_df_attn, 0, b_df_o, 0, 8, false);

                [enc setComputePipelineState:pso("k_df_grouped_conv")];
                [enc setBuffer:b_df_o offset:0 atIndex:0];
                [enc setBuffer:b_df_coeffs offset:0 atIndex:1];
                [enc setBuffer:dl.aconv_base.buf offset:dl.aconv_base.offset atIndex:2];
                [enc setBuffer:b_df_c1 offset:0 atIndex:3];
                [enc setBytes:&side1 length:sizeof(side1) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso("k_df_add_rmsnorm")];
                [enc setBuffer:b_df_c1 offset:0 atIndex:0];
                [enc setBuffer:b_df_x  offset:0 atIndex:1];
                [enc setBuffer:dl.post_norm.buf offset:dl.post_norm.offset atIndex:2];
                [enc setBuffer:b_df_xn offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_matmul(enc, dl.mconv_proj, b_df_xn, 0, b_df_coeffs, 0, 8, false);
                [enc setComputePipelineState:pso("k_df_grouped_conv")];
                [enc setBuffer:b_df_xn offset:0 atIndex:0];
                [enc setBuffer:b_df_coeffs offset:0 atIndex:1];
                [enc setBuffer:dl.mconv_base.buf offset:dl.mconv_base.offset atIndex:2];
                [enc setBuffer:b_df_c1 offset:0 atIndex:3];
                [enc setBytes:&side0 length:sizeof(side0) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_matmul(enc, dl.gu, b_df_c1, 0, b_df_gu, 0, 8, false);
                [enc setComputePipelineState:pso("k_df_swiglu_6144")];
                [enc setBuffer:b_df_gu  offset:0 atIndex:0];
                [enc setBuffer:b_df_act offset:0 atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(24, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_matmul(enc, dl.dn, b_df_act, 0, b_df_dn, 0, 8, false);

                [enc setComputePipelineState:pso("k_df_grouped_conv")];
                [enc setBuffer:b_df_dn offset:0 atIndex:0];
                [enc setBuffer:b_df_coeffs offset:0 atIndex:1];
                [enc setBuffer:dl.mconv_base.buf offset:dl.mconv_base.offset atIndex:2];
                [enc setBuffer:b_df_c1 offset:0 atIndex:3];
                [enc setBytes:&side1 length:sizeof(side1) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                const MSlice& next_n = (l + 1 < DF_NUM_LAYERS) ? df_layers[l + 1].in_norm : df_norm;
                [enc setComputePipelineState:pso("k_df_add_rmsnorm")];
                [enc setBuffer:b_df_c1 offset:0 atIndex:0];
                [enc setBuffer:b_df_x  offset:0 atIndex:1];
                [enc setBuffer:next_n.buf offset:next_n.offset atIndex:2];
                [enc setBuffer:b_df_xn offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // Top-16 LM-Head on slots 1..7 + h_proj!
            const char* lm_suf = gtype_suffix(w_lm_head.gtype);
            [enc setComputePipelineState:pso(std::string("df_lm_sgmma_") + lm_suf)];
            [enc setBuffer:w_lm_head.buf offset:w_lm_head.offset atIndex:0];
            [enc setBuffer:b_df_xn offset:(size_t)HIDDEN_SIZE * 2 atIndex:1];
            [enc setBuffer:b_df_part_v offset:0 atIndex:2];
            [enc setBuffer:b_df_part_i offset:0 atIndex:3];
            LmHeadParams lmp{(uint32_t)w_lm_head.row_bytes, 7, df_vocab_limit, DF_TOPK_BLOCKS};
            [enc setBytes:&lmp length:sizeof(lmp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(DF_TOPK_BLOCKS, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso("k_df_lmhead_topk16_stage2")];
            [enc setBuffer:b_df_part_v offset:0 atIndex:0];
            [enc setBuffer:b_df_part_i offset:0 atIndex:1];
            [enc setBuffer:b_df_top16_v offset:0 atIndex:2];
            [enc setBuffer:b_df_top16_i offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(7, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            encode_matmul(enc, df_sel_hproj, b_df_xn, (size_t)HIDDEN_SIZE * 2, b_df_hproj, 0, 7, false);

            [enc endEncoding];
            commit_and_wait(cb);

            // Greedy candidate selector walk on CPU (<0.05 ms, saves 242 MiB wired RAM on 16 GB Macs!)
            df_cb_store.run_selector_greedy(
                anchor_tok,
                reinterpret_cast<const int64_t*>(b_df_top16_i.contents),
                reinterpret_cast<const float*>(b_df_top16_v.contents),
                reinterpret_cast<const uint16_t*>(b_df_hproj.contents),
                out_block
            );
        }
    }

    // Commit exactly n_acc verified tokens in ONE single CommandBuffer!
    void commit_verify_state(const int64_t* draft_blk, int n_acc, int base_pos) {
        @autoreleasepool {
            ple_store.commit_tokens(draft_blk, n_acc);

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            for (int gi = 0; gi < 30; ++gi) {
                int l = gi + gi / 3;
                [enc setComputePipelineState:pso("k_gdn_recurrence")];
                [enc setBuffer:b_gdn_qkvz_save[gi] offset:0 atIndex:0];
                [enc setBuffer:b_gdn_ba_save[gi] offset:0 atIndex:1];
                [enc setBuffer:layers[l].gdn_neg_A.buf offset:layers[l].gdn_neg_A.offset atIndex:2];
                [enc setBuffer:layers[l].gdn_dt_bias.buf offset:layers[l].gdn_dt_bias.offset atIndex:3];
                [enc setBuffer:b_gdn_state[gi] offset:0 atIndex:4];
                [enc setBuffer:b_gdn_core offset:0 atIndex:5];
                GdnRecParams grp{n_acc, 1, 0};
                [enc setBytes:&grp length:sizeof(grp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(32, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso("k_gdn_conv_commit_one")];
                [enc setBuffer:b_gdn_conv_state[gi] offset:0 atIndex:0];
                [enc setBuffer:b_gdn_preconv[gi] offset:0 atIndex:1];
                [enc setBytes:&n_acc length:sizeof(n_acc) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc setComputePipelineState:pso("k_ple_dilated_conv_add")];
            [enc setBuffer:b_hyper offset:0 atIndex:0];
            [enc setBuffer:b_ple_gv offset:0 atIndex:1];
            [enc setBuffer:b_ple_gvn offset:0 atIndex:2];
            [enc setBuffer:w_ple_conv.buf offset:w_ple_conv.offset atIndex:3];
            [enc setBuffer:b_ple_conv_state offset:0 atIndex:4];
            PleConvParams pcp{n_acc, n_acc, 0};
            [enc setBytes:&pcp length:sizeof(pcp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (int qi = 0; qi < NUM_QSA_LAYERS; ++qi) {
                [enc setComputePipelineState:pso("k_qsa_idx_tail_commit")];
                [enc setBuffer:b_idx_tail[qi] offset:0 atIndex:0];
                [enc setBuffer:b_idx_raw_save[qi] offset:0 atIndex:1];
                IdxTailParams itp{128, 0, base_pos, n_acc};
                [enc setBytes:&itp length:sizeof(itp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            if (has_dflash) {
                encode_dflash2_commit_ctx(enc, n_acc, 0, base_pos);
            }

            [enc endEncoding];
            commit_and_wait(cb);
        }
    }

    // ========================================================================
    // High-Level Prefill & Generation Loops (nospec, dflash2, hybrid!)
    // ========================================================================
    int64_t prefill(const std::vector<int64_t>& ids) {
        int N = (int)ids.size();
        // Resume from the deepest checkpoint whose tokens are a prefix of this prompt, or start from zero. The GPU is
        // idle here (the previous request's last command buffer was waited for), so the cache may memcpy.
        // A hit restores the GDN, PLE, index-tail and drafter state as they were after exactly start_pos tokens; the
        // KV rows and index groups below start_pos are already in place (or were just copied back). Since start_pos
        // is a multiple of pf_chunk, the loop below runs the same chunks with the same kernels as a cold read.
        const auto resume = prefix_cache.begin_request(ids, pc_kv_view);
        const int start_pos = resume.start_pos;
        if (resume.slot >= 0) {
            cur_pos = start_pos;
            df_ctx_len = start_pos;
        } else {
            reset_state();
        }
        if (log_prefix_cache && prefix_cache.enabled) {
            std::fprintf(stderr, "[PrefixCache] %s n=%d resume_at=%d kv_restored=%d kv_bytes_used=%zu\n",
                         (resume.slot >= 0) ? "HIT" : "MISS", N, start_pos,
                         resume.kv_restored ? 1 : 0, prefix_cache.bytes_used);
        }
        // Checkpoint on the last boundary this loop reaches anyway (a multiple of pf_chunk strictly below N).
        const int ckpt_target = prefix_cache.checkpoint_target(N);
        // The drafter's ring holds the last DF_SLIDING_WIN positions. Without the cache only those below the end of
        // this prompt are written. A checkpoint keeps the ring too, for a later prompt of another length, so with the
        // cache the ring is filled from one window below the checkpoint: every commit below the checkpoint is then a
        // whole chunk whatever N is (pf_chunk divides DF_SLIDING_WIN, checked in init_prefix_cache), the ring a
        // checkpoint holds depends on its position alone, and a resumed read leaves the ring that a cold read of the
        // same prompt leaves. At most one chunk more of drafter rows is written than without the cache.
        const int df_win_start = std::max(0, (prefix_cache.enabled ? ckpt_target : N) - DF_SLIDING_WIN);
        for (int p = start_pos; p < N; p += pf_chunk) {
            int B = std::min(pf_chunk, N - p);
            bool is_last = (p + B == N);
            bool sparse  = (p + B > 2051);
            forward_target(ids.data() + p, B, false, sparse, p, is_last);
            if (has_dflash && p + B > df_win_start) {
                @autoreleasepool {
                    int skip = std::max({0, df_win_start - p, B - DF_SLIDING_WIN}); // a chunk commits its last window at most
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_dflash2_commit_ctx(enc, B - skip, (size_t)skip, p + skip);
                    [enc endEncoding];
                    commit_and_wait(cb);
                    df_ctx_len = p + B;
                }
            }
            cur_pos = p + B;
            if (cur_pos == ckpt_target && cur_pos > start_pos) {
                prefix_cache.save_checkpoint(cur_pos, ids.data());
            }
        }
        prefix_cache.set_live(ids);
        return reinterpret_cast<const int64_t*>(b_out_ids.contents)[0];
    }

    std::vector<int64_t> generate_nospec(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, double& pf_sec, double& dec_sec,
        bool stream_tokens = false
    ) {
        double t0 = now_sec();
        int64_t tok = prefill(prompt_ids);
        pf_sec = now_sec() - t0;

        std::vector<int64_t> out;
        out.reserve(max_new);
        auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
        out.push_back(tok);
        if (stream_tokens) { std::printf("T %lld\n", (long long)tok); std::fflush(stdout); }
        if (is_stop(tok) || max_new <= 1) { dec_sec = 1e-9; return out; }

        double td0 = now_sec();
        while ((int)out.size() < max_new && cur_pos + 1 < max_seq) {
            bool sparse = (cur_pos + 1 > 2051);
            forward_target(&tok, 1, false, sparse, cur_pos, true);
            prefix_cache.push_live(tok); // the token just fed now has its KV row at cur_pos
            tok = reinterpret_cast<const int64_t*>(b_out_ids.contents)[0];
            cur_pos += 1;
            out.push_back(tok);
            if (stream_tokens) { std::printf("T %lld\n", (long long)tok); std::fflush(stdout); }
            if (is_stop(tok)) break;
        }
        dec_sec = now_sec() - td0;
        return out;
    }

    std::vector<int64_t> generate_spec(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, bool use_prompt_lookup,
        double& pf_sec, double& dec_sec, double& avg_accept,
        bool stream_tokens = false
    ) {
        double t0 = now_sec();
        int64_t anchor = prefill(prompt_ids);
        pf_sec = now_sec() - t0;

        std::vector<int64_t> hist = prompt_ids;
        std::vector<int64_t> out;
        out.reserve(max_new);
        auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
        out.push_back(anchor);
        hist.push_back(anchor);
        if (stream_tokens) { std::printf("T %lld\n", (long long)anchor); std::fflush(stdout); }
        if (is_stop(anchor) || max_new <= 1) { dec_sec = 1e-9; avg_accept = 1.0; return out; }

        SamLookup sam;
        if (use_prompt_lookup) {
            for (int64_t t : hist) sam.extend(t);
        }

        double td0 = now_sec();
        int steps = 0, total_acc = 0;
        int pl_win = 16;
        int64_t draft_blk[128], verify_ids[128];

        while ((int)out.size() < max_new && cur_pos + 8 < max_seq) {
            int T = 8;
            bool got_lookup = false;
            if (use_prompt_lookup && hist.size() >= 4) {
                uint32_t match_len = 0;
                uint32_t ep = sam.find(hist, &match_len);
                if (ep != SamLookup::NONE) {
                    int avail = (int)hist.size() - (int)ep;
                    if (avail >= 4 && (match_len >= 4 || (match_len >= 3 && avail >= 8))) {
                        int rem_new = max_new - (int)out.size();
                        if (match_len >= 8 && avail >= 32)       pl_win = std::max(pl_win, std::min(64, max_verify_T));
                        else if (match_len >= 5 && avail >= 16)  pl_win = std::max(pl_win, std::min(32, max_verify_T));
                        int cap_win = std::min(pl_win, max_verify_T);
                        if      (cap_win >= 64 && avail >= 24 && rem_new >= 24 && cur_pos + 64 < max_seq) T = 64;
                        else if (cap_win >= 32 && avail >= 12 && rem_new >= 12 && cur_pos + 32 < max_seq) T = 32;
                        else if (cap_win >= 16 && avail >= 6  && rem_new >= 6  && cur_pos + 16 < max_seq) T = 16;
                        else T = 8;
                        draft_blk[0] = anchor;
                        for (int k = 1; k < T; ++k) {
                            int idx = (int)ep + (k - 1);
                            draft_blk[k] = (idx < (int)hist.size()) ? hist[idx] : hist.back();
                        }
                        got_lookup = true;
                    }
                }
            }

            if (!got_lookup) {
                if (!has_dflash) break;
                T = 8;
                dflash2_draft(anchor, df_ctx_len, draft_blk);
            }

            bool sparse = (cur_pos + T > 2051);
            forward_target(draft_blk, T, true, sparse, cur_pos, true);
            std::memcpy(verify_ids, b_out_ids.contents, (size_t)T * sizeof(int64_t));

            int n_acc = 1;
            for (int k = 0; k < T - 1; ++k) {
                if (verify_ids[k] == draft_blk[k + 1]) n_acc++;
                else break;
            }
            if (got_lookup) {
                if (n_acc == T)         pl_win = std::min(max_verify_T, pl_win * 2);
                else if (n_acc * 2 < T) pl_win = std::max(8, pl_win / 2);
            } else {
                pl_win = 16;
            }

            commit_verify_state(draft_blk, n_acc, cur_pos);
            // Only the accepted tokens are part of the live sequence; rows the verify pass wrote above them are scratch.
            for (int k = 0; k < n_acc; ++k) prefix_cache.push_live(draft_blk[k]);
            cur_pos += n_acc;
            if (has_dflash) df_ctx_len = cur_pos;
            steps++;
            total_acc += n_acc;

            bool stopped = false;
            size_t prev_sz = out.size();
            for (int k = 0; k < n_acc && (int)out.size() < max_new; ++k) {
                int64_t tok = verify_ids[k];
                out.push_back(tok);
                hist.push_back(tok);
                if (use_prompt_lookup) sam.extend(tok);
                if (is_stop(tok)) { stopped = true; break; }
            }
            if (stream_tokens && out.size() > prev_sz) {
                std::printf("T ");
                for (size_t k = prev_sz; k < out.size(); ++k)
                    std::printf("%s%lld", (k > prev_sz) ? "," : "", (long long)out[k]);
                std::printf("\n");
                std::fflush(stdout);
            }
            if (stopped) break;
            anchor = verify_ids[n_acc - 1];
        }
        dec_sec = now_sec() - td0;
        avg_accept = (steps > 0) ? ((double)total_acc / steps) : 1.0;
        return out;
    }

    void profile_step_latency() {
        int64_t dummy[16];
        for (int i = 0; i < 16; ++i) dummy[i] = 100 + i;
        auto bench = [&](const char* name, auto fn, int iters) {
            for (int i = 0; i < 2; ++i) fn();
            accum_gpu_sec = 0.0; accum_gpu_cbs = 0;
            double t0 = now_sec();
            for (int i = 0; i < iters; ++i) fn();
            double wall_ms = (now_sec() - t0) * 1000.0 / iters;
            double gpu_ms  = (accum_gpu_sec * 1000.0) / iters;
            std::printf("  [PROFILE] %-22s: wall=%.2f ms | gpu=%.2f ms (%.1f tok/s eq)\n",
                        name, wall_ms, gpu_ms, 1000.0 / wall_ms);
        };
        bench("T=1 dense",      [&]() { forward_target(dummy, 1, false, false, 64, true); }, 10);
        bench("T=8 verify",     [&]() { forward_target(dummy, 8, true,  false, 64, true); }, 6);
        if (has_dflash) {
            int64_t outb[8];
            bench("DFlash2 draft",  [&]() { dflash2_draft(100, 64, outb); }, 10);
            bench("commit(acc=5)",  [&]() { commit_verify_state(dummy, 5, 64); }, 10);
        }
        // Micro-kernel roofline breakdown (ms + effective GB/s!)
        auto bench_gpu = [&](const char* name, double bytes_mb, auto encode_fn, int iters) {
            @autoreleasepool {
                for (int w = 0; w < 2; ++w) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (int k = 0; k < 4; ++k) encode_fn(enc);
                    [enc endEncoding];
                    commit_and_wait(cb);
                }
                accum_gpu_sec = 0.0;
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int i = 0; i < iters; ++i) encode_fn(enc);
                [enc endEncoding];
                commit_and_wait(cb);
                double ms = (accum_gpu_sec * 1000.0) / iters;
                double gbps = (bytes_mb > 0 && ms > 0) ? (bytes_mb / ms) : 0.0;
                std::printf("  [MICRO]   %-24s: gpu=%.3f ms (%.1f GB/s)\n", name, ms, gbps);
            }
        };
        const char* pso_chk[] = {
            "lm_sgmma_q6_k", "df_lm_sgmma_q6_k", "sgmma_q4_0_b8_bf16",
            "sgmma_q4_k_b8_bf16", "sgmma_sk_q6_k_bf16", "sgmma_sk_q8_0_f32",
            "moe_gu_sgmma_iq2_xxs", "moe_gu_sgmma_iq3_s", "moe_dn_sgmma_iq3_s"
        };
        for (const char* pn : pso_chk) {
            id<MTLComputePipelineState> st = pso(pn);
            std::printf("  [PSO]     %-24s: maxT=%4lu tgMem=%5lu B simd=%lu\n",
                        pn, (unsigned long)st.maxTotalThreadsPerThreadgroup,
                        (unsigned long)st.staticThreadgroupMemoryLength,
                        (unsigned long)st.threadExecutionWidth);
        }
        bench_gpu("lm_head B=1 (sgMMA)", w_lm_head.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso(std::string("lm_sgmma_") + gtype_suffix(w_lm_head.gtype))];
            [enc setBuffer:w_lm_head.buf offset:w_lm_head.offset atIndex:0];
            [enc setBuffer:b_mixed offset:0 atIndex:1];
            [enc setBuffer:b_lm_part_v offset:0 atIndex:2];
            [enc setBuffer:b_lm_part_i offset:0 atIndex:3];
            LmHeadParams lmp{(uint32_t)w_lm_head.row_bytes, 1, VOCAB_SIZE, LM_PARTS};
            [enc setBytes:&lmp length:sizeof(lmp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(LM_PARTS, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }, 10);
        bench_gpu("lm_head B=8 (sgMMA)", w_lm_head.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso(std::string("lm_sgmma_") + gtype_suffix(w_lm_head.gtype))];
            [enc setBuffer:w_lm_head.buf offset:w_lm_head.offset atIndex:0];
            [enc setBuffer:b_mixed offset:0 atIndex:1];
            [enc setBuffer:b_lm_part_v offset:0 atIndex:2];
            [enc setBuffer:b_lm_part_i offset:0 atIndex:3];
            LmHeadParams lmp{(uint32_t)w_lm_head.row_bytes, 8, VOCAB_SIZE, LM_PARTS};
            [enc setBytes:&lmp length:sizeof(lmp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(LM_PARTS, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }, 10);
        if (has_dflash) {
            bench_gpu("df_lm1 B=7 (sgMMA)", w_lm_head.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pso(std::string("df_lm_sgmma_") + gtype_suffix(w_lm_head.gtype))];
                [enc setBuffer:w_lm_head.buf offset:w_lm_head.offset atIndex:0];
                [enc setBuffer:b_df_xn offset:(size_t)HIDDEN_SIZE * 2 atIndex:1];
                [enc setBuffer:b_df_part_v offset:0 atIndex:2];
                [enc setBuffer:b_df_part_i offset:0 atIndex:3];
                LmHeadParams lmp{(uint32_t)w_lm_head.row_bytes, 7, df_vocab_limit, DF_TOPK_BLOCKS};
                [enc setBytes:&lmp length:sizeof(lmp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(DF_TOPK_BLOCKS, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }, 10);
            bench_gpu("df_gu B=8 (sgMMA)", df_layers[0].gu.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
                encode_matmul(enc, df_layers[0].gu, b_df_c1, 0, b_df_gu, 0, 8, false);
            }, 20);
        }
        // Also measure L0 MoE routed T=1 (8 experts via 7.5 KB sgMMA!)
        bench_gpu("L0 moe_gu T=1 (sgMMA)", (8.0 * layers[0].dn_off) / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            MoeParams mp{layers[0].gu_row_bytes, layers[0].dn_row_bytes, layers[0].up_off, layers[0].dn_off};
            int is_t1 = 1;
            [enc setComputePipelineState:pso(std::string("moe_gu_sgmma_") + gtype_suffix(layers[0].gu_type))];
            [enc setBuffer:layers[0].exp_locs offset:0 atIndex:0];
            [enc setBuffer:exp_slabs[0] offset:0 atIndex:1];
            [enc setBuffer:exp_slabs[1] offset:0 atIndex:2];
            [enc setBuffer:exp_slabs[2] offset:0 atIndex:3];
            [enc setBuffer:exp_stage    offset:0 atIndex:4];
            [enc setBuffer:b_topk_ids   offset:0 atIndex:5];
            [enc setBuffer:b_n_act      offset:0 atIndex:6];
            [enc setBuffer:b_exp_off    offset:0 atIndex:7];
            [enc setBuffer:b_sorted_tok offset:0 atIndex:8];
            [enc setBuffer:b_mixed      offset:0 atIndex:9];
            [enc setBuffer:b_moe_inter  offset:0 atIndex:10];
            [enc setBytes:&mp length:sizeof(mp) atIndex:11];
            [enc setBytes:&is_t1 length:sizeof(is_t1) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(8, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }, 20);
        bench_gpu("L0 moe_dn T=1 (sgMMA)", (8.0 * (layers[0].blob_bytes - layers[0].dn_off)) / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            MoeParams mp{layers[0].gu_row_bytes, layers[0].dn_row_bytes, layers[0].up_off, layers[0].dn_off};
            int is_t1 = 1;
            [enc setComputePipelineState:pso(std::string("moe_dn_sgmma_") + gtype_suffix(layers[0].dn_type))];
            [enc setBuffer:layers[0].exp_locs offset:0 atIndex:0];
            [enc setBuffer:exp_slabs[0] offset:0 atIndex:1];
            [enc setBuffer:exp_slabs[1] offset:0 atIndex:2];
            [enc setBuffer:exp_slabs[2] offset:0 atIndex:3];
            [enc setBuffer:exp_stage    offset:0 atIndex:4];
            [enc setBuffer:b_topk_ids   offset:0 atIndex:5];
            [enc setBuffer:b_n_act      offset:0 atIndex:6];
            [enc setBuffer:b_exp_off    offset:0 atIndex:7];
            [enc setBuffer:b_sorted_tok offset:0 atIndex:8];
            [enc setBuffer:b_sorted_slot offset:0 atIndex:9];
            [enc setBuffer:b_topk_w     offset:0 atIndex:10];
            [enc setBuffer:b_moe_inter  offset:0 atIndex:11];
            [enc setBuffer:b_moe_part8  offset:0 atIndex:12];
            [enc setBytes:&mp length:sizeof(mp) atIndex:13];
            [enc setBytes:&is_t1 length:sizeof(is_t1) atIndex:14];
            [enc dispatchThreadgroups:MTLSizeMake(8, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }, 20);
        bench_gpu("L0 gdn_qkvz B=1", layers[0].gdn_qkvz.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            encode_matmul(enc, layers[0].gdn_qkvz, b_mixed, 0, b_gdn_qkvz, 0, 1, false);
        }, 20);
        bench_gpu("L0 gdn_qkvz B=8", layers[0].gdn_qkvz.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            encode_matmul(enc, layers[0].gdn_qkvz, b_mixed, 0, b_gdn_qkvz, 0, 8, false);
        }, 20);
        bench_gpu("L0 gdn_out B=1", layers[0].gdn_out.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            encode_matmul(enc, layers[0].gdn_out, b_gdn_core, 0, b_block_out, 0, 1, false);
        }, 20);
        bench_gpu("L0 gdn_out B=8", layers[0].gdn_out.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            encode_matmul(enc, layers[0].gdn_out, b_gdn_core, 0, b_block_out, 0, 8, false);
        }, 20);
        bench_gpu("L0 ahc_down B=1 (Q8_0)", layers[0].ahc_down_inj.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            encode_matmul(enc, layers[0].ahc_down_inj, b_normed, 0, b_hc_down_inj_f32, 0, 1, true);
        }, 20);
        bench_gpu("L0 ahc_up B=1 (Q8_0)", layers[0].ahc_up.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            encode_matmul(enc, layers[0].ahc_up, b_hc_down, 0, b_hc_up, 0, 1, false);
        }, 20);
        bench_gpu("L20 moe_gu T=1 (IQ3_S)", (8.0 * layers[20].dn_off) / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            MoeParams mp{layers[20].gu_row_bytes, layers[20].dn_row_bytes, layers[20].up_off, layers[20].dn_off};
            int is_t1 = 1;
            [enc setComputePipelineState:pso(std::string("moe_gu_sgmma_") + gtype_suffix(layers[20].gu_type))];
            [enc setBuffer:layers[20].exp_locs offset:0 atIndex:0];
            [enc setBuffer:exp_slabs[0] offset:0 atIndex:1];
            [enc setBuffer:exp_slabs[1] offset:0 atIndex:2];
            [enc setBuffer:exp_slabs[2] offset:0 atIndex:3];
            [enc setBuffer:exp_stage    offset:0 atIndex:4];
            [enc setBuffer:b_topk_ids   offset:0 atIndex:5];
            [enc setBuffer:b_n_act      offset:0 atIndex:6];
            [enc setBuffer:b_exp_off    offset:0 atIndex:7];
            [enc setBuffer:b_sorted_tok offset:0 atIndex:8];
            [enc setBuffer:b_mixed      offset:0 atIndex:9];
            [enc setBuffer:b_moe_inter  offset:0 atIndex:10];
            [enc setBytes:&mp length:sizeof(mp) atIndex:11];
            [enc setBytes:&is_t1 length:sizeof(is_t1) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(8, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }, 20);
        bench_gpu("L0 gdn_rec B=8", 16.0, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso("k_gdn_recurrence")];
            [enc setBuffer:b_gdn_qkvz offset:0 atIndex:0];
            [enc setBuffer:b_gdn_ba_f32 offset:0 atIndex:1];
            [enc setBuffer:layers[0].gdn_neg_A.buf offset:layers[0].gdn_neg_A.offset atIndex:2];
            [enc setBuffer:layers[0].gdn_dt_bias.buf offset:layers[0].gdn_dt_bias.offset atIndex:3];
            [enc setBuffer:b_gdn_state[0] offset:0 atIndex:4];
            [enc setBuffer:b_gdn_core offset:0 atIndex:5];
            GdnRecParams grp{8, 0, 1};
            [enc setBytes:&grp length:sizeof(grp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(32, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }, 20);
        bench_gpu("L0 gdn_rec B=64", 16.0, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso("k_gdn_recurrence")];
            [enc setBuffer:b_gdn_qkvz offset:0 atIndex:0];
            [enc setBuffer:b_gdn_ba_f32 offset:0 atIndex:1];
            [enc setBuffer:layers[0].gdn_neg_A.buf offset:layers[0].gdn_neg_A.offset atIndex:2];
            [enc setBuffer:layers[0].gdn_dt_bias.buf offset:layers[0].gdn_dt_bias.offset atIndex:3];
            [enc setBuffer:b_gdn_state[0] offset:0 atIndex:4];
            [enc setBuffer:b_gdn_core offset:0 atIndex:5];
            GdnRecParams grp{64, 0, 1};
            [enc setBytes:&grp length:sizeof(grp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(32, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }, 10);
        bench_gpu("L0 gdn_qkvz B=64", layers[0].gdn_qkvz.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            encode_matmul(enc, layers[0].gdn_qkvz, b_mixed, 0, b_gdn_qkvz, 0, 64, false);
        }, 10);
        bench_gpu("L0 gdn_out B=64", layers[0].gdn_out.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            encode_matmul(enc, layers[0].gdn_out, b_gdn_core, 0, b_block_out, 0, 64, false);
        }, 10);
        reset_state();
        std::fflush(stdout);
    }

    void print_nvme_stats(double total_sec) {
        uint64_t ple_b = ple_store.stat_ssd_bytes.load();
        uint64_t emb_b = embed_store.stat_ssd_bytes.load();
        uint64_t cb_b  = df_cb_store.stat_ssd_bytes.load();
        uint64_t exp_b = cold_cache.stat_ssd_bytes;
        uint64_t tot_b = ple_b + emb_b + cb_b + exp_b;
        uint64_t ple_tot = ple_store.stat_hits.load() + ple_store.stat_misses.load();
        uint64_t exp_tot = cold_cache.stat_static_hits + cold_cache.stat_lru_hits + cold_cache.stat_ssd_misses;
        double phys_gib = 0.0;
        {
            task_vm_info_data_t tvi{};
            mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
            if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&tvi, &cnt) == KERN_SUCCESS) {
                phys_gib = tvi.phys_footprint / 1073741824.0;
            }
        }
        std::printf("[NVMe] SSD read total=%.1f MiB (%.1f MB/s) | PLE=%.1f MiB (hit=%.1f%%) | embed=%.1f MiB | df_cb=%.1f MiB | cold_exp=%.1f MiB (static=%llu, lru=%llu, ssd=%llu, ram_hit=%.2f%%) | phys_footprint=%.2f GiB\n",
                    tot_b / 1048576.0, (total_sec > 0.0) ? (tot_b / 1e6 / total_sec) : 0.0,
                    ple_b / 1048576.0, ple_tot ? (100.0 * ple_store.stat_hits.load() / ple_tot) : 100.0,
                    emb_b / 1048576.0, cb_b / 1048576.0, exp_b / 1048576.0,
                    (unsigned long long)cold_cache.stat_static_hits,
                    (unsigned long long)cold_cache.stat_lru_hits,
                    (unsigned long long)cold_cache.stat_ssd_misses,
                    exp_tot ? (100.0 * (cold_cache.stat_static_hits + cold_cache.stat_lru_hits) / exp_tot) : 100.0,
                    phys_gib);
    }
};

static std::vector<int64_t> parse_i64_csv(const std::string& s) {
    std::vector<int64_t> v;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) v.push_back(std::stoll(item));
    }
    return v;
}

int main(int argc, char** argv) {
    std::string model_path   = "./models_hf/iq3_xxs/qwen4_iq.q4iq";
    std::string ple_path     = "./models_hf/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf";
    std::string dflash_path  = "";
    std::string cvec_path    = "";
    std::string exp_prof     = "./profiles/expert_profile_q4ep.bin";
    std::string dump_prof    = "";
    std::string mode         = "both";
    std::string ids_str      = "151644,872,198,9707,151645,198,151644,77091,198";
    std::string ids_list_str = "";
    std::string ids_file     = "";
    std::string stop_str     = "248046,248044";
    int max_seq = 16384, max_new = 128, kv_mode = -1, reserve_mb = 1024, force_vram = 0, df_vocab = 98304, cold_lru_slots = 0;
    float cvec_scale = 1.0f;
    bool profile_step = false;
    bool serve_stdin = false;
    int prefix_cache_slots = Qwen4MetalEngine::PREFIX_CACHE_DEFAULT_SLOTS;
    bool prefix_cache_slots_given = false;
    double prefix_cache_ram_gib = 0.0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (a == "--model")           model_path   = next();
        else if (a == "--ple-gguf")        ple_path     = next();
        else if (a == "--dflash")          dflash_path  = next();
        else if (a == "--df-vocab")        df_vocab     = std::stoi(next());
        else if (a == "--cvec")            cvec_path    = next();
        else if (a == "--cvec-scale")      cvec_scale   = std::stof(next());
        else if (a == "--expert-profile")  exp_prof     = next();
        else if (a == "--dump-expert-profile") dump_prof = next();
        else if (a == "--profile-step")    profile_step = true;
        else if (a == "--no-wy")           { /* accepted for CLI parity */ }
        else if (a == "--serve-stdin")     serve_stdin  = true;
        else if (a == "--mode")            mode         = next();
        else if (a == "--ids")             ids_str      = next();
        else if (a == "--ids-list")        ids_list_str = next();
        else if (a == "--ids-file" || a == "--prompts-file") ids_file = next();
        else if (a == "--quiet")           { /* accepted for eval_accuracy.py */ }
        else if (a == "--stop-ids")        stop_str     = next();
        else if (a == "--max-seq")         max_seq      = std::stoi(next());
        else if (a == "--max-new")         max_new      = std::stoi(next());
        else if (a == "--vram-reserve-mb") reserve_mb   = std::stoi(next());
        else if (a == "--force-vram-mb")   force_vram   = std::stoi(next());
        else if (a == "--cold-lru-slots")  cold_lru_slots = std::stoi(next());
        else if (a == "--prefix-cache-slots") { prefix_cache_slots = std::stoi(next()); prefix_cache_slots_given = true; }
        else if (a == "--no-prefix-cache") { prefix_cache_slots = 0; prefix_cache_slots_given = true; }
        else if (a == "--prefix-cache-ram-gib") prefix_cache_ram_gib = std::stod(next());
        else if (a == "--kv") {
            std::string km = next();
            if      (km == "bf16") kv_mode = 0;
            else if (km == "int8") kv_mode = 1;
            else if (km == "int4") kv_mode = 2;
            else                   kv_mode = -1;
        }
    }

    Qwen4MetalEngine eng;
    eng.df_vocab_limit = df_vocab;
    eng.cold_lru_slots_opt = cold_lru_slots;
    // 4 slots for one conversation; with a KV budget each conversation uses about
    // two slots (the checkpoint it resumed from and the deeper one it leaves), so the default doubles.
    if (!(prefix_cache_ram_gib > 0.0)) prefix_cache_ram_gib = 0.0; // negative or NaN = off
    if (!prefix_cache_slots_given && prefix_cache_ram_gib > 0.0) prefix_cache_slots = Qwen4MetalEngine::PREFIX_CACHE_SLOTS_WITH_BUDGET;
    eng.prefix_cache_slots = prefix_cache_slots;
    eng.prefix_cache_kv_budget_bytes = (size_t)(prefix_cache_ram_gib * Qwen4MetalEngine::BYTES_PER_GIB);
    eng.init(model_path, ple_path, dflash_path, cvec_path, exp_prof, max_seq, kv_mode, reserve_mb, force_vram, cvec_scale);
    if (!dump_prof.empty()) eng.enable_expert_profiler();
    if (profile_step) eng.profile_step_latency();

    auto stop_ids = parse_i64_csv(stop_str);

    if (serve_stdin) {
        std::vector<int64_t> w_ids = {9707, 1879};
        double wp = 0.0, wd = 0.0, wa = 1.0;
        eng.generate_nospec(w_ids, 4, stop_ids, wp, wd, false);
        if (eng.has_dflash) eng.generate_spec(w_ids, 8, stop_ids, true, wp, wd, wa, false);
        std::printf("READY\n");
        std::fflush(stdout);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line == "QUIT") break;
            std::istringstream iss(line);
            std::string cmd, req_mode, req_stops_str, req_ids_str;
            int req_max_new = 512;
            if (!(iss >> cmd >> req_mode >> req_max_new >> req_stops_str >> req_ids_str) || cmd != "GEN") {
                std::printf("ERR bad_request\n");
                std::fflush(stdout);
                continue;
            }
            auto req_prompt = parse_i64_csv(req_ids_str);
            if (req_prompt.empty()) {
                std::printf("ERR empty_prompt\n");
                std::fflush(stdout);
                continue;
            }
            int avail = eng.max_seq - (int)req_prompt.size() - 16;
            if (avail < 1) {
                std::printf("ERR prompt_too_long %zu %d\n", req_prompt.size(), eng.max_seq);
                std::fflush(stdout);
                continue;
            }
            if (req_max_new < 1) req_max_new = 1;
            if (req_max_new > avail) req_max_new = avail;
            auto req_stops = (req_stops_str == "-") ? stop_ids : parse_i64_csv(req_stops_str);
            double pf_s = 1e-9, dec_s = 1e-9, avg_acc = 1.0;
            std::vector<int64_t> out;
            if (req_mode == "nospec" || !eng.has_dflash) {
                out = eng.generate_nospec(req_prompt, req_max_new, req_stops, pf_s, dec_s, true);
            } else {
                bool use_pl = (req_mode == "hybrid");
                out = eng.generate_spec(req_prompt, req_max_new, req_stops, use_pl, pf_s, dec_s, avg_acc, true);
            }
            double pf_tps = (pf_s > 0.0) ? ((double)req_prompt.size() / pf_s) : 0.0;
            double dec_tps = (out.size() > 1 && dec_s > 0.0) ? ((double)(out.size() - 1) / dec_s) : 0.0;
            std::printf("DONE %zu %.1f %.1f %.3f\n", out.size(), pf_tps, dec_tps, avg_acc);
            std::fflush(stdout);
        }
        eng.flush_binary_archive();
        eng.prefix_cache.print_stats(stderr);
        return 0;
    }

    std::vector<std::vector<int64_t>> prompts;
    if (!ids_file.empty()) {
        std::ifstream ifs(ids_file);
        if (!ifs) { std::fprintf(stderr, "Cannot open ids-file %s\n", ids_file.c_str()); return 1; }
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty()) prompts.push_back(parse_i64_csv(line));
        }
    } else if (!ids_list_str.empty()) {
        std::stringstream ss(ids_list_str);
        std::string item;
        while (std::getline(ss, item, ';')) {
            if (!item.empty()) prompts.push_back(parse_i64_csv(item));
        }
    } else {
        prompts.push_back(parse_i64_csv(ids_str));
    }

    double run_t0 = now_sec();
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto& pr = prompts[pi];
        std::printf("=== PROMPT_IDX %zu (%zu tokens) ===\n", pi, pr.size());
        std::vector<int64_t> ns_out, df_out;
        if (mode == "nospec" || mode == "both" || mode == "hybrid-both") {
            double pf_s = 0, dec_s = 0;
            ns_out = eng.generate_nospec(pr, max_new, stop_ids, pf_s, dec_s);
            double dec_tps = (ns_out.size() > 1) ? ((ns_out.size() - 1) / dec_s) : 0.0;
            std::printf("[NOSPEC]  %zu tokens | %.1f tok/s | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                        ns_out.size(), dec_tps, pr.size() / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, ns_out.size()); ++k) std::printf(" %lld", (long long)ns_out[k]);
            std::printf("\nALL_NOSPEC_IDS:");
            for (size_t k = 0; k < ns_out.size(); ++k) std::printf("%s%lld", k ? "," : "", (long long)ns_out[k]);
            std::printf("\n");
        }
        if ((mode == "dflash2" || mode == "hybrid" || mode == "both" || mode == "hybrid-both") && eng.has_dflash) {
            double pf_s = 0, dec_s = 0, avg_acc = 1.0;
            bool use_pl = (mode == "hybrid" || mode == "hybrid-both");
            df_out = eng.generate_spec(pr, max_new, stop_ids, use_pl, pf_s, dec_s, avg_acc);
            double dec_tps = (df_out.size() > 1) ? ((df_out.size() - 1) / dec_s) : 0.0;
            std::printf("[%s] %zu tokens | %.1f tok/s | avg_accept=%.3f | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                        use_pl ? "HYBRID" : "DFLASH2", df_out.size(), dec_tps, avg_acc, pr.size() / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, df_out.size()); ++k) std::printf(" %lld", (long long)df_out[k]);
            std::printf("\nALL_DFLASH2_IDS:");
            for (size_t k = 0; k < df_out.size(); ++k) std::printf("%s%lld", k ? "," : "", (long long)df_out[k]);
            std::printf("\n");
        }
        if ((mode == "both" || mode == "hybrid-both") && !ns_out.empty() && !df_out.empty()) {
            size_t n = std::min(ns_out.size(), df_out.size());
            size_t match = 0;
            while (match < n && ns_out[match] == df_out[match]) match++;
            std::printf("[PARITY]  %zu/%zu exact match (%s)\n", match, n,
                        (match == n && ns_out.size() == df_out.size()) ? "0-DIFF PASS" : "DIFF");
        }
        std::fflush(stdout);
    }
    eng.flush_binary_archive();
    eng.print_nvme_stats(now_sec() - run_t0);
    if (!dump_prof.empty()) eng.dump_expert_profile(dump_prof);
    eng.prefix_cache.print_stats(stderr);
    return 0;
}
