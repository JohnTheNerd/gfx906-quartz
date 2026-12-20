// NemoChonk (Mistral 5 Nano 95B-A7B) TP2/TP3/TP4 bring-up & inference engine.
#pragma once

#include "nc_hparams.h"
#include "nc_kernels.h"
#include "nc_cycle.h"
#include "nc_decode_graph.h"
#include "nc_mtp.h"
#include "kernels/pf_gemm.h"

namespace nc {
static __global__ void __launch_bounds__(256) k_nc_pf_quant_relu_sqr(
        const float * __restrict__ y, int K, int8_t * Ag, float * sag, int Mp) {
    const int m = blockIdx.x;
    for (int k = threadIdx.x; k < K; k += 256) {
        const float v = nc_relu_sqr_clamp16(y[(size_t) m * K + k]);
        pf_quant_unit(v, k, m, Mp, Ag, sag, threadIdx.x & 31);
    }
}

// Fused GDP output gate*SiLU + per-head RMSNorm(v=64) + pf_quant directly into (Ag, sag)!
static __global__ void __launch_bounds__(64) k_nc_gdp_out_norm_pf_q8(
        const float * __restrict__ out,
        const float * __restrict__ gate,
        const float * __restrict__ ssm_norm,
        int h_loc, float eps, int m,
        int8_t * __restrict__ Ag, float * __restrict__ sag, int Mp) {
    const int row = blockIdx.y;
    const int h = blockIdx.x;
    const int lane = threadIdx.x; // 0..63
    if (row >= m || h >= h_loc) return;
    const int k = h * 64 + lane;
    const int idx = row * (h_loc * 64) + k;
    const float v = out[idx] * nc_silu(gate[idx]);
    const float ss = nc_wsum64(v * v);
    const float inv = rsqrtf(ss / 64.0f + eps);
    const float y = v * inv * ssm_norm[k];
    pf_quant_unit(y, k, row, Mp, Ag, sag, lane & 31);
}
} // namespace nc

#include "core/devices.h"
#include "core/link.h"
#include "core/nc.h"
#if QZ_NC == 3
#include "nc_tp3.h"
#include "nc_tp3_index.h"
#endif
#include "loader.h"
#include "mem.h"

#include <rocblas/rocblas.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace nc {

struct nc_error {};

#define NC_CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "nemochonk: %s failed: %s (%s:%d)\n", #x, hipGetErrorString(e_), __FILE__, __LINE__); throw nc_error{}; } } while (0)

struct nc_w {
    const void * v = nullptr;   // BF16 / F32 / MXFP4 vals
    const void * s = nullptr;   // MXFP4 E8M0 scales (nullptr for BF16/F32)
    enum ggml_type type = GGML_TYPE_BF16;
    int K = 0, N = 0;           // ne0, ne1
};

struct nc_layer {
    bool is_recr = false;
    bool has_ffn = false;
    bool is_moe  = false;
    bool is_mtp  = false;

    const float * attn_norm = nullptr;
    const float * hc_attn_read = nullptr, * hc_attn_write = nullptr, * hc_attn_mix = nullptr;

    // MTP-only
    nc_w nextn_eh_proj;
    const float * nextn_enorm = nullptr, * nextn_hnorm = nullptr, * nextn_shared_head_norm = nullptr;

    // Attention or GDP mixer
    nc_w wq, wk, wv, wo, wg;
    // GDP-only
    const float * ssm_conv1d = nullptr, * ssm_a = nullptr, * ssm_dt_b = nullptr, * ssm_norm = nullptr;
    nc_w ssm_alpha, ssm_beta;
    __half * w_qkvgab = nullptr; // packed [wq, wk, wv, wg, alpha, beta] padded to 64 rows for 1-call prefill rocBLAS!
    int n_qkvgab = 0;
    __half * w_att_qkv = nullptr; // packed [wq, wk, wv, idx_k, idx_proj] for 1-call attention prefill rocBLAS!
    int n_att_qkv = 0;
    __half * w_rtr_lat = nullptr; // packed [ffn_gate_inp_f16, ffn_latent_down] for 1-call MoE router+lat_dn prefill!
    int n_rtr_lat = 0;
    // Load-time Q8_0 trunk shadows for 2x decode HBM2 BW (~1.25 GB/card, <5 ms GPU quant!)
    int8_t * w_qkvgab_qv = nullptr, * wo_qv = nullptr;
    __half * w_qkvgab_qs = nullptr, * wo_qs = nullptr;
    int8_t * wq_qv = nullptr, * wk_qv = nullptr, * wv_qv = nullptr, * ik_qv = nullptr;
    __half * wq_qs = nullptr, * wk_qs = nullptr, * wv_qs = nullptr, * ik_qs = nullptr;
    int8_t * ffn_up_qv = nullptr, * ffn_dn_qv = nullptr;
    __half * ffn_up_qs = nullptr, * ffn_dn_qs = nullptr;
    int8_t * lat_dn_qv = nullptr, * lat_up_qv = nullptr, * sh_up_qv = nullptr, * sh_dn_qv = nullptr, * rtr_qv = nullptr;
    __half * lat_dn_qs = nullptr, * lat_up_qs = nullptr, * sh_up_qs = nullptr, * sh_dn_qs = nullptr, * rtr_qs = nullptr;
    int8_t * w_rtr_lat_qv = nullptr, * idx_q_b_qv = nullptr;
    __half * w_rtr_lat_qs = nullptr, * idx_q_b_qs = nullptr;
    int8_t * eh_proj_qv = nullptr;
    __half * eh_proj_qs = nullptr;
    // Attention DSA indexer
    const float * idx_q_norm = nullptr, * idx_q_norm_b = nullptr;
    const float * idx_k_norm = nullptr, * idx_k_norm_b = nullptr;
    nc_w idx_q_b, idx_k, idx_proj;

    // FFN
    const float * ffn_norm = nullptr;
    const float * hc_ffn_read = nullptr, * hc_ffn_write = nullptr, * hc_ffn_mix = nullptr;
    const float * hc_moe_read = nullptr;
    // Dense FFN
    nc_w ffn_up, ffn_down;
    // Latent MoE
    const float * ffn_pre_exp_norm = nullptr, * ffn_exp_probs_b = nullptr, * ffn_routed_norm = nullptr;
    nc_w ffn_gate_inp, ffn_latent_down, ffn_latent_up;
    __half * ffn_gate_inp_f16 = nullptr; // FP16 shadow for fast prefill router GEMM!
    nc_w ffn_up_exps, ffn_down_exps;
    nc_w ffn_up_shexp, ffn_down_shexp;
};

// A logical position stays local to its sequence. Consecutive physical
// pages form a single rocBLAS range for the sparse index projection.
struct nc_sequence {
    struct range { int start, base, rows; };
    int slot = 0, pos = 0;
    std::vector<range> spans;
    int *map[QZ_NC_MAX] = {};
};

struct nc_card {
    int dev = 0;
    hipStream_t st = nullptr;
    qz_loader L;

    nc_w tok_embd, output;
    int8_t * out_qv = nullptr;
    __half * out_qs = nullptr;
    const float * output_norm = nullptr;
    const float * hc_head_read = nullptr;
    std::vector<nc_layer> ly;

    // Caches
    std::vector<__half *> kc, vc, ikc;       // per-layer KV + indexer K cache (only for !is_recr)
    std::vector<int8_t *> ikc_q8;            // per-layer Q8 indexer K cache [capacity][128] for sdot4 decode
    std::vector<float *>  ikc_qs;            // per-layer Q8 indexer K scale [capacity]
    std::vector<int8_t *> kc_q8, vc_q8;      // per-layer Q8 KV cache [capacity][256] for sdot4 sparse attention
    std::vector<float *>  kc_qs, vc_qs;      // per-layer Q8 KV scale [capacity]
    std::vector<float *> conv_hist, ssm_st;  // per-layer GDP conv_hist + state (pointers into recr_slab)
    float * recr_slab = nullptr;             // contiguous slab [n_recr * (ssm_st + conv_hist)] for 1-DMA prefix cache
    size_t  recr_slab_bytes = 0;
    std::vector<float *> snap_ch, snap_st;   // (NC_MTP_MAX_T-1) GDP rollback snapshots per GDP layer
    float ** ssm_st_ptrs_d = nullptr, ** snap_st_ptrs_d = nullptr;
    float ** conv_hist_ptrs_d = nullptr, ** snap_ch_ptrs_d = nullptr;
    int n_recr_layers = 0;

    // Scratch buffers (sized for max chunk M_MAX)
    int32_t * toks_d = nullptr;
    int32_t * irow_d = nullptr;
    float * streams = nullptr;     // [M_MAX * 3 * D]
    float * cur = nullptr;         // [M_MAX * D]
    float * shortcut = nullptr;    // [M_MAX * D]
    float * upd = nullptr;         // [M_MAX * D]
    float * peer_buf = nullptr;    // [M_MAX * D] (for P2P All-Reduce)

    // Mixer scratch
    float * q_buf = nullptr, * k_buf = nullptr, * v_buf = nullptr, * g_buf = nullptr;
    float * conv_out = nullptr, * ssm_g = nullptr, * ssm_b = nullptr, * attn_out = nullptr;
    __half2 * wy_WQT = nullptr, * wy_Kt = nullptr;
    float * wy_U = nullptr, * wy_M = nullptr, * wy_ec = nullptr;
    float * idx_q = nullptr, * idx_k = nullptr, * idx_w = nullptr, * idx_tmp = nullptr;
    float * dsa_scores = nullptr;
    int32_t * dsa_sel = nullptr;

    // MoE / FFN scratch
    float * router_lg = nullptr;
    int32_t * exp_ids = nullptr;
    float * exp_wts = nullptr;
    int32_t * exp_off = nullptr, * grp_tok = nullptr, * grp_ek = nullptr;
    int4 * moe_tiles = nullptr;
    float * grp_wt = nullptr;
    float * latent = nullptr, * routed = nullptr, * routed_peer = nullptr;
    float * moe_mid = nullptr, * ffn_mid = nullptr;
    int8_t * aq = nullptr;
    float * as = nullptr;
    int8_t * aq_cur = nullptr, * aq_sh = nullptr, * aq_sh_mid = nullptr, * aq_eh = nullptr;
    float  * as_cur = nullptr, * as_sh = nullptr, * as_sh_mid = nullptr, * as_eh = nullptr;
    float  * mtp_h = nullptr, * mtp_x = nullptr; // [NC_MTP_MAX_T * D], [D]

    // Head / logits
    float * logits = nullptr;
    float * argmax_v = nullptr;
    int32_t * argmax_i = nullptr;

    // Pinned host staging + device metadata for zero-stall async H2D/D2H & HIP Graph replay
    int32_t * toks_h = nullptr;    // [M_MAX] pinned
    int32_t * irow_h = nullptr;    // [M_MAX] pinned
    int32_t * meta_h = nullptr;    // [3] pinned: {tok, p0, ar_base}
    int32_t * meta_d = nullptr;    // [3] device: {tok, p0, ar_base}
    float * argmax_vh = nullptr;   // [1] pinned
    int32_t * argmax_ih = nullptr; // [1] pinned
    hipGraphExec_t dec_exec = nullptr;
    hipGraphExec_t mtp_exec = nullptr;
    hipGraphExec_t mtp_exec_sparse = nullptr;
    hipGraphExec_t ver_exec[NC_MTP_MAX_T + 1] = {};
    hipGraphExec_t ver_exec_sparse[NC_MTP_MAX_T + 1] = {};

    // 2-hop P2P All-Reduce buffers (double-buffered by seq & 1)
    uint16_t * ar_in[2][2] = {};
    uint32_t * ar_flag[2][2] = {};
    // Hardware SDMA Q4_0 prefill All-Reduce buffers (4-slot ring by seq & 3, 4 hops for RS+AG!)
    uint8_t * sdma_out = nullptr;
    uint8_t * sdma_in[4][4] = {};
    hipEvent_t ev_ar[4][4] = {};
    hipStream_t st_ar = nullptr;
    hipEvent_t ev_r_ready = nullptr, ev_r_done = nullptr;
    hipEvent_t ev_mb_ready[2] = {}, ev_mb_done[2] = {};

    // Persistent megakernel & rocBLAS prefill state
    rocblas_handle rb = nullptr;
    uint16_t * a_bf16 = nullptr;
    __half * w_f16 = nullptr;
    __half * c_f16 = nullptr;
    int8_t * pf_Ag = nullptr;
    float  * pf_sag = nullptr;
    nc_cy_layer * cy_ly_d = nullptr;
    nc_cy_args * cy_args_d = nullptr;
    uint32_t * bar_cnt = nullptr;
    uint64_t * prof_cy_d = nullptr;
    nc_cy_args cy_args = {};
};

struct nc_engine {
    static constexpr int TP = QZ_NC;
    // M_MAX bounds one mix/FFN pass. With host overlap, only the residual
    // streams and token metadata span both microbatches.
#if QZ_NC == 3
    int M_MAX = 512;
    int chunk_rows = 512;
    bool overlap = false;
#else
    static constexpr int M_MAX = TP == 4 ? 4096 : 512;
    static constexpr int chunk_rows = M_MAX;
#endif

    struct shard { int start, size; };
    // Split whole heads or expert tiles, assigning the remainder to the first cards.
    static shard split(int width, int card, int tile = 1) {
        const int units = width / tile, base = units / TP, extra = units % TP;
        return { (card * base + std::min(card, extra)) * tile, (base + (card < extra)) * tile };
    }
    static constexpr int expert_tile = TP == 3 ? 64 : 32;

    hparams hp;
    nc_card C[TP];
    int capacity = 0;
    int fp_kv_rows = 0; // physical prefix of the target pool, rounded to whole pages
    bool draft_index_q8 = false;
    // rocBLAS rounds each index column to 64 rows. Include that padding in
    // the score and dot-product strips even for a non-aligned context limit.
    size_t index_stride() const { return (size_t(capacity) + 63) & ~size_t(63); }
    size_t index_scratch() const {
        const size_t limit = fp_kv_rows ? 33554432 : 134217728; // 128 or 512 MiB
        return std::max(4 * index_stride(), std::min(768 * index_stride(), limit));
    }
    int nvl = 0;       // vocab rows per card
    int h_att_loc = 0; // maximum local Q heads (uniform in TP4 graph paths)
    int h_ssm_loc = 0; // GDP head groups per card
    int pos_cur = 0;   // current sequence length in cache
    uint32_t ar_seq = 0;
    int prof_left = 0;
    int pf_prof_left = 0;
    bool ready = false;
    bool load_mtp = (TP == 4);
    bool router_f32 = false;
    static constexpr int max_streams = TP == 3 ? 5 : 1;
    static constexpr int result_rows = TP == 3 ? max_streams : NC_MTP_MAX_T;
    nc_sequence *seq = nullptr;
    size_t state_offset(const nc_card &K, const nc_sequence *lane) const {
        return lane ? lane->slot * (K.recr_slab_bytes / sizeof(float)) : 0;
    }
    float *hidden(const nc_card &K, const nc_sequence *lane) const {
        return K.mtp_h + (lane ? lane->slot * NC_MTP_MAX_T * hp.n_embd : 0);
    }

    void on(int c) const { NC_CHECK(hipSetDevice(C[c].dev)); }

#if QZ_NC == 3
    nc_host_exchange * exchange = nullptr;
    nc_host_exchange * exchange_host = nullptr;
    uint32_t round = 0;
    nc_relay *relay = nullptr;
    float4 *inbox[2] = {};
    uint32_t relay_round = 0;
    bool fast_decode = true;
    bool parallel_topk = false;
    bool packed_verify = true;
    bool packed_group = true;
    bool decode_moe = false;
    bool batch_sample = false;
    int bulk_max = 512 * 3072;
    int transfer_bits = 32;
    int bank = 0;
    int prefill_bits() const {
        const int bits = qz_env_int("QZ_NC_TRANSFER_BITS", 32);
        return bits == 8 || bits == 16 ? bits : 32;
    }
    float * bulk = nullptr;
    float * bulk_host = nullptr;

    void init_decode() {
        bulk_max = M_MAX * 3072;
        if (qz_link == QZ_LINK_HOST) {
            void * staging = nullptr;
            NC_CHECK(qz_xalloc(&staging, TP * bulk_max * sizeof(float), 0, "nc bulk"));
            bulk = static_cast<float *>(staging);
            bulk_host = static_cast<float *>(qz_mem_host_of(staging));
        }
        fast_decode = qz_env_int("QZ_NC_FAST_DECODE", 1) != 0;
        decode_moe = fast_decode && qz_env_int("QZ_NC_DECODE_MOE", 0);
        batch_sample = qz_env_int("QZ_NC_BATCH_SAMPLE", 0) != 0;
        parallel_topk = qz_env_int("QZ_NC_PARALLEL_TOPK", 1) != 0;
        if (!fast_decode || qz_link != QZ_LINK_HOST || !qz_env_int("QZ_NC_HOST_SUM", 1)) return;
        void * ptr = nullptr;
        if (qz_xalloc(&ptr, sizeof(nc_host_exchange), 0, "nc decode") != hipSuccess) {
            fprintf(stderr, "nemochonk: shared mailbox unavailable, using staged copies\n");
            return;
        }
        exchange = static_cast<nc_host_exchange *>(ptr);
        exchange_host = static_cast<nc_host_exchange *>(qz_mem_host_of(ptr));
        const char *mode = qz_env_str("QZ_NC_RELAY");
        if (!mode || !strcmp(mode, "0")) return;
        const bool hybrid = !strcmp(mode, "hybrid");
        if (!hybrid && strcmp(mode, "host")) {
            fprintf(stderr, "nemochonk: QZ_NC_RELAY expects 0, host or hybrid\n");
            throw nc_error{};
        }
        if (hybrid && !qz_dev_peer(C[0].dev, C[1].dev)) {
            fprintf(stderr, "nemochonk: hybrid needs peer access between the first two ranks, using host relay\n");
        } else if (hybrid) {
            for (int c : {0, 1}) {
                on(c);
                hipError_t status = hipDeviceEnablePeerAccess(C[1-c].dev, 0);
                if (status == hipErrorPeerAccessAlreadyEnabled) (void) hipGetLastError();
                else NC_CHECK(status);
                NC_CHECK(qz_dmalloc_uncached(&inbox[c], nc_relay::blocks * 256 * sizeof(float4), "nc relay"));
            }
        }
        NC_CHECK(qz_xalloc(&ptr, sizeof(nc_relay), 0, "nc relay"));
        relay = static_cast<nc_relay *>(ptr);
        fprintf(stderr, "nemochonk: TP3 FP32 relay=%s\n", inbox[0] ? "hybrid" : "host");
    }

    void check_exchange() {
        if (exchange_host && exchange_host->failed) {
            fprintf(stderr, "nemochonk: TP3 reduction timed out, disabling fast exchange\n");
            exchange_host = nullptr;
            (void) qz_xfree(exchange);
            exchange = nullptr;
            throw nc_error{};
        }
    }
#endif

    ~nc_engine() {
        for (int c = 0; c < TP; ++c) {
            if (hipSetDevice(C[c].dev) != hipSuccess) continue;
            (void) hipDeviceSynchronize();
            auto & K = C[c];
#if QZ_NC == 3
            if (c < 2 && inbox[c]) (void) qz_dfree(inbox[c]);
#endif
            for (auto & t : K.L.ts) {
                if (t.shared) continue;
                if (t.host) { if (t.vals) (void) qz_host_free(t.vals); if (t.scal) (void) qz_host_free(t.scal); }
                else        { if (t.vals) (void) qz_dfree(t.vals);     if (t.scal) (void) qz_dfree(t.scal); }
                t.vals = t.scal = nullptr;
            }
            for (auto & l : K.ly) {
                if (l.w_qkvgab) (void) qz_dfree(l.w_qkvgab);
                if (l.w_att_qkv) (void) qz_dfree(l.w_att_qkv);
                if (l.w_rtr_lat) (void) qz_dfree(l.w_rtr_lat);
                if (l.ffn_gate_inp_f16) (void) qz_dfree(l.ffn_gate_inp_f16);
                void * q8p[] = { l.w_qkvgab_qv, l.w_qkvgab_qs, l.wo_qv, l.wo_qs,
                                 l.wq_qv, l.wq_qs, l.wk_qv, l.wk_qs, l.wv_qv, l.wv_qs, l.ik_qv, l.ik_qs,
                                 l.ffn_up_qv, l.ffn_up_qs, l.ffn_dn_qv, l.ffn_dn_qs,
                                 l.lat_dn_qv, l.lat_dn_qs, l.lat_up_qv, l.lat_up_qs,
                                 l.sh_up_qv, l.sh_up_qs, l.sh_dn_qv, l.sh_dn_qs, l.rtr_qv, l.rtr_qs,
                                 l.w_rtr_lat_qv, l.w_rtr_lat_qs, l.idx_q_b_qv, l.idx_q_b_qs,
                                 l.eh_proj_qv, l.eh_proj_qs };
                for (void * p : q8p) if (p) (void) qz_dfree(p);
            }
            if (K.out_qv) (void) qz_dfree(K.out_qv);
            if (K.out_qs) (void) qz_dfree(K.out_qs);
            for (auto * p : K.kc) if (p) (void) qz_dfree(p);
            for (auto * p : K.vc) if (p) (void) qz_dfree(p);
            for (auto * p : K.ikc) if (p) (void) qz_dfree(p);
            for (auto * p : K.ikc_q8) if (p) (void) qz_dfree(p);
            for (auto * p : K.ikc_qs) if (p) (void) qz_dfree(p);
            for (auto * p : K.kc_q8) if (p) (void) qz_dfree(p);
            for (auto * p : K.kc_qs) if (p) (void) qz_dfree(p);
            for (auto * p : K.vc_q8) if (p) (void) qz_dfree(p);
            for (auto * p : K.vc_qs) if (p) (void) qz_dfree(p);
            if (K.recr_slab) (void) qz_dfree(K.recr_slab);
            for (auto * p : K.snap_ch) if (p) (void) qz_dfree(p);
            for (auto * p : K.snap_st) if (p) (void) qz_dfree(p);
            void * bufs[] = {
                K.toks_d, K.irow_d, K.meta_d, K.streams, K.cur, K.shortcut, K.upd, K.peer_buf,
                K.q_buf, K.k_buf, K.v_buf, K.g_buf, K.conv_out, K.ssm_g, K.ssm_b, K.attn_out,
                K.wy_WQT, K.wy_Kt, K.wy_U, K.wy_M, K.wy_ec,
                K.idx_q, K.idx_k, K.idx_w, K.idx_tmp, K.dsa_scores, K.dsa_sel,
                K.router_lg, K.exp_ids, K.exp_wts, K.exp_off, K.grp_tok, K.grp_ek, K.grp_wt, K.moe_tiles,
                K.latent, K.routed, K.routed_peer,
                K.moe_mid, K.ffn_mid, K.aq, K.as,
                K.aq_cur, K.as_cur, K.aq_sh, K.as_sh, K.aq_sh_mid, K.as_sh_mid, K.aq_eh, K.as_eh, K.mtp_h, K.mtp_x,
                K.ssm_st_ptrs_d, K.snap_st_ptrs_d, K.conv_hist_ptrs_d, K.snap_ch_ptrs_d,
                K.logits, K.argmax_v, K.argmax_i,
                K.a_bf16, K.w_f16, K.c_f16, K.pf_Ag, K.pf_sag, K.cy_ly_d, K.cy_args_d, K.bar_cnt, K.prof_cy_d
            };
            for (void * p : bufs) if (p) (void) qz_dfree(p);
            if (K.rb) (void) rocblas_destroy_handle(K.rb);
            if (K.dec_exec) (void) hipGraphExecDestroy(K.dec_exec);
            if (K.mtp_exec) (void) hipGraphExecDestroy(K.mtp_exec);
            if (K.mtp_exec_sparse) (void) hipGraphExecDestroy(K.mtp_exec_sparse);
            for (int t = 0; t <= NC_MTP_MAX_T; ++t) {
                if (K.ver_exec[t]) (void) hipGraphExecDestroy(K.ver_exec[t]);
                if (K.ver_exec_sparse[t]) (void) hipGraphExecDestroy(K.ver_exec_sparse[t]);
            }
            if (K.toks_h)    (void) hipHostFree(K.toks_h);
            if (K.irow_h)    (void) hipHostFree(K.irow_h);
            if (K.meta_h)    (void) hipHostFree(K.meta_h);
            if (K.argmax_vh) (void) hipHostFree(K.argmax_vh);
            if (K.argmax_ih) (void) hipHostFree(K.argmax_ih);
            if (K.sdma_out) (void) qz_dfree(K.sdma_out);
            for (int h = 0; h < 2; ++h) {
                for (int s = 0; s < 2; ++s) {
                    if (K.ar_in[h][s]) (void) qz_dfree(K.ar_in[h][s]);
                    if (K.ar_flag[h][s]) (void) qz_dfree(K.ar_flag[h][s]);
                }
            }
            for (int h = 0; h < 4; ++h) {
                for (int s = 0; s < 4; ++s) {
                    if (K.ev_ar[h][s]) (void) hipEventDestroy(K.ev_ar[h][s]);
                    if (K.sdma_in[h][s]) (void) qz_dfree(K.sdma_in[h][s]);
                }
            }
            if (K.ev_r_ready) (void) hipEventDestroy(K.ev_r_ready);
            if (K.ev_r_done)  (void) hipEventDestroy(K.ev_r_done);
            for (int b = 0; b < 2; ++b) {
                if (K.ev_mb_ready[b]) (void) hipEventDestroy(K.ev_mb_ready[b]);
                if (K.ev_mb_done[b])  (void) hipEventDestroy(K.ev_mb_done[b]);
            }
            if (K.st_ar)      (void) hipStreamDestroy(K.st_ar);
            if (K.st) (void) hipStreamDestroy(K.st);
        }
#if QZ_NC == 3
        if (relay) (void) qz_xfree(relay);
        if (exchange) (void) qz_xfree(exchange);
        if (bulk) (void) qz_xfree(bulk);
#endif
    }

    static bool parse_blk(const char * name, int & il, std::string & suffix) {
        if (strncmp(name, "blk.", 4) != 0) return false;
        char * end = nullptr;
        long v = strtol(name + 4, &end, 10);
        if (!end || *end != '.') return false;
        il = (int) v;
        suffix = end + 1;
        return true;
    }

    bool init(const char * path, int max_ctx) {
        qz_gguf g;
        if (!g.open(path)) return false;
        if (!hp.load(g)) return false;

        if (hp.moe_latent < 32 || hp.n_head < TP || (TP != 3 && hp.n_head % TP != 0) || hp.ssm_n_group % TP != 0 || hp.moe_latent % TP != 0 ||
            hp.moe_latent % 32 != 0 || hp.moe_latent > 768 || hp.n_embd > 3072 || (hp.n_embd & 31) != 0 || hp.head_dim != 256 || hp.idx_n_head != 4 ||
            hp.idx_head_dim != 128 || hp.ssm_d_state != 128 || hp.ssm_d_conv != 4 ||
            hp.ssm_d_inner != 64 * hp.ssm_n_group || hp.n_expert > 512 || hp.n_expert_used > 10) {
            fprintf(stderr, "nemochonk: unsupported dimensions for TP=%d (n_head=%d hd=%d ssm_g=%d latent=%d exp_used=%d)\n",
                    TP, hp.n_head, hp.head_dim, hp.ssm_n_group, hp.moe_latent, hp.n_expert_used);
            return false;
        }
        for (int il = 0; il < hp.n_layer_all; ++il) {
            if ((hp.n_ff[il] % TP) != 0 || hp.n_ff_exp[il] % (TP == 3 ? expert_tile : TP * expert_tile) != 0 ||
                (hp.n_ff_exp[il] && hp.n_ff_exp[il] < TP * expert_tile)) {
                fprintf(stderr, "nemochonk: layer %d unsupported FFN for TP=%d (n_ff=%d n_ff_exp=%d)\n",
                        il, TP, hp.n_ff[il], hp.n_ff_exp[il]);
                return false;
            }
        }
        h_att_loc = split(hp.n_head, 0).size; // largest shard for scratch allocation
        h_ssm_loc = hp.ssm_n_group / TP;
        nvl = (hp.n_vocab + TP - 1) / TP;
        capacity = std::min(max_ctx > 0 ? max_ctx : 32768, hp.n_ctx_train);

        fprintf(stderr, "nemochonk: TP%d | D=%d layers=%d (+%d mtp) head=%d/%d hd=%d ssm_g=%d moe=%dx%d(lat=%d,f=%d) ctx=%d\n",
                TP, hp.n_embd, hp.n_layer, hp.n_nextn, hp.n_head, 1, hp.head_dim,
                hp.ssm_n_group, hp.n_expert, hp.n_expert_used, hp.moe_latent,
                *std::max_element(hp.n_ff_exp.begin(), hp.n_ff_exp.end()), capacity);

        // Initialize per-card streams (high-priority st_ar so Q4 SDMA pack preempts rocBLAS!) and P2P peer access
        for (int c = 0; c < TP; ++c) {
            C[c].dev = qz_dev_of(c);
            on(c);
            int lo_p = 0, hi_p = 0;
            (void) hipDeviceGetStreamPriorityRange(&lo_p, &hi_p);
            NC_CHECK(hipStreamCreateWithFlags(&C[c].st, hipStreamNonBlocking));
            NC_CHECK(hipStreamCreateWithPriority(&C[c].st_ar, hipStreamNonBlocking, hi_p));
            NC_CHECK(hipEventCreateWithFlags(&C[c].ev_r_ready, hipEventDisableTiming));
            NC_CHECK(hipEventCreateWithFlags(&C[c].ev_r_done, hipEventDisableTiming));
            for (int b = 0; b < 2; ++b) {
                NC_CHECK(hipEventCreateWithFlags(&C[c].ev_mb_ready[b], hipEventDisableTiming));
                NC_CHECK(hipEventCreateWithFlags(&C[c].ev_mb_done[b], hipEventDisableTiming));
            }
        }
        if (qz_link == QZ_LINK_P2P) {
            for (int c = 0; c < TP; ++c) {
                on(c);
                for (int p = 0; p < TP; ++p) {
                    if (p == c) continue;
                    hipError_t pe = hipDeviceEnablePeerAccess(C[p].dev, 0);
                    if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) {
                        (void) hipGetLastError();
                    }
                }
            }
        }

        // TP3 uses the native indexed MTP layer with its own KV cache.
        if constexpr (TP == 3) {
#if QZ_NC == 3
            const bool can_overlap = qz_link == QZ_LINK_HOST && qz_env_int("QZ_NC_OVERLAP", 0);
            chunk_rows = std::clamp(qz_env_int("QZ_NC_PREFILL", 512), 512, can_overlap ? 2560 : 2048) / 512 * 512;
            overlap = can_overlap && chunk_rows >= 1024;
            M_MAX = overlap ? chunk_rows / 2 : chunk_rows;
#endif
            const int requested = std::clamp(qz_env_int("QZ_NC_FP16_KV", 0), 0, capacity);
            fp_kv_rows = ((requested + nc_page_size - 1) / nc_page_size) * nc_page_size;
            draft_index_q8 = qz_env_int("QZ_NC_MTP_Q8_INDEX", 1) != 0;
            router_f32 = qz_env_int("QZ_NC_ROUTER_F32", 1) != 0;
            load_mtp = hp.n_nextn == 1 && !hp.is_recr[hp.n_layer] && hp.n_ff_exp[hp.n_layer] > 0 &&
                       qz_env_int("QZ_NC_MTP", 1) > 0;
        }

        // Configure TP slicing for each card
        auto make_slice = [this](const char * name, int card, int64_t ne1, qz_slice & sl) -> bool {
            if (strcmp(name, "output.weight") == 0) {
                sl.rows.resize(nvl);
                for (int i = 0; i < nvl; ++i) {
                    int r = card * nvl + i;
                    sl.rows[i] = r < hp.n_vocab ? r : QZ_SLICE_ZERO;
                }
                return true;
            }
            int il = -1;
            std::string suf;
            if (!parse_blk(name, il, suf) || il < 0 || il >= hp.n_layer_all) return false;
            const bool recr = hp.is_recr[il];
            const int H = hp.ssm_n_group, hl = h_ssm_loc, d = hp.ssm_d_state, v = hp.ssm_d_inner / H;
            if (recr) {
                if (suf == "attn_q.weight") {
                    sl.rows.resize(hl * d);
                    for (int i = 0; i < hl * d; ++i) sl.rows[i] = card * hl * d + i;
                    return true;
                }
                if (suf == "attn_k.weight") {
                    sl.rows.reserve(3 * hl * d);
                    for (int u = 0; u < 3; ++u)
                        for (int i = 0; i < hl * d; ++i) sl.rows.push_back(u * H * d + card * hl * d + i);
                    return true;
                }
                if (suf == "attn_v.weight") {
                    sl.rows.reserve(3 * hl * v);
                    for (int u = 0; u < 3; ++u)
                        for (int i = 0; i < hl * v; ++i) sl.rows.push_back(u * H * v + card * hl * v + i);
                    return true;
                }
                if (suf == "attn_gate.weight") {
                    sl.rows.resize(hl * v);
                    for (int i = 0; i < hl * v; ++i) sl.rows[i] = card * hl * v + i;
                    return true;
                }
                if (suf == "ssm_conv1d.weight") {
                    sl.rows.reserve(hl * d + 3 * hl * d + 3 * hl * v);
                    for (int i = 0; i < hl * d; ++i) sl.rows.push_back(card * hl * d + i);
                    const int off_k = H * d;
                    for (int u = 0; u < 3; ++u)
                        for (int i = 0; i < hl * d; ++i) sl.rows.push_back(off_k + u * H * d + card * hl * d + i);
                    const int off_v = H * d + 3 * H * d;
                    for (int u = 0; u < 3; ++u)
                        for (int i = 0; i < hl * v; ++i) sl.rows.push_back(off_v + u * H * v + card * hl * v + i);
                    return true;
                }
                if (suf == "ssm_alpha.weight") {
                    sl.rows.resize(hl);
                    for (int i = 0; i < hl; ++i) sl.rows[i] = card * hl + i;
                    return true;
                }
                if (suf == "ssm_beta.weight") {
                    sl.rows.reserve(3 * hl);
                    for (int u = 0; u < 3; ++u)
                        for (int i = 0; i < hl; ++i) sl.rows.push_back(u * H + card * hl + i);
                    return true;
                }
                if (suf == "ssm_a.weight" || suf == "ssm_dt.bias") {
                    sl.cols.resize(hl);
                    for (int i = 0; i < hl; ++i) sl.cols[i] = card * hl + i;
                    return true;
                }
                if (suf == "ssm_norm.weight") {
                    sl.cols.resize(hl * v);
                    for (int i = 0; i < hl * v; ++i) sl.cols[i] = card * hl * v + i;
                    return true;
                }
                if (suf == "attn_output.weight") {
                    sl.cols.resize(hl * v);
                    for (int i = 0; i < hl * v; ++i) sl.cols[i] = card * hl * v + i;
                    return true;
                }
            } else {
                if (suf == "attn_q.weight" || suf == "attn_output.weight") {
                    const auto heads = split(hp.n_head, card);
                    auto & map = suf == "attn_q.weight" ? sl.rows : sl.cols;
                    map.resize(heads.size * hp.head_dim);
                    for (int i = 0; i < heads.size * hp.head_dim; ++i) map[i] = heads.start * hp.head_dim + i;
                    return true;
                }
            }
            if (suf == "ffn_up.weight") {
                const int fl = hp.n_ff[il] / TP;
                sl.rows.resize(fl);
                for (int i = 0; i < fl; ++i) sl.rows[i] = card * fl + i;
                return true;
            }
            if (suf == "ffn_down.weight") {
                const int fl = hp.n_ff[il] / TP;
                sl.cols.resize(fl);
                for (int i = 0; i < fl; ++i) sl.cols[i] = card * fl + i;
                return true;
            }
            const auto ff = split(hp.n_ff_exp[il], card, expert_tile);
            if (suf == "ffn_up_shexp.weight" || suf == "ffn_down_shexp.weight") {
                auto & map = suf == "ffn_up_shexp.weight" ? sl.rows : sl.cols;
                map.resize(ff.size);
                for (int i = 0; i < ff.size; ++i) map[i] = ff.start + i;
                return true;
            }
            if (suf == "ffn_latent_up.weight") {
                const int dl = hp.moe_latent / TP;
                sl.cols.resize(dl);
                for (int i = 0; i < dl; ++i) sl.cols[i] = card * dl + i;
                return true;
            }
            if (suf == "ffn_up_exps.weight") {
                const int f = hp.n_ff_exp[il], fl = ff.size;
                sl.rows.reserve((size_t) hp.n_expert * fl);
                for (int e = 0; e < hp.n_expert; ++e)
                    for (int i = 0; i < fl; ++i) sl.rows.push_back(e * f + ff.start + i);
                return true;
            }
            if (suf == "ffn_down_exps.weight") {
                const int nb = ff.size / 32;
                sl.cols.resize(nb);
                for (int i = 0; i < nb; ++i) sl.cols[i] = ff.start / 32 + i;
                return true;
            }
            (void) ne1;
            return false;
        };

        std::vector<qz_load_target> targets;
        for (int c = 0; c < TP; ++c) {
            C[c].L.slice = make_slice;
            if (!load_mtp) {
                C[c].L.skip = [this](const char * name) {
                    int il;
                    std::string suffix;
                    return parse_blk(name, il, suffix) && il >= hp.n_layer;
                };
            }
            targets.push_back({&C[c].L, C[c].dev, c});
        }
        if (!qz_load_weights(path, g, targets)) return false;

        // Row maps for the expert tensors take hundreds of MiB across cards.
        for (auto & card : C)
            for (auto & tensor : card.L.ts) tensor.slice = {};

        // Bind tensors and allocate caches & scratch
        auto get_w = [](const qz_loader & L, const std::string & name, bool req = true) -> nc_w {
            const qz_dev_tensor * t = L.get(name.c_str());
            if (!t) {
                if (req) { fprintf(stderr, "nemochonk: missing tensor %s\n", name.c_str()); throw nc_error{}; }
                return {};
            }
            return {t->vals, t->scal, t->type, (int) t->ne0, (int) t->ne1};
        };
        auto get_f = [](const qz_loader & L, const std::string & name, bool req = true) -> const float * {
            const qz_dev_tensor * t = L.get(name.c_str());
            if (!t) {
                if (req) { fprintf(stderr, "nemochonk: missing tensor %s\n", name.c_str()); throw nc_error{}; }
                return nullptr;
            }
            return (const float *) t->vals;
        };

        int max_ff_loc = 1;
        for (int il = 0; il < hp.n_layer_all; ++il) {
            max_ff_loc = std::max(max_ff_loc, hp.n_ff[il] / TP);
            max_ff_loc = std::max(max_ff_loc, split(hp.n_ff_exp[il], 0, expert_tile).size);
        }

        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            K.tok_embd     = get_w(K.L, "token_embd.weight");
            K.output       = get_w(K.L, "output.weight");
            K.output_norm  = get_f(K.L, "output_norm.weight");
            K.hc_head_read = get_f(K.L, "hc_head_read.weight");
            K.ly.resize(hp.n_layer_all);
            K.kc.resize(hp.n_layer_all, nullptr);
            K.vc.resize(hp.n_layer_all, nullptr);
            K.ikc.resize(hp.n_layer_all, nullptr);
            K.ikc_q8.resize(hp.n_layer_all, nullptr);
            K.ikc_qs.resize(hp.n_layer_all, nullptr);
            K.kc_q8.resize(hp.n_layer_all, nullptr);
            K.kc_qs.resize(hp.n_layer_all, nullptr);
            K.vc_q8.resize(hp.n_layer_all, nullptr);
            K.vc_qs.resize(hp.n_layer_all, nullptr);
            K.conv_hist.resize(hp.n_layer_all, nullptr);
            K.ssm_st.resize(hp.n_layer_all, nullptr);
            K.snap_ch.resize(hp.n_layer_all, nullptr);
            K.snap_st.resize(hp.n_layer_all, nullptr);

            const size_t conv_c_all = (size_t) h_ssm_loc * (128 + 3 * 128 + 3 * 64);
            const size_t st_elems = (size_t) h_ssm_loc * 128 * 64;
            const size_t ch_elems = 3 * conv_c_all;
            int n_recr_cnt = 0;
            for (int il = 0; il < hp.n_layer_all; ++il) if (hp.is_recr[il]) ++n_recr_cnt;
            K.recr_slab_bytes = (size_t) n_recr_cnt * (st_elems + ch_elems) * sizeof(float);
            if (K.recr_slab_bytes > 0) NC_CHECK(qz_dmalloc(&K.recr_slab, max_streams * K.recr_slab_bytes, "nc recr slab"));
            int recr_i = 0;

            for (int il = 0; il < hp.n_layer_all; ++il) {
                if (!load_mtp && il >= hp.n_layer) break;
                auto & l = K.ly[il];
                l.is_recr = hp.is_recr[il];
                l.is_mtp  = (il >= hp.n_layer);
                l.is_moe  = (hp.n_ff_exp[il] > 0);
                l.has_ffn = (hp.n_ff[il] > 0 || hp.n_ff_exp[il] > 0);
                const std::string p = "blk." + std::to_string(il) + ".";

                l.attn_norm = get_f(K.L, p + "attn_norm.weight");
                if (!l.is_mtp) {
                    l.hc_attn_read  = get_f(K.L, p + "hc_attn_read.weight");
                    l.hc_attn_write = get_f(K.L, p + "hc_attn_write.weight");
                    l.hc_attn_mix   = get_f(K.L, p + "hc_attn_mix.weight");
                } else {
                    l.nextn_eh_proj          = get_w(K.L, p + "nextn.eh_proj.weight");
                    l.nextn_enorm            = get_f(K.L, p + "nextn.enorm.weight");
                    l.nextn_hnorm            = get_f(K.L, p + "nextn.hnorm.weight");
                    l.nextn_shared_head_norm = get_f(K.L, p + "nextn.shared_head_norm.weight");
                }

                l.wq = get_w(K.L, p + "attn_q.weight");
                l.wk = get_w(K.L, p + "attn_k.weight");
                l.wv = get_w(K.L, p + "attn_v.weight");
                l.wo = get_w(K.L, p + "attn_output.weight");
                if (l.is_recr) {
                    l.wg         = get_w(K.L, p + "attn_gate.weight");
                    l.ssm_conv1d = get_f(K.L, p + "ssm_conv1d.weight");
                    l.ssm_alpha  = get_w(K.L, p + "ssm_alpha.weight");
                    l.ssm_beta   = get_w(K.L, p + "ssm_beta.weight");
                    l.ssm_a      = get_f(K.L, p + "ssm_a.weight");
                    l.ssm_dt_b   = get_f(K.L, p + "ssm_dt.bias");
                    l.ssm_norm   = get_f(K.L, p + "ssm_norm.weight");
                    const size_t conv_c = (size_t) h_ssm_loc * (128 + 3 * 128 + 3 * 64);
                    K.ssm_st[il]    = K.recr_slab + (size_t) recr_i * (st_elems + ch_elems);
                    K.conv_hist[il] = K.ssm_st[il] + st_elems;
                    ++recr_i;
                    if (load_mtp && il < hp.n_layer) {
                        NC_CHECK(qz_dmalloc(&K.snap_ch[il], (size_t) (NC_MTP_MAX_T - 1) * 3 * conv_c * sizeof(float), "nc snap"));
                        NC_CHECK(qz_dmalloc(&K.snap_st[il], (size_t) (NC_MTP_MAX_T - 1) * h_ssm_loc * 128 * 64 * sizeof(float), "nc snap"));
                    }
                } else {
                    l.idx_q_norm   = get_f(K.L, p + "indexer.q_norm.weight", !l.is_mtp);
                    l.idx_q_norm_b = get_f(K.L, p + "indexer.q_norm.bias",   !l.is_mtp);
                    l.idx_k_norm   = get_f(K.L, p + "indexer.k_norm.weight", !l.is_mtp);
                    l.idx_k_norm_b = get_f(K.L, p + "indexer.k_norm.bias",   !l.is_mtp);
                    l.idx_q_b      = get_w(K.L, p + "indexer.attn_q_b.weight", !l.is_mtp);
                    l.idx_k        = get_w(K.L, p + "indexer.attn_k.weight",   !l.is_mtp);
                    l.idx_proj     = get_w(K.L, p + "indexer.proj.weight",     !l.is_mtp);
                    const size_t kv_rows = TP == 3 ? ((capacity + nc_page_size - 1) / nc_page_size) * nc_page_size : capacity;
                    // TP3 target prefill and verification always use FP16 index keys.
                    // Block 40 only scores drafts, so it needs exactly one format too.
                    const bool q8_index = l.is_mtp && draft_index_q8;
                    if (!q8_index)
                        NC_CHECK(qz_dmalloc(&K.ikc[il], kv_rows * hp.idx_head_dim * sizeof(__half), "nc idx"));
                    if (TP != 3 || q8_index) {
                        NC_CHECK(qz_dmalloc(&K.ikc_q8[il], kv_rows * hp.idx_head_dim * sizeof(int8_t), "nc idx q8"));
                        NC_CHECK(qz_dmalloc(&K.ikc_qs[il], kv_rows * sizeof(float), "nc idx qs"));
                    }
                    const size_t fp = l.is_mtp ? 0 : fp_kv_rows;
                    const size_t q8 = kv_rows - fp;
                    if (fp) {
                        NC_CHECK(qz_dmalloc(&K.kc[il], fp * hp.head_dim * sizeof(__half), "nc kv fp16"));
                        NC_CHECK(qz_dmalloc(&K.vc[il], fp * hp.head_dim * sizeof(__half), "nc kv fp16"));
                    }
                    if (q8) {
                        NC_CHECK(qz_dmalloc(&K.kc_q8[il], q8 * hp.head_dim * sizeof(int8_t), "nc kv q8"));
                        NC_CHECK(qz_dmalloc(&K.kc_qs[il], q8 * sizeof(float), "nc kv qs"));
                        NC_CHECK(qz_dmalloc(&K.vc_q8[il], q8 * hp.head_dim * sizeof(int8_t), "nc kv q8"));
                        NC_CHECK(qz_dmalloc(&K.vc_qs[il], q8 * sizeof(float), "nc kv qs"));
                    }
                }
                if (l.has_ffn) {
                    l.ffn_norm = get_f(K.L, p + "ffn_norm.weight");
                    if (!l.is_mtp) {
                        l.hc_ffn_read  = get_f(K.L, p + "hc_ffn_read.weight");
                        l.hc_ffn_write = get_f(K.L, p + "hc_ffn_write.weight");
                        l.hc_ffn_mix   = get_f(K.L, p + "hc_ffn_mix.weight");
                    }
                    if (!l.is_moe) {
                        l.ffn_up   = get_w(K.L, p + "ffn_up.weight");
                        l.ffn_down = get_w(K.L, p + "ffn_down.weight");
                    } else {
                        if (!l.is_mtp) l.hc_moe_read = get_f(K.L, p + "hc_moe_read.weight");
                        l.ffn_pre_exp_norm = get_f(K.L, p + "ffn_pre_exp_norm.weight", !l.is_mtp);
                        l.ffn_gate_inp     = get_w(K.L, p + "ffn_gate_inp.weight");
                        l.ffn_exp_probs_b  = get_f(K.L, p + "exp_probs_b.bias");
                        l.ffn_latent_down  = get_w(K.L, p + "ffn_latent_down.weight");
                        l.ffn_latent_up    = get_w(K.L, p + "ffn_latent_up.weight");
                        l.ffn_routed_norm  = get_f(K.L, p + "ffn_routed_norm.weight");
                        l.ffn_up_exps      = get_w(K.L, p + "ffn_up_exps.weight");
                        l.ffn_down_exps    = get_w(K.L, p + "ffn_down_exps.weight");
                        l.ffn_up_shexp     = get_w(K.L, p + "ffn_up_shexp.weight");
                        l.ffn_down_shexp   = get_w(K.L, p + "ffn_down_shexp.weight");
                    }
                }
            }

            // Allocate scratch buffers
            const int D = hp.n_embd;
            const int q_max = std::max(h_att_loc * hp.head_dim, h_ssm_loc * 128);
            const int k_max = std::max(hp.head_dim, 3 * h_ssm_loc * 128);
            const int v_max = std::max(hp.head_dim, 3 * h_ssm_loc * 64);
            const int g_max = h_ssm_loc * 64;
            const int conv_c = h_ssm_loc * (128 + 3 * 128 + 3 * 64);

            NC_CHECK(qz_dmalloc(&K.toks_d,    (size_t) chunk_rows * sizeof(int32_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.irow_d,    (size_t) chunk_rows * sizeof(int32_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.streams,   (size_t) chunk_rows * 3 * D * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.cur,       (size_t) chunk_rows * D * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.shortcut,  (size_t) chunk_rows * D * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.upd,       (size_t) chunk_rows * D * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.peer_buf,  (size_t) M_MAX * D * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.q_buf,     (size_t) M_MAX * q_max * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.k_buf,     (size_t) M_MAX * k_max * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.v_buf,     (size_t) M_MAX * v_max * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.g_buf,     (size_t) M_MAX * g_max * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.conv_out,  (size_t) M_MAX * conv_c * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.ssm_g,     (size_t) M_MAX * h_ssm_loc * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.ssm_b,     (size_t) M_MAX * 3 * h_ssm_loc * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.attn_out,  (size_t) M_MAX * std::max(h_att_loc * hp.head_dim, g_max) * sizeof(float), "nc scratch"));
            const size_t max_wy_ch = (size_t) ((M_MAX + NC_WY_C - 1) / NC_WY_C) * h_ssm_loc;
            NC_CHECK(qz_dmalloc(&K.wy_WQT, max_wy_ch * 64 * 64 * sizeof(__half2), "nc wy"));
            NC_CHECK(qz_dmalloc(&K.wy_Kt,  max_wy_ch * NC_WY_L * 64 * sizeof(__half2), "nc wy"));
            NC_CHECK(qz_dmalloc(&K.wy_U,   max_wy_ch * NC_WY_L * 64 * sizeof(float), "nc wy"));
            NC_CHECK(qz_dmalloc(&K.wy_M,   max_wy_ch * NC_WY_C * NC_WY_L * sizeof(float), "nc wy"));
            NC_CHECK(qz_dmalloc(&K.wy_ec,  max_wy_ch * (NC_WY_C + 1) * sizeof(float), "nc wy"));
            NC_CHECK(qz_dmalloc(&K.idx_q,     (size_t) M_MAX * hp.idx_n_head * hp.idx_head_dim * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.idx_k,     (size_t) M_MAX * hp.idx_head_dim * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.idx_w,     (size_t) M_MAX * hp.idx_n_head * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.idx_tmp,   (size_t) M_MAX * D * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.dsa_scores, index_scratch() * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.dsa_sel,   (size_t) M_MAX * hp.idx_top_k * sizeof(int32_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.router_lg, (size_t) M_MAX * hp.n_expert * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.exp_ids,   (size_t) M_MAX * hp.n_expert_used * sizeof(int32_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.exp_wts,   (size_t) M_MAX * hp.n_expert_used * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.exp_off,   (size_t) (hp.n_expert + 2) * sizeof(int32_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.grp_tok,   (size_t) M_MAX * hp.n_expert_used * sizeof(int32_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.grp_ek,    (size_t) M_MAX * hp.n_expert_used * sizeof(int32_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.grp_wt,    (size_t) M_MAX * hp.n_expert_used * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.moe_tiles, (size_t) ((M_MAX * hp.n_expert_used) / 16 + hp.n_expert + 16) * sizeof(int4), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.latent,    (size_t) M_MAX * hp.moe_latent * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.routed,    (size_t) M_MAX * hp.moe_latent * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.routed_peer,(size_t) M_MAX * hp.moe_latent * sizeof(float), "nc scratch"));
            // The tiled kernels store half-precision latent outputs per expert.
            // The fidelity audit also uses this buffer for full-width FP32 activations.
            int exp_width = max_ff_loc;
            size_t slot_bytes = max_ff_loc * sizeof(float);
            if constexpr (TP == 3) {
                exp_width = split(*std::max_element(hp.n_ff_exp.begin(), hp.n_ff_exp.end()), c, expert_tile).size;
#ifndef QZ_NC_FIDELITY_TEST
                slot_bytes = hp.moe_latent * sizeof(__half);
#endif
            }
            NC_CHECK(qz_dmalloc(&K.moe_mid, (size_t) M_MAX * hp.n_expert_used * slot_bytes, "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.ffn_mid,   (size_t) M_MAX * max_ff_loc * sizeof(float), "nc scratch"));
            const size_t lat_q_elems = (size_t) M_MAX * hp.moe_latent;
            const size_t mid_q_elems = (size_t) M_MAX * hp.n_expert_used * exp_width;
            const size_t max_q_elems = lat_q_elems + mid_q_elems;
            NC_CHECK(qz_dmalloc(&K.aq,        max_q_elems * sizeof(int8_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.as,        (max_q_elems / 32) * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.aq_cur,    (size_t) NC_MTP_MAX_T * D * sizeof(int8_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.as_cur,    (size_t) NC_MTP_MAX_T * (D / 32) * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.aq_sh,     (size_t) NC_MTP_MAX_T * D * sizeof(int8_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.as_sh,     (size_t) NC_MTP_MAX_T * (D / 32) * sizeof(float), "nc scratch"));
            const int max_sh_mid = std::max(max_ff_loc, std::max(h_ssm_loc * 64, h_att_loc * hp.head_dim));
            NC_CHECK(qz_dmalloc(&K.aq_sh_mid, (size_t) NC_MTP_MAX_T * max_sh_mid * sizeof(int8_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.as_sh_mid, (size_t) NC_MTP_MAX_T * (max_sh_mid / 32) * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.aq_eh,     (size_t) 2 * D * sizeof(int8_t), "nc mtp"));
            NC_CHECK(qz_dmalloc(&K.as_eh,     (size_t) (2 * D / 32) * sizeof(float), "nc mtp"));
            NC_CHECK(qz_dmalloc(&K.mtp_h,     (size_t) max_streams * NC_MTP_MAX_T * D * sizeof(float), "nc mtp"));
            NC_CHECK(qz_dmalloc(&K.mtp_x,     (size_t) D * sizeof(float), "nc mtp"));
            {
                std::vector<float *> h_st, h_sst, h_ch, h_sch;
                for (int il = 0; il < hp.n_layer; ++il) if (K.ly[il].is_recr) {
                    h_st.push_back(K.ssm_st[il]); h_sst.push_back(K.snap_st[il]);
                    h_ch.push_back(K.conv_hist[il]); h_sch.push_back(K.snap_ch[il]);
                }
                K.n_recr_layers = (int) h_st.size();
                if (K.n_recr_layers > 0) {
                    const size_t pb = (size_t) K.n_recr_layers * sizeof(float *);
                    NC_CHECK(qz_dmalloc(&K.ssm_st_ptrs_d, pb, "nc snap ptrs"));
                    NC_CHECK(qz_dmalloc(&K.snap_st_ptrs_d, pb, "nc snap ptrs"));
                    NC_CHECK(qz_dmalloc(&K.conv_hist_ptrs_d, pb, "nc snap ptrs"));
                    NC_CHECK(qz_dmalloc(&K.snap_ch_ptrs_d, pb, "nc snap ptrs"));
                    NC_CHECK(hipMemcpy(K.ssm_st_ptrs_d, h_st.data(), pb, hipMemcpyHostToDevice));
                    NC_CHECK(hipMemcpy(K.snap_st_ptrs_d, h_sst.data(), pb, hipMemcpyHostToDevice));
                    NC_CHECK(hipMemcpy(K.conv_hist_ptrs_d, h_ch.data(), pb, hipMemcpyHostToDevice));
                    NC_CHECK(hipMemcpy(K.snap_ch_ptrs_d, h_sch.data(), pb, hipMemcpyHostToDevice));
                }
            }
            NC_CHECK(qz_dmalloc(&K.logits,    (size_t) std::max(TP == 3 ? result_rows * nvl : nvl, NC_MTP_MAX_T * 2048) * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.argmax_v,  (size_t) result_rows * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.argmax_i,  (size_t) result_rows * sizeof(int32_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.meta_d,    3 * sizeof(int32_t), "nc scratch"));
            NC_CHECK(hipHostMalloc(&K.toks_h,    (size_t) chunk_rows * sizeof(int32_t), hipHostMallocDefault));
            NC_CHECK(hipHostMalloc(&K.irow_h,    (size_t) chunk_rows * sizeof(int32_t), hipHostMallocDefault));
            NC_CHECK(hipHostMalloc(&K.meta_h,    3 * sizeof(int32_t), hipHostMallocDefault));
            NC_CHECK(hipHostMalloc(&K.argmax_vh, (size_t) result_rows * sizeof(float), hipHostMallocDefault));
            NC_CHECK(hipHostMalloc(&K.argmax_ih, (size_t) result_rows * sizeof(int32_t), hipHostMallocDefault));
            if constexpr (TP != 3) {
                const size_t sdma_bytes = (size_t) M_MAX * D / 2 + ((size_t) M_MAX * D / 32) * sizeof(__half);
                NC_CHECK(qz_dmalloc(&K.sdma_out, sdma_bytes, "nc sdma"));
                for (int h = 0; h < 2; ++h) {
                    for (int s = 0; s < 2; ++s) {
                        NC_CHECK(qz_dmalloc_uncached(&K.ar_in[h][s], (size_t) NC_MTP_MAX_T * D * sizeof(uint16_t), "nc p2p"));
                        NC_CHECK(qz_dmalloc_uncached(&K.ar_flag[h][s], 32 * sizeof(uint32_t), "nc p2p"));
                        NC_CHECK(hipMemset(K.ar_flag[h][s], 0, 32 * sizeof(uint32_t)));
                    }
                }
                for (int h = 0; h < 4; ++h) {
                    for (int s = 0; s < 4; ++s) {
                        NC_CHECK(hipEventCreateWithFlags(&K.ev_ar[h][s], hipEventDisableTiming));
                        NC_CHECK(qz_dmalloc(&K.sdma_in[h][s], sdma_bytes, "nc sdma"));
                    }
                }
            }
            // In-place BF16 -> FP16 conversion of all 2D trunk weights + output (0 extra VRAM, native fdot2 + zero prefill weight convert!)
            auto conv_f16 = [&](nc_w & w) {
                if (w.v && w.type == GGML_TYPE_BF16) {
                    const size_t n = (size_t) w.K * w.N;
                    k_nc_bf16_to_f16_inplace<<<((n >> 3) + 255) / 256, 256, 0, K.st>>>((uint16_t *) w.v, n);
                    w.type = GGML_TYPE_F16;
                }
            };
            conv_f16(K.output);
            for (int il = 0; il < hp.n_layer_all; ++il) {
                auto & l = K.ly[il];
                conv_f16(l.wq); conv_f16(l.wk); conv_f16(l.wv); conv_f16(l.wo); conv_f16(l.wg);
                conv_f16(l.ssm_alpha); conv_f16(l.ssm_beta);
                conv_f16(l.idx_q_b); conv_f16(l.idx_k); conv_f16(l.idx_proj);
                conv_f16(l.ffn_up); conv_f16(l.ffn_down);
                conv_f16(l.ffn_latent_down); conv_f16(l.ffn_latent_up);
                conv_f16(l.ffn_up_shexp); conv_f16(l.ffn_down_shexp);
                conv_f16(l.nextn_eh_proj);
                // Pack GDP [wq, wk, wv, wg, ssm_alpha, ssm_beta] into ONE contiguous 64-aligned FP16 matrix for 1-call prefill!
                if (l.is_recr && il < hp.n_layer && (TP == 4 || h_ssm_loc * 772 <= 4864) && l.wq.type == GGML_TYPE_F16 && l.wk.type == GGML_TYPE_F16 &&
                    l.wv.type == GGML_TYPE_F16 && l.wg.type == GGML_TYPE_F16 &&
                    l.ssm_alpha.type == GGML_TYPE_F16 && l.ssm_beta.type == GGML_TYPE_F16) {
                    const int n_raw = l.wq.N + l.wk.N + l.wv.N + l.wg.N + l.ssm_alpha.N + l.ssm_beta.N;
                    const int n_pad = (n_raw + 63) & ~63;
                    l.n_qkvgab = n_pad;
                    NC_CHECK(qz_dmalloc(&l.w_qkvgab, (size_t) n_pad * D * sizeof(__half), "nc qkvgab"));
                    NC_CHECK(hipMemsetAsync(l.w_qkvgab, 0, (size_t) n_pad * D * sizeof(__half), K.st));
                    size_t off = 0;
                    auto cp = [&](const nc_w & w) {
                        const size_t cnt = (size_t) w.N * D;
                        NC_CHECK(hipMemcpyAsync(l.w_qkvgab + off, w.v, cnt * sizeof(__half), hipMemcpyDeviceToDevice, K.st));
                        off += cnt;
                    };
                    cp(l.wq); cp(l.wk); cp(l.wv); cp(l.wg); cp(l.ssm_alpha); cp(l.ssm_beta);
                }
                // Pack Attention [wq, wk, wv, idx_k, idx_proj] into ONE contiguous FP16 matrix for 1-call prefill rocBLAS!
                if (!l.is_recr && il < hp.n_layer && l.wq.type == GGML_TYPE_F16 && l.wk.type == GGML_TYPE_F16 &&
                    l.wv.type == GGML_TYPE_F16 && l.idx_k.type == GGML_TYPE_F16 && l.idx_proj.type == GGML_TYPE_F16) {
                    const int n_raw = l.wq.N + l.wk.N + l.wv.N + l.idx_k.N + l.idx_proj.N;
                    const int n_pad = (n_raw + 63) & ~63;
                    l.n_att_qkv = n_pad;
                    NC_CHECK(qz_dmalloc(&l.w_att_qkv, (size_t) n_pad * D * sizeof(__half), "nc att_qkv"));
                    NC_CHECK(hipMemsetAsync(l.w_att_qkv, 0, (size_t) n_pad * D * sizeof(__half), K.st));
                    size_t off = 0;
                    auto cp = [&](const nc_w & w) {
                        const size_t cnt = (size_t) w.N * D;
                        NC_CHECK(hipMemcpyAsync(l.w_att_qkv + off, w.v, cnt * sizeof(__half), hipMemcpyDeviceToDevice, K.st));
                        off += cnt;
                    };
                    cp(l.wq); cp(l.wk); cp(l.wv); cp(l.idx_k); cp(l.idx_proj);
                }
                // FP16 shadow of F32 router weight + packed [router, ffn_latent_down] for 1-call prefill rocBLAS!
                if (!router_f32 && l.is_moe && l.ffn_gate_inp.v && l.ffn_gate_inp.type == GGML_TYPE_F32) {
                    const int nw = l.ffn_gate_inp.N * l.ffn_gate_inp.K;
                    NC_CHECK(qz_dmalloc(&l.ffn_gate_inp_f16, (size_t) nw * sizeof(__half), "nc router f16"));
                    k_nc_f32_to_f16<<<((nw >> 2) + 255) / 256, 256, 0, K.st>>>((const float *) l.ffn_gate_inp.v, l.ffn_gate_inp_f16, nw);
                    if (il < hp.n_layer && l.ffn_latent_down.type == GGML_TYPE_F16 && l.ffn_latent_down.K == D) {
                        l.n_rtr_lat = l.ffn_gate_inp.N + l.ffn_latent_down.N;
                        NC_CHECK(qz_dmalloc(&l.w_rtr_lat, (size_t) l.n_rtr_lat * D * sizeof(__half), "nc rtr_lat"));
                        const size_t c0 = (size_t) l.ffn_gate_inp.N * D;
                        const size_t c1 = (size_t) l.ffn_latent_down.N * D;
                        NC_CHECK(hipMemcpyAsync(l.w_rtr_lat,      l.ffn_gate_inp_f16,  c0 * sizeof(__half), hipMemcpyDeviceToDevice, K.st));
                        NC_CHECK(hipMemcpyAsync(l.w_rtr_lat + c0, l.ffn_latent_down.v, c1 * sizeof(__half), hipMemcpyDeviceToDevice, K.st));
                    }
                }
            }
            // Optional load-time Q8_0 trunk shadows for 2x decode HBM2 BW (default ON; set QZ_NC_Q8_TRUNK=0 for pure FP16!)
            const char * q8e = getenv("QZ_NC_Q8_TRUNK");
            const bool use_q8_trunk = (!q8e || atoi(q8e) != 0);
            auto make_q8 = [&](const __half * src, int N, int K_dim, int8_t *& qv, __half *& qs) {
                if (!src || N <= 0 || K_dim <= 0 || (K_dim & 31) != 0) return;
                const size_t n_el = (size_t) N * K_dim;
                const int n_blk = (int) (n_el >> 5);
                NC_CHECK(qz_dmalloc(&qv, n_el * sizeof(int8_t), "nc q8v"));
                NC_CHECK(qz_dmalloc(&qs, (size_t) n_blk * sizeof(__half), "nc q8s"));
                k_nc_quant_f16_to_q8<<<(n_blk + 7) / 8, 256, 0, K.st>>>(src, qv, qs, n_blk);
            };
            // A Q8 copy of the vocabulary projection is used only to propose
            // tokens on TP3. The verifier always reads the original weights.
            if (K.output.type == GGML_TYPE_F16 &&
                ((TP == 3 && load_mtp && qz_env_int("QZ_NC_MTP_Q8_HEAD", 1)) ||
                 (TP == 4 && use_q8_trunk)))
                make_q8((const __half *) K.output.v, K.output.N, K.output.K, K.out_qv, K.out_qs);
            if constexpr (TP == 4) {
                if (use_q8_trunk) {
                    for (int il = 0; il < hp.n_layer_all; ++il) {
                        auto & l = K.ly[il];
                        if (l.is_mtp && l.nextn_eh_proj.type == GGML_TYPE_F16)
                            make_q8((const __half *) l.nextn_eh_proj.v, l.nextn_eh_proj.N, l.nextn_eh_proj.K, l.eh_proj_qv, l.eh_proj_qs);
                        if (l.is_recr && l.w_qkvgab) {
                            const int n_raw = l.wq.N + l.wk.N + l.wv.N + l.wg.N + l.ssm_alpha.N + l.ssm_beta.N;
                            make_q8(l.w_qkvgab, n_raw, D, l.w_qkvgab_qv, l.w_qkvgab_qs);
                            if (l.wo.type == GGML_TYPE_F16)
                                make_q8((const __half *) l.wo.v, l.wo.N, l.wo.K, l.wo_qv, l.wo_qs);
                        } else if (!l.is_recr) {
                            if (l.wq.type == GGML_TYPE_F16)    make_q8((const __half *) l.wq.v, l.wq.N, l.wq.K, l.wq_qv, l.wq_qs);
                            if (l.wk.type == GGML_TYPE_F16)    make_q8((const __half *) l.wk.v, l.wk.N, l.wk.K, l.wk_qv, l.wk_qs);
                            if (l.wv.type == GGML_TYPE_F16)    make_q8((const __half *) l.wv.v, l.wv.N, l.wv.K, l.wv_qv, l.wv_qs);
                            if (l.idx_k.type == GGML_TYPE_F16) make_q8((const __half *) l.idx_k.v, l.idx_k.N, l.idx_k.K, l.ik_qv, l.ik_qs);
                            if (l.idx_q_b.type == GGML_TYPE_F16) make_q8((const __half *) l.idx_q_b.v, l.idx_q_b.N, l.idx_q_b.K, l.idx_q_b_qv, l.idx_q_b_qs);
                            if (l.wo.type == GGML_TYPE_F16)    make_q8((const __half *) l.wo.v, l.wo.N, l.wo.K, l.wo_qv, l.wo_qs);
                        }
                        if (l.has_ffn && !l.is_moe) {
                            if (l.ffn_up.type == GGML_TYPE_F16)   make_q8((const __half *) l.ffn_up.v, l.ffn_up.N, l.ffn_up.K, l.ffn_up_qv, l.ffn_up_qs);
                            if (l.ffn_down.type == GGML_TYPE_F16) make_q8((const __half *) l.ffn_down.v, l.ffn_down.N, l.ffn_down.K, l.ffn_dn_qv, l.ffn_dn_qs);
                        }
                        if (l.has_ffn && l.is_moe) {
                            if (l.ffn_gate_inp_f16)
                                make_q8(l.ffn_gate_inp_f16, hp.n_expert, D, l.rtr_qv, l.rtr_qs);
                            if (l.w_rtr_lat && l.n_rtr_lat > 0)
                                make_q8(l.w_rtr_lat, l.n_rtr_lat, D, l.w_rtr_lat_qv, l.w_rtr_lat_qs);
                            if (l.ffn_latent_down.type == GGML_TYPE_F16)
                                make_q8((const __half *) l.ffn_latent_down.v, l.ffn_latent_down.N, l.ffn_latent_down.K, l.lat_dn_qv, l.lat_dn_qs);
                            if (l.ffn_latent_up.type == GGML_TYPE_F16)
                                make_q8((const __half *) l.ffn_latent_up.v, l.ffn_latent_up.N, l.ffn_latent_up.K, l.lat_up_qv, l.lat_up_qs);
                            if (l.ffn_up_shexp.type == GGML_TYPE_F16)
                                make_q8((const __half *) l.ffn_up_shexp.v, l.ffn_up_shexp.N, l.ffn_up_shexp.K, l.sh_up_qv, l.sh_up_qs);
                            if (l.ffn_down_shexp.type == GGML_TYPE_F16)
                                make_q8((const __half *) l.ffn_down_shexp.v, l.ffn_down_shexp.N, l.ffn_down_shexp.K, l.sh_dn_qv, l.sh_dn_qs);
                        }
                    }
                }
            }
            NC_CHECK(hipStreamSynchronize(K.st));
            // rocBLAS handle + BF16 activation scratch for fast prefill
            if (rocblas_create_handle(&K.rb) == rocblas_status_success) {
                rocblas_set_stream(K.rb, K.st);
            } else {
                K.rb = nullptr;
            }
            const int max_k_pf = std::max(D, max_ff_loc);
            NC_CHECK(qz_dmalloc(&K.a_bf16, (size_t) M_MAX * max_k_pf * sizeof(uint16_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.w_f16,  (size_t) 12 * 1024 * 1024 * sizeof(__half), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.c_f16,  (size_t) M_MAX * 4864 * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.pf_Ag,  (size_t) M_MAX * D * sizeof(int8_t), "nc pf_Ag"));
            NC_CHECK(qz_dmalloc(&K.pf_sag, (size_t) M_MAX * (D / 32) * sizeof(float), "nc pf_sag"));
            NC_CHECK(qz_dmalloc(&K.bar_cnt, 4 * sizeof(uint32_t), "nc scratch"));
            NC_CHECK(hipMemset(K.bar_cnt, 0, 4 * sizeof(uint32_t)));
            NC_CHECK(qz_dmalloc(&K.prof_cy_d, 16 * sizeof(uint64_t), "nc scratch"));
            NC_CHECK(hipMemset(K.prof_cy_d, 0, 16 * sizeof(uint64_t)));
            NC_CHECK(qz_dmalloc(&K.cy_ly_d, (size_t) hp.n_layer * sizeof(nc_cy_layer), "nc cycle"));
            std::vector<nc_cy_layer> hly(hp.n_layer);
            for (int il = 0; il < hp.n_layer; ++il) {
                const auto & l = K.ly[il];
                auto & cl = hly[il];
                memset(&cl, 0, sizeof(cl));
                cl.is_recr = l.is_recr ? 1 : 0;
                cl.has_ffn = l.has_ffn ? 1 : 0;
                cl.is_moe  = l.is_moe  ? 1 : 0;
                cl.fl = l.is_moe ? l.ffn_down_exps.K : (hp.n_ff[il] / TP);
                cl.attn_norm = l.attn_norm;
                cl.hc_attn_read = l.hc_attn_read; cl.hc_attn_write = l.hc_attn_write; cl.hc_attn_mix = l.hc_attn_mix;
                cl.ffn_norm = l.ffn_norm;
                cl.hc_ffn_read = l.hc_ffn_read; cl.hc_ffn_write = l.hc_ffn_write; cl.hc_ffn_mix = l.hc_ffn_mix;
                cl.hc_moe_read = l.hc_moe_read;
                cl.wq = (const uint16_t *) l.wq.v; cl.nq = l.wq.N;
                cl.wk = (const uint16_t *) l.wk.v; cl.nk = l.wk.N;
                cl.wv = (const uint16_t *) l.wv.v; cl.nv = l.wv.N;
                cl.wo = (const uint16_t *) l.wo.v; cl.k_wo = l.wo.K;
                if (l.is_recr) {
                    cl.wg = (const uint16_t *) l.wg.v; cl.ng = l.wg.N;
                    cl.w_qkvgab = (const uint16_t *) l.w_qkvgab;
                    cl.w_qkvgab_qv = l.w_qkvgab_qv; cl.w_qkvgab_qs = l.w_qkvgab_qs;
                    cl.wo_qv = l.wo_qv; cl.wo_qs = l.wo_qs;
                    cl.ssm_alpha = (const uint16_t *) l.ssm_alpha.v; cl.n_alpha = l.ssm_alpha.N;
                    cl.ssm_beta  = (const uint16_t *) l.ssm_beta.v;  cl.n_beta  = l.ssm_beta.N;
                    cl.ssm_conv1d = l.ssm_conv1d; cl.ssm_a = l.ssm_a; cl.ssm_dt_b = l.ssm_dt_b; cl.ssm_norm = l.ssm_norm;
                    cl.conv_hist = K.conv_hist[il]; cl.ssm_st = K.ssm_st[il];
                } else {
                    cl.idx_q_norm = l.idx_q_norm; cl.idx_q_norm_b = l.idx_q_norm_b;
                    cl.idx_k_norm = l.idx_k_norm; cl.idx_k_norm_b = l.idx_k_norm_b;
                    cl.idx_q_b = (const uint16_t *) l.idx_q_b.v;
                    cl.idx_k   = (const uint16_t *) l.idx_k.v;
                    cl.idx_proj = (const uint16_t *) l.idx_proj.v;
                    cl.kc = K.kc[il]; cl.vc = K.vc[il]; cl.ikc = K.ikc[il];
                }
                if (l.has_ffn) {
                    if (!l.is_moe) {
                        cl.ffn_up = (const uint16_t *) l.ffn_up.v;
                        cl.ffn_down = (const uint16_t *) l.ffn_down.v;
                    } else {
                        cl.ffn_pre_exp_norm = l.ffn_pre_exp_norm;
                        cl.ffn_exp_probs_b = l.ffn_exp_probs_b;
                        cl.ffn_routed_norm = l.ffn_routed_norm;
                        cl.ffn_gate_inp_f32 = (const float *) l.ffn_gate_inp.v;
                        cl.ffn_gate_inp_f16 = (const uint16_t *) l.ffn_gate_inp_f16;
                        cl.ffn_latent_down = (const uint16_t *) l.ffn_latent_down.v;
                        cl.ffn_latent_up   = (const uint16_t *) l.ffn_latent_up.v;
                        cl.lat_dn_qv = l.lat_dn_qv; cl.lat_dn_qs = l.lat_dn_qs;
                        cl.lat_up_qv = l.lat_up_qv; cl.lat_up_qs = l.lat_up_qs;
                        cl.sh_up_qv  = l.sh_up_qv;  cl.sh_up_qs  = l.sh_up_qs;
                        cl.sh_dn_qv  = l.sh_dn_qv;  cl.sh_dn_qs  = l.sh_dn_qs;
                        cl.ffn_up_exps_v   = (const uint8_t *) l.ffn_up_exps.v;
                        cl.ffn_up_exps_s   = (const uint8_t *) l.ffn_up_exps.s;
                        cl.ffn_down_exps_v = (const uint8_t *) l.ffn_down_exps.v;
                        cl.ffn_down_exps_s = (const uint8_t *) l.ffn_down_exps.s;
                        cl.ffn_up_shexp    = (const uint16_t *) l.ffn_up_shexp.v;
                        cl.ffn_down_shexp  = (const uint16_t *) l.ffn_down_shexp.v;
                    }
                }
            }
            NC_CHECK(hipMemcpy(K.cy_ly_d, hly.data(), (size_t) hp.n_layer * sizeof(nc_cy_layer), hipMemcpyHostToDevice));
        }
        // Populate persistent megakernel args (needs all cards' ar_in/ar_flag allocated first!)
        if constexpr (TP == 4) {
            const size_t lat_q_off = (size_t) M_MAX * hp.moe_latent;
            const size_t lat_s_off = lat_q_off >> 5;
            for (int c = 0; c < 4; ++c) {
                auto & K = C[c];
                auto & A = K.cy_args;
                A.ly = K.cy_ly_d; A.n_layer = hp.n_layer; A.D = hp.n_embd;
                A.h_att_loc = h_att_loc; A.h_ssm_loc = h_ssm_loc;
                A.n_expert = hp.n_expert; A.n_expert_used = hp.n_expert_used;
                A.moe_latent = hp.moe_latent; A.dl = hp.moe_latent / TP;
                A.nvl = nvl; A.valid_vocab = std::min(nvl, std::max(0, hp.n_vocab - c * nvl));
                A.vocab_off = c * nvl; A.card = c;
                A.rms_eps = hp.rms_eps; A.ln_eps = hp.ln_eps;
                A.ssm_decay_min = hp.ssm_decay_min; A.expert_scale = hp.expert_scale;
                A.idx_scale = 1.0f / std::sqrt((float) (hp.idx_n_head * hp.idx_head_dim));
                A.expert_norm = hp.expert_norm ? 1 : 0;
                A.router_bias_on_logits = hp.router_bias_on_logits ? 1 : 0;
                A.tok_embd = (const uint16_t *) K.tok_embd.v;
                A.output = (const uint16_t *) K.output.v;
                A.output_norm = K.output_norm; A.hc_head_read = K.hc_head_read;
                A.streams = K.streams; A.cur = K.cur; A.shortcut = K.shortcut; A.upd = K.upd;
                A.q_buf = K.q_buf; A.k_buf = K.k_buf; A.v_buf = K.v_buf; A.g_buf = K.g_buf;
                A.conv_out = K.conv_out; A.ssm_g = K.ssm_g; A.ssm_b = K.ssm_b; A.attn_out = K.attn_out;
                A.idx_q = K.idx_q; A.idx_k = K.idx_k; A.idx_w = K.idx_w; A.idx_tmp = K.idx_tmp;
                A.router_lg = K.router_lg; A.exp_wts = K.exp_wts; A.latent = K.latent;
                A.routed = K.routed; A.ffn_mid = K.ffn_mid; A.logits = K.logits;
                A.exp_ids = K.exp_ids;
                A.aq_lat = K.aq; A.aq_mid = K.aq + lat_q_off;
                A.as_lat = K.as; A.as_mid = K.as + lat_s_off;
                A.argmax_v = K.argmax_v; A.argmax_i = K.argmax_i;
                A.bar_cnt = K.bar_cnt;
                A.prof_cy = (c == 0) ? K.prof_cy_d : nullptr;
                for (int sl = 0; sl < 2; ++sl) {
                    A.my_in0[sl] = K.ar_in[0][sl]; A.my_in1[sl] = K.ar_in[1][sl];
                    A.my_f0[sl]  = K.ar_flag[0][sl]; A.my_f1[sl]  = K.ar_flag[1][sl];
                    A.p1_in0[sl] = C[c ^ 1].ar_in[0][sl]; A.p1_f0[sl] = C[c ^ 1].ar_flag[0][sl];
                    A.p2_in1[sl] = C[c ^ 3].ar_in[1][sl]; A.p2_f1[sl] = C[c ^ 3].ar_flag[1][sl];
                }
                on(c);
                NC_CHECK(qz_dmalloc(&K.cy_args_d, sizeof(nc_cy_args), "nc cycle"));
                NC_CHECK(hipMemcpy(K.cy_args_d, &A, sizeof(nc_cy_args), hipMemcpyHostToDevice));
            }
        }
        reset();
        const char * pe = getenv("QZ_NC_PROF");
        if (pe && atoi(pe) > 0) { prof_left = atoi(pe); pf_prof_left = 1; }
#if QZ_NC == 3
        init_decode();
        fprintf(stderr, "nemochonk: TP3 chunk=%d workspace=%d overlap=%d prefill transfer bits=%d\n",
                chunk_rows, M_MAX, overlap, prefill_bits());
        fprintf(stderr, "nemochonk: TP3 FP16 KV rows=%d draft index=%s parallel top-k=%d\n",
                fp_kv_rows, load_mtp ? (draft_index_q8 ? "Q8" : "FP16") : "off", int(parallel_topk));
        if (load_mtp) {
            for (const auto & card : C) {
                const auto & l = card.ly[hp.n_layer];
                if (!card.rb || !l.idx_q_b.v || !l.idx_proj.v || !l.idx_k.v || !l.idx_q_norm ||
                    !l.idx_q_norm_b || !l.idx_k_norm || !l.idx_k_norm_b || !l.ffn_pre_exp_norm ||
                    l.nextn_eh_proj.type != GGML_TYPE_F16) load_mtp = false;
            }
            fprintf(stderr, "nemochonk: TP3 native MTP %s\n", load_mtp ? "enabled" : "unavailable");
        }
#endif
        ready = true;
        return true;
    }

    void reset() {
        pos_cur = 0;
        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            if (K.recr_slab && K.recr_slab_bytes > 0)
                NC_CHECK(hipMemsetAsync(K.recr_slab, 0, K.recr_slab_bytes, K.st));
            NC_CHECK(hipStreamSynchronize(K.st));
        }
    }

    // Native gfx906 sdot4 Q8_0 prefill GEMM (1.21-1.44x faster than FP16 rocBLAS on MI50!).
    template <bool RELU_SQR_A = false>
    void gemm_q8_pf(int c, const float * A, const int8_t * qv, const __half * qs, float * dst,
                    int m, int K_dim, int N_dim, bool reuse_a = false) {
        auto & K = C[c];
        const int Mp = (m + PF_MT - 1) & ~(PF_MT - 1);
        const int ntiles = Mp / PF_MT;
        if (!reuse_a) {
            if constexpr (RELU_SQR_A)
                k_nc_pf_quant_relu_sqr<<<m, 256, 0, K.st>>>(A, K_dim, K.pf_Ag, K.pf_sag, Mp);
            else
                pf_quant<<<m, 256, 0, K.st>>>(A, K_dim, K_dim, K.pf_Ag, K.pf_sag, Mp);
        }
        pf_gemm_go<0>(ntiles, m, dim3((N_dim + 63) / 64, ntiles), K.st,
                      K.pf_Ag, K.pf_sag, Mp, (const char *) qv, qs, K_dim, K_dim, dst, N_dim, N_dim, 0, 0);
    }

    template <bool ACC = false, bool ACT = false>
    void gemm(int c, const float * A, const nc_w & W, float * dst, int m, float scale = 1.0f, bool reuse_a = false) {
        auto & K = C[c];
        if (W.type == GGML_TYPE_F16) {
#if QZ_NC == 3
            if (!ACC && !ACT && fast_decode && packed_verify && W.K == 3072 &&
                m >= 1 && m <= max_streams && W.N >= (m == 1 ? 8192 : 1024)) {
                nc_launch_packed(K.st, A, reinterpret_cast<__half *>(K.a_bf16), m,
                                 {static_cast<const uint4 *>(W.v), dst, W.N}, scale);
                return;
            }
            if (!ACC && !ACT && m >= 2 && m <= max_streams && W.K > 512 && W.K % 8 == 0 && fast_decode) {
                const int grid = (W.N + 3) / 4;
                const auto * w = (const __half *) W.v;
                if (m == 2) k_nc_tp3_verify_f16<2><<<grid, 256, 0, K.st>>>(A, w, dst, W.K, W.N, scale);
                if (m == 3) k_nc_tp3_verify_f16<3><<<grid, 256, 0, K.st>>>(A, w, dst, W.K, W.N, scale);
                if (m == 5) k_nc_tp3_verify_f16<5><<<grid, 256, 0, K.st>>>(A, w, dst, W.K, W.N, scale);
                if (m == 4) k_nc_tp3_verify_f16<4><<<grid, 256, 0, K.st>>>(A, w, dst, W.K, W.N, scale);
                return;
            }
#endif
            if (m >= 16 && !ACT && K.rb) {
                if (!reuse_a) {
                    const int n_a = m * W.K;
                    k_nc_f32_to_f16<<<((n_a >> 2) + 255) / 256, 256, 0, K.st>>>(A, (__half *) K.a_bf16, n_a);
                }
                if ((size_t) m * W.N <= (size_t) M_MAX * 4864) {
                    const __half ah = __float2half(scale), bh = __float2half(0.0f);
                    rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                    W.N, m, W.K, &ah,
                                    W.v, rocblas_datatype_f16_r, W.K,
                                    K.a_bf16, rocblas_datatype_f16_r, W.K,
                                    &bh,
                                    K.c_f16, rocblas_datatype_f16_r, W.N,
                                    K.c_f16, rocblas_datatype_f16_r, W.N,
                                    rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
                    const int n_c = m * W.N;
                    k_nc_f16_to_f32<ACC><<<((n_c >> 2) + 255) / 256, 256, 0, K.st>>>(K.c_f16, dst, n_c);
                } else {
                    const float alpha = scale, beta = ACC ? 1.0f : 0.0f;
                    rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                    W.N, m, W.K, &alpha,
                                    W.v, rocblas_datatype_f16_r, W.K,
                                    K.a_bf16, rocblas_datatype_f16_r, W.K,
                                    &beta,
                                    dst, rocblas_datatype_f32_r, W.N,
                                    dst, rocblas_datatype_f32_r, W.N,
                                    rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                }
            } else if (W.K <= 512) {
                const dim3 grid((W.N + 7) / 8, m);
                k_nc_gemv_f16_32<ACC, ACT><<<grid, 256, 0, K.st>>>(A, (const __half *) W.v, dst, W.K, W.N, m, scale);
            } else {
                const dim3 grid((W.N + 3) / 4, m);
                k_nc_gemv_f16<ACC, ACT><<<grid, 256, 0, K.st>>>(A, (const __half *) W.v, dst, W.K, W.N, m, scale);
            }
        } else if (W.type == GGML_TYPE_BF16) {
            if (m >= 16 && !ACT && K.rb && (size_t) W.N * W.K <= 12ULL * 1024 * 1024) {
                const int n_a = m * W.K;
                const int n_w = W.N * W.K;
                k_nc_f32_to_f16<<<((n_a >> 2) + 255) / 256, 256, 0, K.st>>>(A, (__half *) K.a_bf16, n_a);
                k_nc_bf16_to_f16<<<((n_w >> 3) + 255) / 256, 256, 0, K.st>>>((const uint16_t *) W.v, K.w_f16, n_w);
                const float alpha = scale, beta = ACC ? 1.0f : 0.0f;
                rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                W.N, m, W.K, &alpha,
                                K.w_f16, rocblas_datatype_f16_r, W.K,
                                K.a_bf16, rocblas_datatype_f16_r, W.K,
                                &beta,
                                dst, rocblas_datatype_f32_r, W.N,
                                dst, rocblas_datatype_f32_r, W.N,
                                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            } else if (m >= 8 && !ACT) {
                const dim3 grid((W.N + 31) / 32, (m + 31) / 32);
                k_nc_gemm_bf16<ACC><<<grid, dim3(16, 16), 0, K.st>>>(A, (const uint16_t *) W.v, dst, W.K, W.N, m, scale);
            } else if (W.K <= 512) {
                const dim3 grid((W.N + 7) / 8, m);
                k_nc_gemv_bf16_32<ACC, ACT><<<grid, 256, 0, K.st>>>(A, (const uint16_t *) W.v, dst, W.K, W.N, m, scale);
            } else {
                const dim3 grid((W.N + 3) / 4, m);
                k_nc_gemv_bf16<ACC, ACT><<<grid, 256, 0, K.st>>>(A, (const uint16_t *) W.v, dst, W.K, W.N, m, scale);
            }
        } else if (W.type == GGML_TYPE_F32) {
            if (m >= 16 && W.N >= 64 && !ACT && K.rb && (size_t) W.N * W.K <= 12ULL * 1024 * 1024) {
                const int m_pad = std::min(M_MAX, (m + 63) & ~63);
                if (!reuse_a) {
                    const int n_a = m * W.K;
                    k_nc_f32_to_f16<<<((n_a >> 2) + 255) / 256, 256, 0, K.st>>>(A, (__half *) K.a_bf16, n_a);
                }
                const int n_w = W.N * W.K;
                k_nc_f32_to_f16<<<((n_w >> 2) + 255) / 256, 256, 0, K.st>>>((const float *) W.v, K.w_f16, n_w);
                const float alpha = scale, beta = ACC ? 1.0f : 0.0f;
                rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                W.N, m_pad, W.K, &alpha,
                                K.w_f16, rocblas_datatype_f16_r, W.K,
                                K.a_bf16, rocblas_datatype_f16_r, W.K,
                                &beta,
                                dst, rocblas_datatype_f32_r, W.N,
                                dst, rocblas_datatype_f32_r, W.N,
                                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            } else if (m >= 8 && !ACT) {
                const dim3 grid((W.N + 31) / 32, (m + 31) / 32);
                k_nc_gemm_f32<ACC><<<grid, dim3(16, 16), 0, K.st>>>(A, (const float *) W.v, dst, W.K, W.N, m, scale);
            } else {
                const dim3 grid((W.N + 3) / 4, m);
                k_nc_gemv_f32<ACC><<<grid, 256, 0, K.st>>>(A, (const float *) W.v, dst, W.K, W.N, m, scale);
            }
        } else {
            fprintf(stderr, "nemochonk: unsupported dense weight dtype %s\n", qz_type_name(W.type));
            throw nc_error{};
        }
    }

#if QZ_NC == 3
    void relay_sum(float *buf[TP], int n, bool ar) {
        // Fewer waiting blocks leave more CUs for concurrent compute on the host path.
        const int limit = inbox[0] ? nc_relay::blocks : 16;
        const int blocks = std::min(limit, (n + 1023) / 1024);
        for (int c = 0; c < TP; ++c) {
            on(c);
            hipStream_t st = ar ? C[c].st_ar : C[c].st;
            k_nc_relay_sum<<<blocks, 256, 0, st>>>(
                (float4 *)buf[c], relay, &exchange->failed, c, n/4, relay_round+1,
                c < 2 ? inbox[c] : nullptr, c < 2 ? inbox[1-c] : nullptr, inbox[0] ? 1 : 2);
        }
        const int stride = blocks * 1024;
        relay_round += (n + stride - 1) / stride;
    }
#endif

    void reduce_rows(float * buf[TP], float * tmp[TP], int n, bool decode) {
#if QZ_NC == 3
        // Short uncached tails fit the same bounded mailbox as verification.
        if ((decode || packed_verify) && exchange && n <= result_rows * 3072 && n % 4 == 0) {
            if (inbox[0] && n >= 6144) return relay_sum(buf, n, false);
            const int blocks = relay ? (n + 1023) / 1024 : 1;
            ++round;
            for (int c = 0; c < TP; ++c) {
                on(c);
                k_nc_host_sum<<<blocks, 256, 0, C[c].st>>>((float4 *) buf[c], exchange, c, n / 4, round);
            }
            return;
        }
#endif
        all_reduce(buf, tmp, n);
    }

#if QZ_NC == 3
    // Wait for both source streams on the host. This avoids relying on
    // cross-device event visibility for large SDMA transfers on gfx906.
    // Each peer's upload from the previous round precedes its next download,
    // so both peers finish reading the result slot before it is overwritten.
    void bulk_sum(float *buf[TP], float *tmp[TP], int n, bool ar) {
        if (relay && exchange && transfer_bits == 32) return relay_sum(buf, n, ar);
        auto stream = [&](int c) { return ar ? C[c].st_ar : C[c].st; };
        if ((transfer_bits == 16 || transfer_bits == 8) && n % 32 == 0) {
            // One slot per GPU per bank. Each publish is ordered after the
            // previous read on its stream, so the barrier also retires reads
            // from the opposite bank before the next reuse.
            bank ^= 1;
            const int stride = bulk_max / 2;
            const int start = bank * 3 * stride;
            const bool q8 = transfer_bits == 8;
            const size_t bytes = q8 ? n + n/32 * sizeof(float) : n * sizeof(__half);
            for (int c = 0; c < TP; ++c) {
                on(c);
                if (q8)
                    k_nc_quant_q8<<<(n+255)/256, 256, 0, stream(c)>>>(
                        buf[c], (int8_t *) tmp[c], tmp[c] + n/4, n, 1);
                else
                    k_nc_f32_to_f16<<<(n/4+255)/256, 256, 0, stream(c)>>>(buf[c], (__half *) tmp[c], n);
                NC_CHECK(hipMemcpyAsync(bulk_host + start + c*stride, tmp[c], bytes,
                                        hipMemcpyDeviceToHost, stream(c)));
            }
            for (int c = 0; c < TP; ++c) {
                on(c);
                NC_CHECK(hipStreamSynchronize(stream(c)));
            }
            for (int c = 0; c < TP; ++c) {
                on(c);
                const float *p[TP];
                for (int i = 0; i < TP; ++i) p[i] = c == i ? tmp[i] : bulk + start + i*stride;
                if (q8)
                    k_nc_tp3_gather<true><<<(n/4+255)/256, 256, 0, stream(c)>>>(buf[c], p[0], p[1], p[2], n);
                else
                    k_nc_tp3_gather<false><<<(n/4+255)/256, 256, 0, stream(c)>>>(buf[c], p[0], p[1], p[2], n);
            }
            return;
        }
        const size_t bytes = n * sizeof(float);
        for (int c : {0, 2}) {
            on(c);
            NC_CHECK(hipMemcpyAsync(bulk_host + c * bulk_max, buf[c], bytes, hipMemcpyDeviceToHost, stream(c)));
        }
        for (int c : {0, 2}) {
            on(c);
            NC_CHECK(hipStreamSynchronize(stream(c)));
        }
        on(1);
        k_nc_bulk_sum<<<(n/4 + 255) / 256, 256, 0, stream(1)>>>(
            (float4 *) buf[1], (float4 *) bulk, n/4, bulk_max/4);
        NC_CHECK(hipStreamSynchronize(stream(1)));
        for (int c : {0, 2}) {
            on(c);
            NC_CHECK(hipMemcpyAsync(buf[c], bulk_host + bulk_max, bytes, hipMemcpyHostToDevice, stream(c)));
        }
    }
#endif

    // All-reduce sum across TP cards: zero-host-sync 2-hop P2P kernel for both decode & prefill!
    void all_reduce(float * buf[TP], float * tmp[TP], int n, int * graph_ar_idx = nullptr, bool use_ar_stream = false) {
        if constexpr (TP == 4) {
            if (qz_link == QZ_LINK_P2P && (n & 7) == 0 && n <= M_MAX * hp.n_embd) {
                const uint32_t seq_off = graph_ar_idx ? (uint32_t) (++(*graph_ar_idx)) : (++ar_seq);
                const int sl = (int) (seq_off & 1u);
                if (n <= hp.n_embd) {
                    for (int c = 0; c < 4; ++c) {
                        on(c);
                        hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                        const uint32_t * base_d = graph_ar_idx ? (const uint32_t *) (C[c].meta_d + 2) : nullptr;
                        k_nc_p2p_allreduce_tp4<<<1, 256, 0, st>>>(
                            buf[c], C[c].ar_in[0][sl], C[c].ar_in[1][sl],
                            C[c].ar_flag[0][sl], C[c].ar_flag[1][sl],
                            C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl],
                            C[c ^ 2].ar_in[1][sl], C[c ^ 2].ar_flag[1][sl],
                            n, base_d, seq_off);
                    }
                } else if ((n & 127) == 0 && n >= 64 * hp.n_embd) {
                    // Hardware SDMA 4-hop Q4_0 Reduce-Scatter + All-Gather using fastest links c^1 (6.6 GB/s) & c^3 (5.0 GB/s)!
                    // Parity half my_h = (c&1)^((c>>1)&1) pairs {0,1}&{2,3} on c^1, then {0,3}&{1,2} on c^3!
                    const int s4 = (int) (seq_off & 3u);
                    const int q = n >> 2;
                    const int h_n = n >> 1;
                    const size_t q_bytes = (size_t) (q >> 1) + (size_t) (q >> 5) * sizeof(__half);
                    const size_t h_bytes = (size_t) (h_n >> 1) + (size_t) (h_n >> 5) * sizeof(__half);
                    const int gb_h = ((h_n >> 5) + 7) / 8;
                    const int gb_q = ((q >> 5) + 7) / 8;
                    // Hop 1 (RS along c^1): send peer's half (0.50 N)
                    for (int c = 0; c < 4; ++c) {
                        on(c);
                        hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                        const int peer_h = ((c & 1) ^ ((c >> 1) & 1)) ^ 1;
                        k_nc_q4_pack<<<gb_h, 256, 0, st>>>(buf[c] + (size_t) peer_h * h_n, C[c].sdma_out, h_n);
                        NC_CHECK(hipMemcpyAsync(C[c ^ 1].sdma_in[0][s4], C[c].sdma_out, h_bytes, hipMemcpyDeviceToDevice, st));
                        NC_CHECK(hipEventRecord(C[c].ev_ar[0][s4], st));
                    }
                    // Hop 2 (RS along c^3): fused add into my_h + pack peer's quarter (0.25 N) in ONE kernel!
                    for (int c = 0; c < 4; ++c) {
                        on(c);
                        hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                        const int my_h = (c & 1) ^ ((c >> 1) & 1);
                        const int pack_hi = (((c >> 1) & 1) ^ 1);
                        NC_CHECK(hipStreamWaitEvent(st, C[c ^ 1].ev_ar[0][s4], 0));
                        k_nc_q4_add_pack_quarter<<<gb_h, 256, 0, st>>>(
                            buf[c] + (size_t) my_h * h_n, C[c].sdma_in[0][s4], C[c].sdma_out, h_n, pack_hi);
                        NC_CHECK(hipMemcpyAsync(C[c ^ 3].sdma_in[1][s4], C[c].sdma_out, q_bytes, hipMemcpyDeviceToDevice, st));
                        NC_CHECK(hipEventRecord(C[c].ev_ar[1][s4], st));
                    }
                    // Hop 3 (AG along c^3): add+repack my complete quarter (0.25 N) -> c^3
                    for (int c = 0; c < 4; ++c) {
                        on(c);
                        hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                        const int my_h = (c & 1) ^ ((c >> 1) & 1);
                        const int my_q = my_h * 2 + ((c >> 1) & 1);
                        NC_CHECK(hipStreamWaitEvent(st, C[c ^ 3].ev_ar[1][s4], 0));
                        k_nc_q4_add_repack<<<gb_q, 256, 0, st>>>(buf[c] + (size_t) my_q * q, C[c].sdma_in[1][s4], C[c].sdma_out, q);
                        NC_CHECK(hipMemcpyAsync(C[c ^ 3].sdma_in[2][s4], C[c].sdma_out, q_bytes, hipMemcpyDeviceToDevice, st));
                        NC_CHECK(hipEventRecord(C[c].ev_ar[2][s4], st));
                    }
                    // Hop 4 (AG along c^1): send my_q (already packed in sdma_out!) & peer_q (already packed in sdma_in[2]!) directly -> 0 repack!
                    for (int c = 0; c < 4; ++c) {
                        on(c);
                        hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                        const int my_h = (c & 1) ^ ((c >> 1) & 1);
                        const int my_hi = (c >> 1) & 1;
                        const int peer_q = my_h * 2 + (my_hi ^ 1);
                        NC_CHECK(hipStreamWaitEvent(st, C[c ^ 3].ev_ar[2][s4], 0));
                        const size_t my_off   = my_hi ? q_bytes : 0;
                        const size_t peer_off = my_hi ? 0 : q_bytes;
                        NC_CHECK(hipMemcpyAsync(C[c ^ 1].sdma_in[3][s4] + my_off,   C[c].sdma_out,        q_bytes, hipMemcpyDeviceToDevice, st));
                        NC_CHECK(hipMemcpyAsync(C[c ^ 1].sdma_in[3][s4] + peer_off, C[c].sdma_in[2][s4],  q_bytes, hipMemcpyDeviceToDevice, st));
                        NC_CHECK(hipEventRecord(C[c].ev_ar[3][s4], st));
                        k_nc_q4_unpack<<<gb_q, 256, 0, st>>>(buf[c] + (size_t) peer_q * q, C[c].sdma_in[2][s4], q);
                    }
                    for (int c = 0; c < 4; ++c) {
                        on(c);
                        hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                        const int peer_h = ((c & 1) ^ ((c >> 1) & 1)) ^ 1;
                        NC_CHECK(hipStreamWaitEvent(st, C[c ^ 1].ev_ar[3][s4], 0));
                        k_nc_q4_unpack<<<gb_q, 256, 0, st>>>(buf[c] + (size_t) (peer_h * 2 + 0) * q, C[c].sdma_in[3][s4],           q);
                        k_nc_q4_unpack<<<gb_q, 256, 0, st>>>(buf[c] + (size_t) (peer_h * 2 + 1) * q, C[c].sdma_in[3][s4] + q_bytes, q);
                    }
                } else if ((n & 31) == 0) {
                    // Hardware SDMA 2-hop Q4_0 All-Reduce (10-12 GB/s full 256B PCIe Gen3 TLPs, zero host sync!)
                    const int s4 = (int) (seq_off & 3u);
                    const size_t q4_bytes = (size_t) (n >> 1) + (size_t) (n >> 5) * sizeof(__half);
                    const int nblk = n >> 5;
                    const int gb = (nblk + 7) / 8;
                    for (int c = 0; c < 4; ++c) {
                        on(c);
                        hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                        k_nc_q4_pack<<<gb, 256, 0, st>>>(buf[c], C[c].sdma_out, n);
                        NC_CHECK(hipMemcpyAsync(C[c ^ 1].sdma_in[0][s4], C[c].sdma_out, q4_bytes, hipMemcpyDeviceToDevice, st));
                        NC_CHECK(hipEventRecord(C[c].ev_ar[0][s4], st));
                    }
                    for (int c = 0; c < 4; ++c) {
                        on(c);
                        hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                        NC_CHECK(hipStreamWaitEvent(st, C[c ^ 1].ev_ar[0][s4], 0));
                        k_nc_q4_add_repack<<<gb, 256, 0, st>>>(buf[c], C[c].sdma_in[0][s4], C[c].sdma_out, n);
                        NC_CHECK(hipMemcpyAsync(C[c ^ 2].sdma_in[1][s4], C[c].sdma_out, q4_bytes, hipMemcpyDeviceToDevice, st));
                        NC_CHECK(hipEventRecord(C[c].ev_ar[1][s4], st));
                    }
                    for (int c = 0; c < 4; ++c) {
                        on(c);
                        hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                        NC_CHECK(hipStreamWaitEvent(st, C[c ^ 2].ev_ar[1][s4], 0));
                        k_nc_q4_add<<<gb, 256, 0, st>>>(buf[c], C[c].sdma_in[1][s4], n);
                    }
                } else {
                    const int nb = std::min(32, std::max(1, (n >> 3) / 128));
                    for (int c = 0; c < 4; ++c) {
                        on(c);
                        hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                        k_nc_p2p_allreduce_prefill_tp4<<<nb, 256, 0, st>>>(
                            buf[c], C[c].ar_in[0][sl], C[c].ar_in[1][sl],
                            C[c].ar_flag[0][sl], C[c].ar_flag[1][sl],
                            C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl],
                            C[c ^ 2].ar_in[1][sl], C[c ^ 2].ar_flag[1][sl],
                            n, seq_off);
                    }
                }
                return;
            }
        }
#if QZ_NC == 3
        if (bulk && n <= bulk_max && n % 4 == 0) {
            bulk_sum(buf, tmp, n, use_ar_stream);
            return;
        }
#endif
        const size_t bytes = (size_t) n * sizeof(float);
        if (qz_link == QZ_LINK_HOST) {
            // Each D2H precedes the matching H2D. Card 0's stream serializes
            // tmp reuse and publishes the sum only after the last add.
            on(0);
            for (int c = 1; c < TP; ++c) {
                NC_CHECK(qz_xcopy(tmp[0], 0, C[0].st, buf[c], c, C[c].st, bytes));
                k_nc_add_inplace<<<(n + 255) / 256, 256, 0, C[0].st>>>(buf[0], tmp[0], n);
            }
            for (int c = 1; c < TP; ++c)
                NC_CHECK(qz_xcopy(buf[c], c, C[c].st, buf[0], 0, C[0].st, bytes));
            return;
        }
        for (int c = 0; c < TP; ++c) { on(c); NC_CHECK(hipStreamSynchronize(C[c].st)); }
        // Sum all cards into card 0, then broadcast to cards 1..TP-1
        on(0);
        for (int c = 1; c < TP; ++c) {
            NC_CHECK(hipMemcpyPeerAsync(tmp[0], C[0].dev, buf[c], C[c].dev, bytes, C[0].st));
            k_nc_add_inplace<<<(n + 255) / 256, 256, 0, C[0].st>>>(buf[0], tmp[0], n);
        }
        NC_CHECK(hipStreamSynchronize(C[0].st));
        for (int c = 1; c < TP; ++c) {
            on(c);
            NC_CHECK(hipMemcpyPeerAsync(buf[c], C[c].dev, buf[0], C[0].dev, bytes, C[c].st));
        }
        for (int c = 1; c < TP; ++c) { on(c); NC_CHECK(hipStreamSynchronize(C[c].st)); }
    }

    // Fused TP4 fast c^1/c^3 FP16 P2P All-Reduce + 3-stream HC write + fused next HC read(s) & RMSNorm
    void all_reduce_hc_write(int il, bool is_ffn, int & ar_idx, bool use_q8 = true, bool write_f32 = false) {
        if constexpr (TP == 4) {
            const uint32_t seq_off = (uint32_t) (++ar_idx);
            const int sl = (int) (seq_off & 1u);
            const bool has_ffn = C[0].ly[il].has_ffn;
            const bool to_ffn = (!is_ffn && has_ffn);
            const bool to_next_layer = (!to_ffn && (il + 1 < hp.n_layer));
            const bool to_head = (!to_ffn && (il + 1 == hp.n_layer));
            for (int c = 0; c < 4; ++c) {
                on(c);
                auto & K = C[c];
                const auto & l = K.ly[il];
                const float * nw0_hc = nullptr, * nw0_rms = nullptr; float * out0 = nullptr;
                const float * nw1_hc = nullptr, * nw1_rms = nullptr; float * out1 = nullptr;
                if (to_ffn) {
                    nw0_hc = l.hc_ffn_read; nw0_rms = l.ffn_norm; out0 = write_f32 ? K.cur : nullptr;
                } else if (to_next_layer) {
                    const auto & ln = K.ly[il + 1];
                    nw0_hc = ln.hc_attn_read; nw0_rms = ln.attn_norm; out0 = write_f32 ? K.cur : nullptr;
                    if (ln.hc_moe_read) {
                        nw1_hc = ln.hc_moe_read; nw1_rms = ln.ffn_pre_exp_norm; out1 = write_f32 ? K.shortcut : nullptr;
                    }
                } else if (to_head) {
                    nw0_hc = K.hc_head_read; nw0_rms = K.output_norm; out0 = write_f32 ? K.cur : nullptr;
                }
                const bool q8_on = use_q8 && (K.out_qv != nullptr);
                k_nc_dec_p2p_ar_hc_write<<<1, 384, 0, K.st>>>(
                    K.upd, K.streams,
                    is_ffn ? l.hc_ffn_mix : l.hc_attn_mix,
                    is_ffn ? l.hc_ffn_write : l.hc_attn_write,
                    K.ar_in[0][sl], K.ar_in[1][sl],
                    K.ar_flag[0][sl], K.ar_flag[1][sl],
                    C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl],
                    C[c ^ 3].ar_in[1][sl], C[c ^ 3].ar_flag[1][sl],
                    hp.n_embd, (const uint32_t *) (K.meta_d + 2), seq_off,
                    nw0_hc, nw0_rms, out0,
                    nw1_hc, nw1_rms, out1,
                    hp.rms_eps,
                    q8_on ? K.aq_cur : nullptr, q8_on ? K.as_cur : nullptr,
                    q8_on ? K.aq_sh  : nullptr, q8_on ? K.as_sh  : nullptr);
            }
        }
    }

    // Fused TP4 fast c^1/c^3 FP16 P2P All-Reduce + RMSNorm for MoE routed[768] -> K.latent[768] (overlapped on st_ar!)
    void all_reduce_rmsnorm(int il, int & ar_idx, bool on_ar_stream = false) {
        if constexpr (TP == 4) {
            const uint32_t seq_off = (uint32_t) (++ar_idx);
            const int sl = (int) (seq_off & 1u);
            for (int c = 0; c < 4; ++c) {
                on(c);
                auto & K = C[c];
                const auto & l = K.ly[il];
                hipStream_t st = on_ar_stream ? K.st_ar : K.st;
                k_nc_dec_p2p_ar_rmsnorm<<<1, 256, 0, st>>>(
                    K.routed, l.ffn_routed_norm, K.latent,
                    K.ar_in[0][sl], K.ar_in[1][sl],
                    K.ar_flag[0][sl], K.ar_flag[1][sl],
                    C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl],
                    C[c ^ 3].ar_in[1][sl], C[c ^ 3].ar_flag[1][sl],
                    hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), seq_off);
            }
        }
    }

    // Enqueue one full m=1 Single-Stream Zero-Spill Decode Step into C[0..TP-1].st (captured into HIP Graph).
    void enqueue_dense_decode_step(bool use_q8_override = true, bool use_q8_rtr = true, bool sparse = false) {
        const int D = hp.n_embd;
        const size_t lat_q_off = (size_t) M_MAX * hp.moe_latent;
        const size_t lat_s_off = lat_q_off >> 5;
        const bool use_q8 = (C[0].out_qv != nullptr) && use_q8_override;
        int ar_idx = 0;
        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            const auto & l0 = K.ly[0];
            k_nc_embd_init_bf16<<<1, 256, 0, K.st>>>((const uint16_t *) K.tok_embd.v, K.meta_d, K.streams, D, 1);
            if (l0.hc_moe_read) {
                k_nc_hc_read2_rmsnorm<<<1, 256, 0, K.st>>>(
                    K.streams, l0.hc_attn_read, l0.attn_norm, K.cur,
                    l0.hc_moe_read, l0.ffn_pre_exp_norm, K.shortcut, D, hp.rms_eps, 1);
                if (use_q8) {
                    k_nc_quant_q8<<<((D / 32) + 7) / 8, 256, 0, K.st>>>(K.cur, K.aq_cur, K.as_cur, D, 1);
                    k_nc_quant_q8<<<((D / 32) + 7) / 8, 256, 0, K.st>>>(K.shortcut, K.aq_sh, K.as_sh, D, 1);
                }
            } else {
                k_nc_hc_read_rmsnorm<<<1, 256, 0, K.st>>>(K.streams, l0.hc_attn_read, l0.attn_norm, K.cur, D, hp.rms_eps, 1);
                if (use_q8) {
                    k_nc_quant_q8<<<((D / 32) + 7) / 8, 256, 0, K.st>>>(K.cur, K.aq_cur, K.as_cur, D, 1);
                }
            }
        }
        for (int il = 0; il < hp.n_layer; ++il) {
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                const auto & l = K.ly[il];
                if (l.is_recr) {
                    const int n_raw = l.wq.N + l.wk.N + l.wv.N + l.wg.N + l.ssm_alpha.N + l.ssm_beta.N;
                    if (use_q8 && l.w_qkvgab_qv && l.wo_qv) {
                        k_nc_dec_gdp_in_q8_rpb4<<<(n_raw + 3) / 4, 256, 0, K.st>>>(
                            K.aq_cur, K.as_cur, l.w_qkvgab_qv, l.w_qkvgab_qs, D,
                            K.q_buf, l.wq.N, K.k_buf, l.wk.N, K.v_buf, l.wv.N,
                            K.g_buf, l.wg.N, K.ssm_g, l.ssm_alpha.N, K.ssm_b, l.ssm_beta.N);
                        k_nc_dec_gdp_conv_scan6<<<h_ssm_loc, 512, 0, K.st>>>(
                            K.q_buf, K.k_buf, K.v_buf, K.g_buf, l.ssm_conv1d, K.conv_hist[il],
                            l.ssm_dt_b, l.ssm_a, l.ssm_norm, K.ssm_g, K.ssm_b, K.ssm_st[il],
                            K.aq_sh_mid, K.as_sh_mid, h_ssm_loc, hp.ssm_decay_min, hp.rms_eps);
                        k_nc_dec_gemv_q8_k32_rpb8<false><<<(D + 7) / 8, 256, 0, K.st>>>(
                            K.aq_sh_mid, K.as_sh_mid, l.wo_qv, l.wo_qs, K.upd, h_ssm_loc * 64, D);
                    } else {
                        k_nc_dec_gdp_in_f16<<<(n_raw + 15) / 16, 256, 0, K.st>>>(
                            K.cur, (const uint16_t *) l.w_qkvgab, D,
                            K.q_buf, l.wq.N, K.k_buf, l.wk.N, K.v_buf, l.wv.N,
                            K.g_buf, l.wg.N, K.ssm_g, l.ssm_alpha.N, K.ssm_b, l.ssm_beta.N);
                        k_nc_dec_gdp_conv_l2<<<h_ssm_loc, 256, 0, K.st>>>(
                            K.q_buf, K.k_buf, K.v_buf, l.ssm_conv1d, K.conv_hist[il],
                            l.ssm_dt_b, l.ssm_a, K.conv_out, K.ssm_g, K.ssm_b, h_ssm_loc, hp.ssm_decay_min);
                        k_nc_dec_gdp_scan192<<<h_ssm_loc * 32, 64, 0, K.st>>>(
                            K.conv_out, K.ssm_g, K.ssm_b, K.ssm_st[il], K.attn_out, h_ssm_loc);
                        k_nc_dec_gdp_wo_f16<<<D / 8, 256, 0, K.st>>>(
                            K.attn_out, K.g_buf, l.ssm_norm, (const uint16_t *) l.wo.v, K.upd,
                            h_ssm_loc, D, hp.rms_eps);
                    }
                } else {
                    if (use_q8 && l.wq_qv && l.wk_qv && l.wv_qv && l.ik_qv && l.wo_qv && hp.head_dim == 256 && hp.idx_head_dim == 128) {
                        const int n_att = l.wq.N + l.wk.N + l.wv.N + l.idx_k.N;
                        k_nc_dec_att_qkv_q8_rpb4<<<(n_att + 3) / 4, 256, 0, K.st>>>(
                            K.aq_cur, K.as_cur, D,
                            l.wq_qv, l.wq_qs, K.q_buf, l.wq.N,
                            l.wk_qv, l.wk_qs, K.k_buf, l.wk.N,
                            l.wv_qv, l.wv_qs, K.v_buf, l.wv.N,
                            l.ik_qv, l.ik_qs, K.idx_k, l.idx_k.N);
                        if (sparse) {
                            const float idx_scale = 1.0f / std::sqrt((float) (hp.idx_n_head * hp.idx_head_dim));
                            k_nc_layernorm<<<1, 256, 0, K.st>>>(K.cur, l.idx_q_norm, l.idx_q_norm_b, K.idx_tmp, D, hp.ln_eps, 1);
                            if (l.idx_q_b.type == GGML_TYPE_F16)
                                k_nc_dec_gemv_f16_lds<false, false><<<(l.idx_q_b.N + 15) / 16, 256, 0, K.st>>>(
                                    K.idx_tmp, (const uint16_t *) l.idx_q_b.v, K.idx_q, D, l.idx_q_b.N);
                            else
                                gemm(c, K.idx_tmp, l.idx_q_b, K.idx_q, 1);
                            gemm(c, K.cur, l.idx_proj, K.idx_w, 1, idx_scale);
                            k_nc_layernorm<<<1, 256, 0, K.st>>>(K.idx_k, l.idx_k_norm, l.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, 1);
                            k_nc_kv_store<<<1, 256, 0, K.st>>>(K.k_buf, K.v_buf, K.idx_k, K.kc[il], K.vc[il], K.ikc[il], 0, K.meta_d + 1, hp.head_dim, hp.idx_head_dim, 1, K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il]);
                            uint32_t * g_hist1 = (uint32_t *) K.attn_out;
                            uint32_t * g_hist2 = g_hist1 + 4096;
                            uint32_t * g_meta  = g_hist1 + 8192;
                            k_nc_dec_zero_u32<<<33, 256, 0, K.st>>>(g_hist1, 8196);
                            k_nc_dec_dsa_score_m1<<<256, 256, 0, K.st>>>(K.idx_q, K.idx_w, K.ikc_q8[il], K.ikc_qs[il], K.dsa_scores, g_hist1, K.meta_d + 1);
                            k_nc_dec_dsa_find_cut<<<1, 512, 0, K.st>>>(g_hist1, g_meta, 0, hp.idx_top_k);
                            k_nc_dec_dsa_topk_p2<<<64, 256, 0, K.st>>>(K.dsa_scores, K.dsa_sel, g_hist2, g_meta, K.meta_d + 1, hp.idx_top_k);
                            k_nc_dec_dsa_find_cut<<<1, 512, 0, K.st>>>(g_hist2, g_meta, 1, hp.idx_top_k);
                            k_nc_dec_dsa_topk_p3<<<64, 256, 0, K.st>>>(K.dsa_scores, K.dsa_sel, g_meta, K.meta_d + 1, hp.idx_top_k, 0);
                            k_nc_dec_dsa_topk_p3<<<64, 256, 0, K.st>>>(K.dsa_scores, K.dsa_sel, g_meta, K.meta_d + 1, hp.idx_top_k, 1);
                            k_nc_dec_mqa_splitk_part<<<dim3(h_att_loc, 16), 256, 0, K.st>>>(
                                K.q_buf, K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], K.dsa_sel, K.attn_out, K.meta_d + 1, hp.idx_top_k);
                            k_nc_dec_mqa_splitk_red_q8<<<h_att_loc, 256, 0, K.st>>>(
                                K.attn_out, K.aq_sh_mid, K.as_sh_mid);
                        } else {
                            k_nc_dec_mqa_fused_q8<<<h_att_loc, 256, 0, K.st>>>(
                                K.q_buf, K.k_buf, K.v_buf, K.idx_k, l.idx_k_norm, l.idx_k_norm_b,
                                K.kc[il], K.vc[il], K.ikc[il], K.aq_sh_mid, K.as_sh_mid, K.meta_d + 1, hp.ln_eps,
                                nullptr, hp.idx_top_k, K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il]);
                        }
                        k_nc_dec_gemv_q8_rpb4<false><<<(D + 3) / 4, 256, 0, K.st>>>(
                            K.aq_sh_mid, K.as_sh_mid, l.wo_qv, l.wo_qs, K.upd, l.wo.K, D);
                    } else {
                        const int n_att = l.wq.N + l.wk.N + l.wv.N + l.idx_k.N + l.idx_proj.N;
                        const float idx_scale = 1.0f / std::sqrt((float) (hp.idx_n_head * hp.idx_head_dim));
                        k_nc_dec_att_qkv_f16<<<(n_att + 15) / 16, 256, 0, K.st>>>(
                            K.cur, D,
                            (const uint16_t *) l.wq.v, K.q_buf, l.wq.N,
                            (const uint16_t *) l.wk.v, K.k_buf, l.wk.N,
                            (const uint16_t *) l.wv.v, K.v_buf, l.wv.N,
                            (const uint16_t *) l.idx_k.v, K.idx_k, l.idx_k.N,
                            (const uint16_t *) l.idx_proj.v, K.idx_w, l.idx_proj.N, idx_scale);
                        k_nc_layernorm<<<1, 256, 0, K.st>>>(K.idx_k, l.idx_k_norm, l.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, 1);
                        k_nc_kv_store<<<1, 256, 0, K.st>>>(K.k_buf, K.v_buf, K.idx_k, K.kc[il], K.vc[il], K.ikc[il], 0, K.meta_d + 1, hp.head_dim, hp.idx_head_dim, 1, K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il]);
                        k_nc_mqa_attn<<<dim3(h_att_loc, 1), 64, 0, K.st>>>(
                            K.q_buf, K.kc[il], K.vc[il], nullptr, K.attn_out, 0, K.meta_d + 1, h_att_loc, hp.idx_top_k, 1,
                            K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il]);
                        k_nc_dec_gemv_f16_lds<false, false><<<(D + 15) / 16, 256, 0, K.st>>>(
                            K.attn_out, (const uint16_t *) l.wo.v, K.upd, l.wo.K, D);
                    }
                }
            }
            const bool next_is_att = (il + 1 < hp.n_layer && !C[0].ly[il + 1].is_recr);
            const bool write_f32 = (!use_q8 || !use_q8_rtr) || (sparse && next_is_att);
            all_reduce_hc_write(il, false, ar_idx, use_q8, write_f32);
            if (!C[0].ly[il].has_ffn) continue;
            if (!C[0].ly[il].is_moe) {
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    auto & K = C[c];
                    const auto & l = K.ly[il];
                    if (use_q8 && l.ffn_up_qv && l.ffn_dn_qv) {
                        k_nc_dec_gemv_q8_act_rpb4<false, true><<<(l.ffn_up.N + 3) / 4, 256, 0, K.st>>>(
                            K.aq_cur, K.as_cur, l.ffn_up_qv, l.ffn_up_qs, K.ffn_mid, D, l.ffn_up.N);
                        k_nc_quant_q8<<<((l.ffn_up.N / 32) + 7) / 8, 256, 0, K.st>>>(K.ffn_mid, K.aq_sh_mid, K.as_sh_mid, l.ffn_up.N, 1);
                        k_nc_dec_gemv_q8_rpb4<false><<<(D + 3) / 4, 256, 0, K.st>>>(
                            K.aq_sh_mid, K.as_sh_mid, l.ffn_dn_qv, l.ffn_dn_qs, K.upd, l.ffn_down.K, D);
                    } else {
                        k_nc_dec_gemv_f16_lds<false, true><<<(l.ffn_up.N + 15) / 16, 256, 0, K.st>>>(
                            K.cur, (const uint16_t *) l.ffn_up.v, K.ffn_mid, D, l.ffn_up.N);
                        k_nc_dec_gemv_f16_lds<false, false><<<(D + 15) / 16, 256, 0, K.st>>>(
                            K.ffn_mid, (const uint16_t *) l.ffn_down.v, K.upd, l.ffn_down.K, D);
                    }
                }
                all_reduce_hc_write(il, true, ar_idx, use_q8, write_f32);
            } else {
                const int fl = hp.n_ff_exp[il] / TP;
                const int dl = hp.moe_latent / TP;
                const bool q8_moe = (use_q8 && C[0].ly[il].rtr_qv && C[0].ly[il].lat_dn_qv &&
                                     C[0].ly[il].sh_up_qv && C[0].ly[il].sh_dn_qv && C[0].ly[il].lat_up_qv);
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    auto & K = C[c];
                    const auto & l = K.ly[il];
                    if (q8_moe && use_q8_rtr) {
                        k_nc_dec_moe_p1_q8_rpb4<<<(hp.n_expert + hp.moe_latent + fl + 3) / 4, 256, 0, K.st>>>(
                            K.aq_sh, K.as_sh, K.aq_cur, K.as_cur,
                            l.rtr_qv, l.rtr_qs, l.lat_dn_qv, l.lat_dn_qs, l.sh_up_qv, l.sh_up_qs,
                            K.router_lg, K.latent, K.ffn_mid, D, hp.n_expert, hp.moe_latent, fl);
                    } else if (q8_moe) {
                        k_nc_dec_moe_p1_q8<<<(hp.n_expert + hp.moe_latent + fl + 15) / 16, 256, 0, K.st>>>(
                            K.shortcut, K.cur,
                            (const uint16_t *) l.ffn_gate_inp_f16,
                            l.lat_dn_qv, l.lat_dn_qs, l.sh_up_qv, l.sh_up_qs,
                            K.router_lg, K.latent, K.ffn_mid, D, hp.n_expert, hp.moe_latent, fl);
                    } else {
                        k_nc_dec_moe_p1_f16<<<(hp.n_expert + hp.moe_latent + fl + 15) / 16, 256, 0, K.st>>>(
                            K.shortcut, K.cur,
                            (const uint16_t *) l.ffn_gate_inp_f16,
                            (const uint16_t *) l.ffn_latent_down.v,
                            (const uint16_t *) l.ffn_up_shexp.v,
                            K.router_lg, K.latent, K.ffn_mid, D, hp.n_expert, hp.moe_latent, fl);
                    }
                    k_nc_dec_moe_router_quant<<<1, 256, 0, K.st>>>(
                        K.router_lg, l.ffn_exp_probs_b, K.latent,
                        K.exp_ids, K.exp_wts, K.aq, K.as, K.routed,
                        hp.n_expert, hp.n_expert_used, hp.moe_latent,
                        hp.expert_scale, hp.expert_norm ? 1 : 0, hp.router_bias_on_logits ? 1 : 0,
                        q8_moe ? K.ffn_mid : nullptr, q8_moe ? K.aq_sh_mid : nullptr, q8_moe ? K.as_sh_mid : nullptr, fl);
                    k_nc_dec_moe_up_mxfp4<<<(fl / 32) * hp.n_expert_used, 256, 0, K.st>>>(
                        K.aq, K.as,
                        (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                        K.exp_ids, K.aq + lat_q_off, K.as + lat_s_off, hp.moe_latent, fl);
                    k_nc_dec_moe_dn_mxfp4_v2<2><<<(hp.moe_latent / 8) * 2, 256, 0, K.st>>>(
                        K.aq + lat_q_off, K.as + lat_s_off,
                        (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                        K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used);
                    if (!q8_moe) {
                        k_nc_dec_gemv_f16_lds<false, false><<<(D + 15) / 16, 256, 0, K.st>>>(
                            K.ffn_mid, (const uint16_t *) l.ffn_down_shexp.v, K.upd, fl, D);
                    }
                }
                const uint32_t seq_off = (uint32_t) (++ar_idx);
                const int sl = (int) (seq_off & 1u);
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    auto & K = C[c];
                    const auto & l = K.ly[il];
                    if (q8_moe) {
                        // Single-stream fused ar_r (bid==0) || shexp_dn Q8_0 (bid=1..D/4) — 0 cross-stream events!
                        k_nc_dec_ar_r_shexp_dn_q8<<<1 + (D + 3) / 4, 256, 0, K.st>>>(
                            K.routed, l.ffn_routed_norm, K.latent,
                            K.ar_in[0][sl], K.ar_in[1][sl], K.ar_flag[0][sl], K.ar_flag[1][sl],
                            C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl],
                            C[c ^ 3].ar_in[1][sl], C[c ^ 3].ar_flag[1][sl],
                            hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), seq_off, K.aq, K.as,
                            K.aq_sh_mid, K.as_sh_mid, l.sh_dn_qv, l.sh_dn_qs, K.upd, fl, D);
                        k_nc_dec_gemv_q8_k32_rpb8<true><<<(D + 7) / 8, 256, 0, K.st>>>(
                            K.aq + c * dl, K.as + c * (dl / 32), l.lat_up_qv, l.lat_up_qs, K.upd, dl, D);
                    } else {
                        k_nc_dec_p2p_ar_rmsnorm<<<1, 256, 0, K.st>>>(
                            K.routed, l.ffn_routed_norm, K.latent,
                            K.ar_in[0][sl], K.ar_in[1][sl], K.ar_flag[0][sl], K.ar_flag[1][sl],
                            C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl],
                            C[c ^ 3].ar_in[1][sl], C[c ^ 3].ar_flag[1][sl],
                            hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), seq_off);
                        k_nc_dec_gemv_f16_k32<true><<<(D + 7) / 8, 256, 0, K.st>>>(
                            K.latent + c * dl, (const uint16_t *) l.ffn_latent_up.v, K.upd, dl, D);
                    }
                }
                all_reduce_hc_write(il, true, ar_idx, use_q8, write_f32);
            }
        }
        // Final LM Head (0-LDS pre-quantized Q8_0 or FP16!)
        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            const int valid = std::min(nvl, std::max(0, hp.n_vocab - c * nvl));
            const int n_blk = (valid + 31) / 32;
            if (use_q8 && K.out_qv) {
                k_nc_lm_head_q8_preq_argmax<<<n_blk, 256, 0, K.st>>>(
                    K.aq_cur, K.as_cur, K.out_qv, K.out_qs,
                    K.logits, (int32_t *) (K.logits + n_blk),
                    D, valid, c * nvl);
            } else {
                k_nc_lm_head_f16_blk_argmax<<<n_blk, 256, 0, K.st>>>(
                    K.cur, (const uint16_t *) K.output.v,
                    K.logits, (int32_t *) (K.logits + n_blk),
                    D, valid, c * nvl);
            }
            k_nc_argmax_reduce<<<1, 256, 0, K.st>>>(
                K.logits, (const int32_t *) (K.logits + n_blk), n_blk,
                K.argmax_v, K.argmax_i);
            NC_CHECK(hipMemcpyAsync(K.argmax_vh, K.argmax_v, sizeof(float), hipMemcpyDeviceToHost, K.st));
            NC_CHECK(hipMemcpyAsync(K.argmax_ih, K.argmax_i, sizeof(int32_t), hipMemcpyDeviceToHost, K.st));
        }
    }

    int dec_graph_mode = -1;
    int run_decode_graph(int32_t tok, int p0, int mode = 0) {
        if (!C[0].dec_exec || dec_graph_mode != mode) {
            for (int c = 0; c < TP; ++c) {
                on(c);
                if (C[c].dec_exec) { (void) hipGraphExecDestroy(C[c].dec_exec); C[c].dec_exec = nullptr; }
                NC_CHECK(hipStreamBeginCapture(C[c].st, hipStreamCaptureModeRelaxed));
            }
            enqueue_dense_decode_step(mode != 1, mode == 0 || mode == 3, mode == 3);
            for (int c = 0; c < TP; ++c) {
                on(c);
                hipGraph_t g = nullptr;
                NC_CHECK(hipStreamEndCapture(C[c].st, &g));
                NC_CHECK(hipGraphInstantiate(&C[c].dec_exec, g, nullptr, nullptr, 0));
                NC_CHECK(hipGraphDestroy(g));
            }
            dec_graph_mode = mode;
        }
        const uint32_t base = ar_seq;
        ar_seq = base + 256u;
        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            K.meta_h[0] = tok;
            K.meta_h[1] = p0;
            K.meta_h[2] = (int32_t) base;
            NC_CHECK(hipMemcpyAsync(K.meta_d, K.meta_h, 3 * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
            NC_CHECK(hipGraphLaunch(K.dec_exec, K.st));
        }
        pos_cur = p0 + 1;
        int win = 0;
        for (int c = 0; c < TP; ++c) {
            on(c);
            NC_CHECK(hipStreamSynchronize(C[c].st));
            if (c > 0 && (C[c].argmax_vh[0] > C[win].argmax_vh[0] ||
                          (C[c].argmax_vh[0] == C[win].argmax_vh[0] && C[c].argmax_ih[0] < C[win].argmax_ih[0])))
                win = c;
        }
        static bool cy_prof_dumped = false;
        if (!cy_prof_dumped && p0 == 45 && getenv("QZ_NC_PROF")) {
            cy_prof_dumped = true;
            uint64_t cy[16] = {};
            on(0);
            NC_CHECK(hipMemcpy(cy, C[0].prof_cy_d, 16 * sizeof(uint64_t), hipMemcpyDeviceToHost));
            uint64_t tot = 0; for (int i = 0; i < 14; ++i) tot += cy[i];
            if (tot > 0) {
                // Convert clock64 ticks to percentage & approx ms (MI50 sclk ~1.725 GHz -> 1.725e6 ticks/ms)
                const double div = 1.725e6;
                fprintf(stderr,
                    "nc_cy_prof pos=45 tot=%.2fms | hc=%.2f gdp_mv=%.2f gdp_op=%.2f gdp_wo=%.2f att=%.2f ar_mix=%.2f "
                    "moe_p1=%.2f moe_p2=%.2f moe_up=%.2f moe_p3=%.2f ar_r=%.2f lat_up=%.2f ar_ffn=%.2f head=%.2f\n",
                    tot/div, cy[0]/div, cy[1]/div, cy[2]/div, cy[3]/div, cy[4]/div, cy[5]/div,
                    cy[6]/div, cy[7]/div, cy[8]/div, cy[9]/div, cy[10]/div, cy[11]/div, cy[12]/div, cy[13]/div);
            }
        }
        return C[win].argmax_ih[0];
    }

    bool has_mtp() const {
        if constexpr (TP == 3) return load_mtp;
        if constexpr (TP != 4) return false;
        if (qz_link != QZ_LINK_P2P || hp.n_layer_all <= hp.n_layer || !C[0].out_qv || !C[0].rb) return false;
        const auto & ml = C[0].ly[hp.n_layer];
        return ml.eh_proj_qv && ml.wq_qv && ml.wk_qv && ml.wv_qv && ml.wo_qv &&
               ml.rtr_qv && ml.lat_dn_qv && ml.lat_up_qv && ml.sh_up_qv && ml.sh_dn_qv;
    }

    // Populate shifted MTP keys and keep the last hidden state for drafting.
    // Use idle FP16 conversion scratch (12M halves) for up to 512 concatenated
    // rows. TP3's query buffer only fits 256 such rows.
    void prefill_mtp_kv(const int32_t * toks, int m, int p0,
                        const float * const * img_embd = nullptr, bool has_irow = false, int row = 0, nc_sequence *lane = nullptr) {
        if (!has_mtp() || m <= 0) return;
        if (!lane) lane = seq;
        const int D = hp.n_embd;
        const int ml_idx = hp.n_layer;
        const __half ah = __float2half(1.0f), bh = __float2half(0.0f);
        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            const auto & ml = K.ly[ml_idx];
            const float * ie = img_embd ? img_embd[c] : nullptr;
            const int32_t * ir = has_irow ? K.irow_d : nullptr;
            if constexpr (TP == 3)
                k_nc_hc_read_rmsnorm<<<m, 256, 0, K.st>>>(K.streams + (size_t) row * 3 * D, K.hc_head_read, K.output_norm, K.upd, D, hp.rms_eps, m);
            else
                k_nc_hc_read_raw<<<m, 256, 0, K.st>>>(K.streams + (size_t) row * 3 * D, K.hc_head_read, K.upd, D, m);
            // If p0 > 0, populate boundary position p0-1 using saved hidden(K, lane)[0] and toks[0]
            if (p0 > 0 && p0 - 1 < capacity) {
                k_nc_mtp_eh_concat_f16<<<1, 256, 0, K.st>>>(
                    (const uint16_t *) K.tok_embd.v, K.toks_d + row, hidden(K, lane),
                    ml.nextn_enorm, ml.nextn_hnorm, (__half *) K.w_f16, D, hp.rms_eps, 1, ie, ir);
                rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                D, 1, 2 * D, &ah, ml.nextn_eh_proj.v, rocblas_datatype_f16_r, 2 * D,
                                K.w_f16, rocblas_datatype_f16_r, 2 * D, &bh,
                                K.c_f16, rocblas_datatype_f16_r, D, K.c_f16, rocblas_datatype_f16_r, D,
                                rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
                k_nc_f16_to_f32<false><<<((D >> 2) + 255) / 256, 256, 0, K.st>>>(K.c_f16, K.mtp_x, D);
                k_nc_rmsnorm<<<1, 256, 0, K.st>>>(K.mtp_x, ml.attn_norm, K.mtp_x, D, hp.rms_eps, 1);
                gemm(c, K.mtp_x, ml.wk, K.k_buf, 1, 1.0f, false);
                gemm(c, K.mtp_x, ml.wv, K.v_buf, 1, 1.0f, true);
                if (ml.idx_k.v) {
                    gemm(c, K.mtp_x, ml.idx_k, K.idx_k, 1, 1.0f, true);
                    k_nc_layernorm<<<1, 256, 0, K.st>>>(K.idx_k, ml.idx_k_norm, ml.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, 1);
                }
                k_nc_kv_store<<<1, 256, 0, K.st>>>(K.k_buf, K.v_buf, ml.idx_k.v ? K.idx_k : nullptr, K.kc[ml_idx], K.vc[ml_idx], K.ikc[ml_idx], p0 - 1, nullptr, hp.head_dim, hp.idx_head_dim, 1, K.ikc_q8[ml_idx], K.ikc_qs[ml_idx], K.kc_q8[ml_idx], K.kc_qs[ml_idx], K.vc_q8[ml_idx], K.vc_qs[ml_idx], lane ? lane->map[c] : nullptr);
            }
            // Populate positions p0 .. p0 + m - 2 in <=512-row sub-batches
            const int nm = m - 1;
            for (int off = 0; off < nm && p0 + off < capacity; off += 512) {
                const int b = std::min(512, std::min(nm - off, capacity - (p0 + off)));
                k_nc_mtp_eh_concat_f16<<<b, 256, 0, K.st>>>(
                    (const uint16_t *) K.tok_embd.v, K.toks_d + row + 1 + off, K.upd + (size_t) off * D,
                    ml.nextn_enorm, ml.nextn_hnorm, (__half *) K.w_f16, D, hp.rms_eps, b,
                    ie, ir ? (ir + 1 + off) : nullptr);
                rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                D, b, 2 * D, &ah, ml.nextn_eh_proj.v, rocblas_datatype_f16_r, 2 * D,
                                K.w_f16, rocblas_datatype_f16_r, 2 * D, &bh,
                                K.c_f16, rocblas_datatype_f16_r, D, K.c_f16, rocblas_datatype_f16_r, D,
                                rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
                k_nc_f16_to_f32<false><<<(((b * D) >> 2) + 255) / 256, 256, 0, K.st>>>(K.c_f16, K.cur, b * D);
                k_nc_rmsnorm<<<b, 256, 0, K.st>>>(K.cur, ml.attn_norm, K.cur, D, hp.rms_eps, b);
                gemm(c, K.cur, ml.wk, K.k_buf, b, 1.0f, false);
                gemm(c, K.cur, ml.wv, K.v_buf, b, 1.0f, true);
                if (ml.idx_k.v) {
                    gemm(c, K.cur, ml.idx_k, K.idx_k, b, 1.0f, true);
                    k_nc_layernorm<<<b, 256, 0, K.st>>>(K.idx_k, ml.idx_k_norm, ml.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, b);
                }
                k_nc_kv_store<<<b, 256, 0, K.st>>>(K.k_buf, K.v_buf, ml.idx_k.v ? K.idx_k : nullptr, K.kc[ml_idx], K.vc[ml_idx], K.ikc[ml_idx], p0 + off, nullptr, hp.head_dim, hp.idx_head_dim, b, K.ikc_q8[ml_idx], K.ikc_qs[ml_idx], K.kc_q8[ml_idx], K.kc_qs[ml_idx], K.vc_q8[ml_idx], K.vc_qs[ml_idx], lane ? lane->map[c] : nullptr);
            }
            // Save h_main[m-1] -> hidden(K, lane)[0..D-1] for next chunk or MTP draft step 0!
            NC_CHECK(hipMemcpyAsync(hidden(K, lane), K.upd + (size_t) (m - 1) * D, (size_t) D * sizeof(float), hipMemcpyDeviceToDevice, K.st));
        }
    }

    int run_mtp_draft(int32_t tok, int p_mtp) {
        if constexpr (TP == 3)
            return forward_chunk(&tok, 1, p_mtp, true, nullptr, nullptr, true, nullptr, true);
        const bool sparse = (p_mtp >= hp.idx_top_k && C[0].ly[hp.n_layer].idx_q_b.v != nullptr);
        auto & exec0 = sparse ? C[0].mtp_exec_sparse : C[0].mtp_exec;
        if (!exec0) {
            const int D = hp.n_embd, il = hp.n_layer;
            const int fl = hp.n_ff_exp[il] / TP, dl = hp.moe_latent / TP;
            const size_t lat_q_off = (size_t) M_MAX * hp.moe_latent;
            const size_t lat_s_off = lat_q_off >> 5;
            for (int c = 0; c < TP; ++c) {
                on(c);
                NC_CHECK(hipStreamBeginCapture(C[c].st, hipStreamCaptureModeRelaxed));
                auto & K = C[c]; const auto & l = K.ly[il];
                k_nc_mtp_eh_norm_q8<<<1, 384, 0, K.st>>>(
                    (const uint16_t *) K.tok_embd.v, K.meta_d, K.mtp_h,
                    l.nextn_enorm, l.nextn_hnorm, K.aq_eh, K.as_eh, D, hp.rms_eps);
                k_nc_dec_gemv_q8_rpb4<false><<<D / 4, 256, 0, K.st>>>(K.aq_eh, K.as_eh, l.eh_proj_qv, l.eh_proj_qs, K.mtp_x, 2 * D, D);
                k_nc_mtp_norm2_q8<<<1, 384, 0, K.st>>>(
                    K.mtp_x, l.attn_norm, K.aq_cur, K.as_cur, l.ffn_pre_exp_norm, K.aq_sh, K.as_sh, D, hp.rms_eps);
                const int n_att = l.wq.N + l.wk.N + l.wv.N + (l.ik_qv ? l.idx_k.N : 0);
                k_nc_dec_att_qkv_q8_rpb4<<<(n_att + 3) / 4, 256, 0, K.st>>>(
                    K.aq_cur, K.as_cur, D,
                    l.wq_qv, l.wq_qs, K.q_buf, l.wq.N,
                    l.wk_qv, l.wk_qs, K.k_buf, l.wk.N,
                    l.wv_qv, l.wv_qs, K.v_buf, l.wv.N,
                    l.ik_qv, l.ik_qs, K.idx_k, l.ik_qv ? l.idx_k.N : 0);
                if (sparse) {
                    const float idx_scale = 1.0f / std::sqrt((float) (hp.idx_n_head * hp.idx_head_dim));
                    k_nc_rmsnorm<<<1, 256, 0, K.st>>>(K.mtp_x, l.attn_norm, K.cur, D, hp.rms_eps, 1);
                    k_nc_layernorm<<<1, 256, 0, K.st>>>(K.cur, l.idx_q_norm, l.idx_q_norm_b, K.idx_tmp, D, hp.ln_eps, 1);
                    if (l.idx_q_b.type == GGML_TYPE_F16)
                        k_nc_dec_gemv_f16_lds<false, false><<<(l.idx_q_b.N + 15) / 16, 256, 0, K.st>>>(
                            K.idx_tmp, (const uint16_t *) l.idx_q_b.v, K.idx_q, D, l.idx_q_b.N);
                    else
                        gemm(c, K.idx_tmp, l.idx_q_b, K.idx_q, 1);
                    gemm(c, K.cur, l.idx_proj, K.idx_w, 1, idx_scale);
                    k_nc_layernorm<<<1, 256, 0, K.st>>>(K.idx_k, l.idx_k_norm, l.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, 1);
                    k_nc_kv_store<<<1, 256, 0, K.st>>>(K.k_buf, K.v_buf, K.idx_k, K.kc[il], K.vc[il], K.ikc[il], 0, K.meta_d + 1, hp.head_dim, hp.idx_head_dim, 1, K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il]);
                    uint32_t * g_hist1 = (uint32_t *) K.attn_out;
                    uint32_t * g_hist2 = g_hist1 + 4096;
                    uint32_t * g_meta  = g_hist1 + 8192;
                    k_nc_dec_zero_u32<<<33, 256, 0, K.st>>>(g_hist1, 8196);
                    k_nc_dec_dsa_score_m1<<<256, 256, 0, K.st>>>(K.idx_q, K.idx_w, K.ikc_q8[il], K.ikc_qs[il], K.dsa_scores, g_hist1, K.meta_d + 1);
                    k_nc_dec_dsa_find_cut<<<1, 512, 0, K.st>>>(g_hist1, g_meta, 0, hp.idx_top_k);
                    k_nc_dec_dsa_topk_p2<<<64, 256, 0, K.st>>>(K.dsa_scores, K.dsa_sel, g_hist2, g_meta, K.meta_d + 1, hp.idx_top_k);
                    k_nc_dec_dsa_find_cut<<<1, 512, 0, K.st>>>(g_hist2, g_meta, 1, hp.idx_top_k);
                    k_nc_dec_dsa_topk_p3<<<64, 256, 0, K.st>>>(K.dsa_scores, K.dsa_sel, g_meta, K.meta_d + 1, hp.idx_top_k, 0);
                    k_nc_dec_dsa_topk_p3<<<64, 256, 0, K.st>>>(K.dsa_scores, K.dsa_sel, g_meta, K.meta_d + 1, hp.idx_top_k, 1);
                    k_nc_dec_mqa_splitk_part<<<dim3(h_att_loc, 16), 256, 0, K.st>>>(
                        K.q_buf, K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], K.dsa_sel, K.attn_out, K.meta_d + 1, hp.idx_top_k);
                    k_nc_dec_mqa_splitk_red_q8<<<h_att_loc, 256, 0, K.st>>>(
                        K.attn_out, K.aq_sh_mid, K.as_sh_mid);
                } else {
                    k_nc_dec_mqa_fused_q8<<<h_att_loc, 256, 0, K.st>>>(
                        K.q_buf, K.k_buf, K.v_buf, K.idx_k, l.idx_k_norm, l.idx_k_norm_b,
                        K.kc[il], K.vc[il], K.ikc[il], K.aq_sh_mid, K.as_sh_mid, K.meta_d + 1, hp.ln_eps,
                        nullptr, hp.idx_top_k, K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il]);
                }
                k_nc_dec_gemv_q8_rpb4<false><<<D / 4, 256, 0, K.st>>>(K.aq_sh_mid, K.as_sh_mid, l.wo_qv, l.wo_qs, K.upd, l.wo.K, D);
                k_nc_mtp_p2p_ar_add_norm_q8<<<1, 384, 0, K.st>>>(
                    K.upd, K.mtp_x, K.mtp_x, l.ffn_norm, K.aq_cur, K.as_cur,
                    K.ar_in[0][1], K.ar_in[1][1], K.ar_flag[0][1], K.ar_flag[1][1],
                    C[c ^ 1].ar_in[0][1], C[c ^ 1].ar_flag[0][1], C[c ^ 3].ar_in[1][1], C[c ^ 3].ar_flag[1][1],
                    D, (const uint32_t *) (K.meta_d + 2), 1u, hp.rms_eps);
                k_nc_dec_moe_p1_q8_rpb4<<<(hp.n_expert + hp.moe_latent + fl + 3) / 4, 256, 0, K.st>>>(
                    K.aq_sh, K.as_sh, K.aq_cur, K.as_cur,
                    l.rtr_qv, l.rtr_qs, l.lat_dn_qv, l.lat_dn_qs, l.sh_up_qv, l.sh_up_qs,
                    K.router_lg, K.latent, K.ffn_mid, D, hp.n_expert, hp.moe_latent, fl);
                k_nc_dec_moe_router_quant<<<1, 256, 0, K.st>>>(
                    K.router_lg, l.ffn_exp_probs_b, K.latent, K.exp_ids, K.exp_wts, K.aq, K.as, K.routed,
                    hp.n_expert, hp.n_expert_used, hp.moe_latent, hp.expert_scale, hp.expert_norm ? 1 : 0, hp.router_bias_on_logits ? 1 : 0,
                    K.ffn_mid, K.aq_sh_mid, K.as_sh_mid, fl);
                k_nc_dec_moe_up_mxfp4<<<(fl / 32) * hp.n_expert_used, 256, 0, K.st>>>(
                    K.aq, K.as, (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                    K.exp_ids, K.aq + lat_q_off, K.as + lat_s_off, hp.moe_latent, fl);
                k_nc_dec_moe_dn_mxfp4<<<(hp.moe_latent / 8) * 5, 256, 0, K.st>>>(
                    K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                    K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used);
                k_nc_dec_ar_r_shexp_dn_q8<<<1 + D / 4, 256, 0, K.st>>>(
                    K.routed, l.ffn_routed_norm, K.latent,
                    K.ar_in[0][0], K.ar_in[1][0], K.ar_flag[0][0], K.ar_flag[1][0],
                    C[c ^ 1].ar_in[0][0], C[c ^ 1].ar_flag[0][0], C[c ^ 3].ar_in[1][0], C[c ^ 3].ar_flag[1][0],
                    hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), 2u, K.aq, K.as,
                    K.aq_sh_mid, K.as_sh_mid, l.sh_dn_qv, l.sh_dn_qs, K.upd, fl, D);
                k_nc_dec_gemv_q8_k32_rpb8<true><<<D / 8, 256, 0, K.st>>>(
                    K.aq + c * dl, K.as + c * (dl / 32), l.lat_up_qv, l.lat_up_qs, K.upd, dl, D);
                // Write post-MoE residual directly into K.mtp_h so depth 2 & 3 chain with ZERO copies!
                k_nc_mtp_p2p_ar_add_norm_q8<<<1, 384, 0, K.st>>>(
                    K.upd, K.mtp_x, K.mtp_h, l.nextn_shared_head_norm, K.aq_cur, K.as_cur,
                    K.ar_in[0][1], K.ar_in[1][1], K.ar_flag[0][1], K.ar_flag[1][1],
                    C[c ^ 1].ar_in[0][1], C[c ^ 1].ar_flag[0][1], C[c ^ 3].ar_in[1][1], C[c ^ 3].ar_flag[1][1],
                    D, (const uint32_t *) (K.meta_d + 2), 3u, hp.rms_eps);
                const int valid = std::min(nvl, std::max(0, hp.n_vocab - c * nvl));
                const int n_blk = (valid + 31) / 32;
                k_nc_lm_head_q8_preq_argmax<<<n_blk, 256, 0, K.st>>>(
                    K.aq_cur, K.as_cur, K.out_qv, K.out_qs, K.logits, (int32_t *) (K.logits + n_blk), D, valid, c * nvl);
                k_nc_argmax_reduce<<<1, 256, 0, K.st>>>(K.logits, (const int32_t *) (K.logits + n_blk), n_blk, K.argmax_v, K.argmax_i);
                NC_CHECK(hipMemcpyAsync(K.argmax_vh, K.argmax_v, sizeof(float), hipMemcpyDeviceToHost, K.st));
                NC_CHECK(hipMemcpyAsync(K.argmax_ih, K.argmax_i, sizeof(int32_t), hipMemcpyDeviceToHost, K.st));
                hipGraph_t g = nullptr;
                NC_CHECK(hipStreamEndCapture(K.st, &g));
                NC_CHECK(hipGraphInstantiate(sparse ? &K.mtp_exec_sparse : &K.mtp_exec, g, nullptr, nullptr, 0));
                NC_CHECK(hipGraphDestroy(g));
            }
        }
        const uint32_t base = ar_seq; ar_seq = base + 8u;
        for (int c = 0; c < TP; ++c) {
            on(c); auto & K = C[c];
            K.meta_h[0] = tok; K.meta_h[1] = p_mtp; K.meta_h[2] = (int32_t) base;
            NC_CHECK(hipMemcpyAsync(K.meta_d, K.meta_h, 3 * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
            NC_CHECK(hipGraphLaunch(sparse ? K.mtp_exec_sparse : K.mtp_exec, K.st));
        }
        int win = 0;
        for (int c = 0; c < TP; ++c) {
            on(c); NC_CHECK(hipStreamSynchronize(C[c].st));
            if (c > 0 && (C[c].argmax_vh[0] > C[win].argmax_vh[0] ||
                          (C[c].argmax_vh[0] == C[win].argmax_vh[0] && C[c].argmax_ih[0] < C[win].argmax_ih[0])))
                win = c;
        }
        return C[win].argmax_ih[0];
    }

    template <int T, bool SPARSE = false>
    void run_verify_graph_t(const int32_t * toks, int p0, int32_t * pred_out) {
        auto & exec0 = SPARSE ? C[0].ver_exec_sparse[T] : C[0].ver_exec[T];
        if (!exec0) {
            const int D = hp.n_embd;
            const size_t lat_q_off = (size_t) M_MAX * hp.moe_latent;
            const size_t lat_s_off = lat_q_off >> 5;
            for (int c = 0; c < TP; ++c) { on(c); NC_CHECK(hipStreamBeginCapture(C[c].st, hipStreamCaptureModeRelaxed)); }
            int ar_idx = 0;
            auto ar_hc = [&](int il, bool is_ffn) {
                const uint32_t seq_off = (uint32_t) (++ar_idx);
                const int sl = (int) (seq_off & 1u);
                const bool has_ffn = C[0].ly[il].has_ffn;
                const bool to_ffn = (!is_ffn && has_ffn);
                const bool to_next = (!to_ffn && il + 1 < hp.n_layer);
                const bool to_head = (!to_ffn && il + 1 == hp.n_layer);
                const bool write_f32 = (SPARSE && to_next && !C[0].ly[il + 1].is_recr);
                for (int c = 0; c < TP; ++c) {
                    on(c); auto & K = C[c]; const auto & l = K.ly[il];
                    const float * nh0 = nullptr, * nr0 = nullptr, * nh1 = nullptr, * nr1 = nullptr;
                    if (to_ffn) { nh0 = l.hc_ffn_read; nr0 = l.ffn_norm; }
                    else if (to_next) {
                        const auto & ln = K.ly[il + 1];
                        nh0 = ln.hc_attn_read; nr0 = ln.attn_norm;
                        if (ln.hc_moe_read) { nh1 = ln.hc_moe_read; nr1 = ln.ffn_pre_exp_norm; }
                    } else if (to_head) { nh0 = K.hc_head_read; nr0 = K.output_norm; }
                    k_nc_ver_p2p_ar_hc_write<T><<<T, 384, 0, K.st>>>(
                        K.upd, K.streams, is_ffn ? l.hc_ffn_mix : l.hc_attn_mix, is_ffn ? l.hc_ffn_write : l.hc_attn_write,
                        K.ar_in[0][sl], K.ar_in[1][sl], K.ar_flag[0][sl], K.ar_flag[1][sl],
                        C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl], C[c ^ 3].ar_in[1][sl], C[c ^ 3].ar_flag[1][sl],
                        D, (const uint32_t *) (K.meta_d + 2), seq_off, nh0, nr0, nh1, nr1, hp.rms_eps,
                        K.aq_cur, K.as_cur, K.aq_sh, K.as_sh, to_head ? K.mtp_h : nullptr,
                        write_f32 ? K.cur : nullptr);
                }
            };
            for (int c = 0; c < TP; ++c) {
                on(c); auto & K = C[c]; const auto & l0 = K.ly[0];
                k_nc_ver_embd_hc0_q8<T><<<T, 384, 0, K.st>>>(
                    (const uint16_t *) K.tok_embd.v, K.toks_d, K.streams,
                    l0.hc_attn_read, l0.attn_norm, K.aq_cur, K.as_cur, D, hp.rms_eps);
            }
            for (int il = 0; il < hp.n_layer; ++il) {
                for (int c = 0; c < TP; ++c) {
                    on(c); auto & K = C[c]; const auto & l = K.ly[il];
                    if (l.is_recr) {
                        const int n_raw = l.wq.N + l.wk.N + l.wv.N + l.wg.N + l.ssm_alpha.N + l.ssm_beta.N;
                        k_nc_ver_gdp_in_q8_rpb4<T><<<(n_raw + 3) / 4, 256, 0, K.st>>>(
                            K.aq_cur, K.as_cur, l.w_qkvgab_qv, l.w_qkvgab_qs, D,
                            K.q_buf, l.wq.N, K.k_buf, l.wk.N, K.v_buf, l.wv.N,
                            K.g_buf, l.wg.N, K.ssm_g, l.ssm_alpha.N, K.ssm_b, l.ssm_beta.N);
                        k_nc_ver_gdp_conv_scan6<T><<<h_ssm_loc, 512, 0, K.st>>>(
                            K.q_buf, K.k_buf, K.v_buf, K.g_buf, l.ssm_conv1d, K.conv_hist[il],
                            l.ssm_dt_b, l.ssm_a, l.ssm_norm, K.ssm_g, K.ssm_b, K.ssm_st[il],
                            K.snap_ch[il], K.snap_st[il], K.aq_sh_mid, K.as_sh_mid, h_ssm_loc, hp.ssm_decay_min, hp.rms_eps);
                        k_nc_ver_gemv_q8_k32_rpb8<T, false><<<(D + 7) / 8, 256, 0, K.st>>>(
                            K.aq_sh_mid, K.as_sh_mid, l.wo_qv, l.wo_qs, K.upd, h_ssm_loc * 64, D, h_ssm_loc * 64, 0);
                    } else {
                        const int n_att = l.wq.N + l.wk.N + l.wv.N + l.idx_k.N;
                        k_nc_ver_att_qkv_q8_rpb4<T><<<(n_att + 3) / 4, 256, 0, K.st>>>(
                            K.aq_cur, K.as_cur, D, l.wq_qv, l.wq_qs, K.q_buf, l.wq.N,
                            l.wk_qv, l.wk_qs, K.k_buf, l.wk.N, l.wv_qv, l.wv_qs, K.v_buf, l.wv.N,
                            l.ik_qv, l.ik_qs, K.idx_k, l.idx_k.N);
                        if constexpr (SPARSE) {
                            const float idx_scale = 1.0f / std::sqrt((float) (hp.idx_n_head * hp.idx_head_dim));
                            k_nc_layernorm<<<T, 256, 0, K.st>>>(K.cur, l.idx_q_norm, l.idx_q_norm_b, K.idx_tmp, D, hp.ln_eps, T);
                            if (l.idx_q_b_qv) {
                                k_nc_quant_q8<<<dim3(((D / 32) + 7) / 8, T), 256, 0, K.st>>>(K.idx_tmp, K.aq_sh_mid, K.as_sh_mid, D, T);
                                k_nc_ver_gemv_q8_rpb4<T, false, false><<<(l.idx_q_b.N + 3) / 4, 256, 0, K.st>>>(
                                    K.aq_sh_mid, K.as_sh_mid, l.idx_q_b_qv, l.idx_q_b_qs, K.idx_q, D, l.idx_q_b.N);
                            } else {
                                gemm(c, K.idx_tmp, l.idx_q_b, K.idx_q, T);
                            }
                            gemm(c, K.cur, l.idx_proj, K.idx_w, T, idx_scale);
                            k_nc_layernorm<<<T, 256, 0, K.st>>>(K.idx_k, l.idx_k_norm, l.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, T);
                            k_nc_kv_store<<<T, 256, 0, K.st>>>(K.k_buf, K.v_buf, K.idx_k, K.kc[il], K.vc[il], K.ikc[il], 0, K.meta_d + 1, hp.head_dim, hp.idx_head_dim, T, K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il]);
                            uint32_t * g_buf = (uint32_t *) K.attn_out;
                            k_nc_dec_zero_u32<<<(T * 8196 + 255) / 256, 256, 0, K.st>>>(g_buf, T * 8196);
                            k_nc_ver_dsa_score<T><<<256, 256, 0, K.st>>>(K.idx_q, K.idx_w, K.ikc_q8[il], K.ikc_qs[il], K.dsa_scores, g_buf, K.meta_d + 1, capacity);
                            k_nc_ver_dsa_find_cut<<<T, 512, 0, K.st>>>(g_buf, 0, hp.idx_top_k);
                            k_nc_ver_dsa_topk_p2<<<dim3(64, T), 256, 0, K.st>>>(K.dsa_scores, K.dsa_sel, g_buf, K.meta_d + 1, capacity, hp.idx_top_k);
                            k_nc_ver_dsa_find_cut<<<T, 512, 0, K.st>>>(g_buf, 1, hp.idx_top_k);
                            k_nc_ver_dsa_topk_p3<<<dim3(64, T), 256, 0, K.st>>>(K.dsa_scores, K.dsa_sel, g_buf, K.meta_d + 1, capacity, hp.idx_top_k, 0);
                            k_nc_ver_dsa_topk_p3<<<dim3(64, T), 256, 0, K.st>>>(K.dsa_scores, K.dsa_sel, g_buf, K.meta_d + 1, capacity, hp.idx_top_k, 1);
                            k_nc_ver_mqa_splitk_part<<<dim3(h_att_loc, 16, T), 256, 0, K.st>>>(
                                K.q_buf, K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], K.dsa_sel, K.attn_out, K.meta_d + 1, h_att_loc, hp.idx_top_k);
                            k_nc_ver_mqa_splitk_red_q8<<<dim3(h_att_loc, T), 256, 0, K.st>>>(
                                K.attn_out, K.aq_sh_mid, K.as_sh_mid, h_att_loc);
                        } else {
                            k_nc_ver_mqa_fused_q8<T><<<dim3(h_att_loc, T), 256, 0, K.st>>>(
                                K.q_buf, K.k_buf, K.v_buf, K.idx_k, l.idx_k_norm, l.idx_k_norm_b,
                                K.kc[il], K.vc[il], K.ikc[il], K.aq_sh_mid, K.as_sh_mid, K.meta_d + 1, h_att_loc, hp.ln_eps,
                                K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il]);
                        }
                        k_nc_ver_gemv_q8_rpb4<T, false, false><<<(D + 3) / 4, 256, 0, K.st>>>(
                            K.aq_sh_mid, K.as_sh_mid, l.wo_qv, l.wo_qs, K.upd, l.wo.K, D);
                    }
                }
                ar_hc(il, false);
                if (!C[0].ly[il].has_ffn) continue;
                if (!C[0].ly[il].is_moe) {
                    for (int c = 0; c < TP; ++c) {
                        on(c); auto & K = C[c]; const auto & l = K.ly[il];
                        k_nc_ver_gemv_q8_rpb4<T, false, true><<<(l.ffn_up.N + 3) / 4, 256, 0, K.st>>>(
                            K.aq_cur, K.as_cur, l.ffn_up_qv, l.ffn_up_qs, K.ffn_mid, D, l.ffn_up.N);
                        k_nc_quant_q8<<<dim3(((l.ffn_up.N / 32) + 7) / 8, T), 256, 0, K.st>>>(K.ffn_mid, K.aq_sh_mid, K.as_sh_mid, l.ffn_up.N, T);
                        k_nc_ver_gemv_q8_rpb4<T, false, false><<<(D + 3) / 4, 256, 0, K.st>>>(
                            K.aq_sh_mid, K.as_sh_mid, l.ffn_dn_qv, l.ffn_dn_qs, K.upd, l.ffn_down.K, D);
                    }
                    ar_hc(il, true);
                } else {
                    const int fl = hp.n_ff_exp[il] / TP, dl = hp.moe_latent / TP;
                    for (int c = 0; c < TP; ++c) {
                        on(c); auto & K = C[c]; const auto & l = K.ly[il];
                        k_nc_ver_moe_p1_q8_rpb4<T><<<(hp.n_expert + hp.moe_latent + fl + 3) / 4, 256, 0, K.st>>>(
                            K.aq_sh, K.as_sh, K.aq_cur, K.as_cur,
                            l.rtr_qv, l.rtr_qs, l.lat_dn_qv, l.lat_dn_qs, l.sh_up_qv, l.sh_up_qs,
                            K.router_lg, K.latent, K.ffn_mid, D, hp.n_expert, hp.moe_latent, fl);
                        k_nc_ver_moe_router_quant<<<T, 256, 0, K.st>>>(
                            K.router_lg, l.ffn_exp_probs_b, K.latent, K.exp_ids, K.exp_wts, K.aq, K.as, K.routed,
                            hp.n_expert, hp.n_expert_used, hp.moe_latent, hp.expert_scale, hp.expert_norm ? 1 : 0, hp.router_bias_on_logits ? 1 : 0,
                            K.ffn_mid, K.aq_sh_mid, K.as_sh_mid, fl);
                        k_nc_ver_moe_up_mxfp4<<<dim3((fl / 32) * hp.n_expert_used, T), 256, 0, K.st>>>(
                            K.aq, K.as, (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                            K.exp_ids, K.aq + lat_q_off, K.as + lat_s_off, hp.moe_latent, fl, hp.n_expert_used);
                        k_nc_ver_moe_dn_mxfp4<<<dim3((hp.moe_latent / 8) * 5, T), 256, 0, K.st>>>(
                            K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                            K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used);
                    }
                    const uint32_t seq_off = (uint32_t) (++ar_idx);
                    const int sl = (int) (seq_off & 1u);
                    for (int c = 0; c < TP; ++c) {
                        on(c); auto & K = C[c]; const auto & l = K.ly[il];
                        k_nc_ver_ar_r_shexp_dn_q8<T><<<T + D / 4, 256, 0, K.st>>>(
                            K.routed, l.ffn_routed_norm,
                            K.ar_in[0][sl], K.ar_in[1][sl], K.ar_flag[0][sl], K.ar_flag[1][sl],
                            C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl], C[c ^ 3].ar_in[1][sl], C[c ^ 3].ar_flag[1][sl],
                            hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), seq_off, K.aq, K.as,
                            K.aq_sh_mid, K.as_sh_mid, l.sh_dn_qv, l.sh_dn_qs, K.upd, fl, D);
                        k_nc_ver_gemv_q8_k32_rpb8<T, true><<<(D + 7) / 8, 256, 0, K.st>>>(
                            K.aq, K.as, l.lat_up_qv, l.lat_up_qs, K.upd, dl, D, hp.moe_latent, c * dl);
                    }
                    ar_hc(il, true);
                }
            }
            for (int c = 0; c < TP; ++c) {
                on(c); auto & K = C[c];
                const int valid = std::min(nvl, std::max(0, hp.n_vocab - c * nvl));
                const int n_blk = (valid + 31) / 32;
                k_nc_ver_lm_head_q8_preq_argmax<T><<<n_blk, 256, 0, K.st>>>(
                    K.aq_cur, K.as_cur, K.out_qv, K.out_qs, K.logits, (int32_t *) (K.logits + T * n_blk), D, valid, c * nvl, n_blk);
                k_nc_ver_argmax_reduce<T><<<T, 256, 0, K.st>>>(
                    K.logits, (const int32_t *) (K.logits + T * n_blk), n_blk, K.argmax_v, K.argmax_i);
                NC_CHECK(hipMemcpyAsync(K.argmax_vh, K.argmax_v, (size_t) T * sizeof(float), hipMemcpyDeviceToHost, K.st));
                NC_CHECK(hipMemcpyAsync(K.argmax_ih, K.argmax_i, (size_t) T * sizeof(int32_t), hipMemcpyDeviceToHost, K.st));
                hipGraph_t g = nullptr;
                NC_CHECK(hipStreamEndCapture(K.st, &g));
                NC_CHECK(hipGraphInstantiate(SPARSE ? &K.ver_exec_sparse[T] : &K.ver_exec[T], g, nullptr, nullptr, 0));
                NC_CHECK(hipGraphDestroy(g));
            }
        }
        const uint32_t base = ar_seq; ar_seq = base + 256u;
        for (int c = 0; c < TP; ++c) {
            on(c); auto & K = C[c];
            for (int t = 0; t < T; ++t) K.toks_h[t] = toks[t];
            K.meta_h[0] = toks[0]; K.meta_h[1] = p0; K.meta_h[2] = (int32_t) base;
            NC_CHECK(hipMemcpyAsync(K.toks_d, K.toks_h, (size_t) T * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
            NC_CHECK(hipMemcpyAsync(K.meta_d, K.meta_h, 3 * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
            NC_CHECK(hipGraphLaunch(SPARSE ? K.ver_exec_sparse[T] : K.ver_exec[T], K.st));
        }
        for (int c = 0; c < TP; ++c) { on(c); NC_CHECK(hipStreamSynchronize(C[c].st)); }
        for (int t = 0; t < T; ++t) {
            int win = 0;
            for (int c = 1; c < TP; ++c) {
                if (C[c].argmax_vh[t] > C[win].argmax_vh[t] ||
                    (C[c].argmax_vh[t] == C[win].argmax_vh[t] && C[c].argmax_ih[t] < C[win].argmax_ih[t]))
                    win = c;
            }
            pred_out[t] = C[win].argmax_ih[t];
        }
    }

    void run_verify(const int32_t * toks, int T, int p0, int32_t * pred_out) {
        if constexpr (TP == 3) {
            forward_chunk(toks, T, p0, true, nullptr, nullptr, true, pred_out);
            return;
        }
        const bool sparse = (p0 + T > hp.idx_top_k);
        if (sparse) {
            if (T == 2)      run_verify_graph_t<2, true>(toks, p0, pred_out);
            else if (T == 3) run_verify_graph_t<3, true>(toks, p0, pred_out);
            else             run_verify_graph_t<4, true>(toks, p0, pred_out);
        } else {
            if (T == 2)      run_verify_graph_t<2, false>(toks, p0, pred_out);
            else if (T == 3) run_verify_graph_t<3, false>(toks, p0, pred_out);
            else             run_verify_graph_t<4, false>(toks, p0, pred_out);
        }
    }

    // Commit k_last (0..T-1): rollback GDP snapshots if k_last < T-1, populate exact blk.40 KV slots
    // [cur_pos .. cur_pos + k_last - 1] from K.mtp_h[0..k_last-1] + K.toks_d[1..k_last], and move K.mtp_h[k_last] -> K.mtp_h[0]!
    void mtp_commit(int k_last, int T, int cur_pos, int new_pos) {
        const int D = hp.n_embd;
        const int ml_idx = hp.n_layer;
        const int conv_c = h_ssm_loc * (128 + 3 * 128 + 3 * 64);
        const int st_f4 = (h_ssm_loc * 128 * 64) >> 2;
        const int ch_f4 = (3 * conv_c) >> 2;
        const __half ah = __float2half(1.0f), bh = __float2half(0.0f);
        for (int c = 0; c < TP; ++c) {
            on(c); auto & K = C[c];
            if (k_last + 1 < T && K.n_recr_layers > 0) {
                k_nc_gdp_restore_snap<<<K.n_recr_layers * 8, 256, 0, K.st>>>(
                    K.ssm_st_ptrs_d, K.snap_st_ptrs_d, K.conv_hist_ptrs_d, K.snap_ch_ptrs_d,
                    K.n_recr_layers, k_last, st_f4, ch_f4, state_offset(K, seq));
            }
            if (k_last > 0) {
                // Fill exact blk.40 KV slots cur_pos .. cur_pos + k_last - 1 so blk.40 never skips slots!
                const auto & ml = K.ly[ml_idx];
                if (cur_pos + k_last <= capacity) {
                    if (ml.eh_proj_qv && ml.wk_qv && ml.wv_qv) {
                        const int n_kv = ml.wk.N + ml.wv.N + (ml.ik_qv ? ml.idx_k.N : 0);
                        for (int i = 0; i < k_last; ++i) {
                            k_nc_mtp_eh_norm_q8<<<1, 384, 0, K.st>>>(
                                (const uint16_t *) K.tok_embd.v, K.toks_d + 1 + i, hidden(K, seq) + (size_t) i * D,
                                ml.nextn_enorm, ml.nextn_hnorm, K.aq_eh, K.as_eh, D, hp.rms_eps);
                            k_nc_dec_gemv_q8_rpb4<false><<<D / 4, 256, 0, K.st>>>(K.aq_eh, K.as_eh, ml.eh_proj_qv, ml.eh_proj_qs, K.mtp_x, 2 * D, D);
                            k_nc_mtp_norm2_q8<<<1, 384, 0, K.st>>>(
                                K.mtp_x, ml.attn_norm, K.aq_cur, K.as_cur, ml.ffn_pre_exp_norm, K.aq_sh, K.as_sh, D, hp.rms_eps);
                            k_nc_dec_att_qkv_q8_rpb4<<<(n_kv + 3) / 4, 256, 0, K.st>>>(
                                K.aq_cur, K.as_cur, D,
                                nullptr, nullptr, nullptr, 0,
                                ml.wk_qv, ml.wk_qs, K.k_buf, ml.wk.N,
                                ml.wv_qv, ml.wv_qs, K.v_buf, ml.wv.N,
                                ml.ik_qv, ml.ik_qs, K.idx_k, ml.ik_qv ? ml.idx_k.N : 0);
                            if (ml.ik_qv && K.ikc[ml_idx])
                                k_nc_layernorm<<<1, 256, 0, K.st>>>(K.idx_k, ml.idx_k_norm, ml.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, 1);
                            k_nc_kv_store<<<1, 256, 0, K.st>>>(
                                K.k_buf, K.v_buf, (ml.ik_qv && K.ikc[ml_idx]) ? K.idx_k : nullptr,
                                K.kc[ml_idx], K.vc[ml_idx], (ml.ik_qv && K.ikc[ml_idx]) ? K.ikc[ml_idx] : nullptr,
                                cur_pos + i, nullptr, hp.head_dim, hp.idx_head_dim, 1,
                                K.ikc_q8[ml_idx], K.ikc_qs[ml_idx], K.kc_q8[ml_idx], K.kc_qs[ml_idx], K.vc_q8[ml_idx], K.vc_qs[ml_idx]);
                        }
                    } else {
                        k_nc_mtp_eh_concat_f16<<<k_last, 256, 0, K.st>>>(
                            (const uint16_t *) K.tok_embd.v, K.toks_d + 1, hidden(K, seq),
                            ml.nextn_enorm, ml.nextn_hnorm, (__half *) K.q_buf, D, hp.rms_eps, k_last);
                        rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                        D, k_last, 2 * D, &ah, ml.nextn_eh_proj.v, rocblas_datatype_f16_r, 2 * D,
                                        K.q_buf, rocblas_datatype_f16_r, 2 * D, &bh,
                                        K.c_f16, rocblas_datatype_f16_r, D, K.c_f16, rocblas_datatype_f16_r, D,
                                        rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
                        k_nc_f16_to_f32<false><<<(((k_last * D) >> 2) + 255) / 256, 256, 0, K.st>>>(K.c_f16, K.cur, k_last * D);
                        k_nc_rmsnorm<<<k_last, 256, 0, K.st>>>(K.cur, ml.attn_norm, K.cur, D, hp.rms_eps, k_last);
                        gemm(c, K.cur, ml.wk, K.k_buf, k_last, 1.0f, false);
                        gemm(c, K.cur, ml.wv, K.v_buf, k_last, 1.0f, true);
                        if (ml.idx_k.v) {
                            gemm(c, K.cur, ml.idx_k, K.idx_k, k_last, 1.0f, true);
                            k_nc_layernorm<<<k_last, 256, 0, K.st>>>(K.idx_k, ml.idx_k_norm, ml.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, k_last);
                        }
                        k_nc_kv_store<<<k_last, 256, 0, K.st>>>(K.k_buf, K.v_buf, ml.idx_k.v ? K.idx_k : nullptr, K.kc[ml_idx], K.vc[ml_idx], K.ikc[ml_idx], cur_pos, nullptr, hp.head_dim, hp.idx_head_dim, k_last, K.ikc_q8[ml_idx], K.ikc_qs[ml_idx], K.kc_q8[ml_idx], K.kc_qs[ml_idx], K.vc_q8[ml_idx], K.vc_qs[ml_idx], seq ? seq->map[c] : nullptr);
                    }
                }
                NC_CHECK(hipMemcpyAsync(hidden(K, seq), hidden(K, seq) + (size_t) k_last * D, (size_t) D * sizeof(float), hipMemcpyDeviceToDevice, K.st));
            }
        }
        pos_cur = new_pos;
    }

    int run_decode_cycle(int32_t tok, int p0) {
        const uint32_t base = ar_seq;
        ar_seq = base + 256u;
        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            if (K.out_qv) {
                k_nc_cycle_tp4<true><<<NC_CY_BLOCKS, NC_CY_THREADS, 0, K.st>>>(K.cy_args_d, tok, p0, base);
            } else {
                k_nc_cycle_tp4<false><<<NC_CY_BLOCKS, NC_CY_THREADS, 0, K.st>>>(K.cy_args_d, tok, p0, base);
            }
            const int valid = std::min(nvl, std::max(0, hp.n_vocab - c * nvl));
            const int n_blk = (valid + 31) / 32;
            if (K.out_qv) {
                k_nc_lm_head_q8_blk_argmax<<<n_blk, 256, 0, K.st>>>(
                    K.cur, K.out_qv, K.out_qs,
                    K.logits, (int32_t *) (K.logits + n_blk),
                    hp.n_embd, valid, c * nvl);
            } else {
                k_nc_lm_head_f16_blk_argmax<<<n_blk, 256, 0, K.st>>>(
                    K.cur, (const uint16_t *) K.output.v,
                    K.logits, (int32_t *) (K.logits + n_blk),
                    hp.n_embd, valid, c * nvl);
            }
            k_nc_argmax_reduce<<<1, 256, 0, K.st>>>(
                K.logits, (const int32_t *) (K.logits + n_blk), n_blk,
                K.argmax_v, K.argmax_i);
            NC_CHECK(hipMemcpyAsync(K.argmax_vh, K.argmax_v, sizeof(float), hipMemcpyDeviceToHost, K.st));
            NC_CHECK(hipMemcpyAsync(K.argmax_ih, K.argmax_i, sizeof(int32_t), hipMemcpyDeviceToHost, K.st));
        }
        pos_cur = p0 + 1;
        int win = 0;
        for (int c = 0; c < TP; ++c) {
            on(c);
            NC_CHECK(hipStreamSynchronize(C[c].st));
            if (c > 0 && (C[c].argmax_vh[0] > C[win].argmax_vh[0] ||
                          (C[c].argmax_vh[0] == C[win].argmax_vh[0] && C[c].argmax_ih[0] < C[win].argmax_ih[0])))
                win = c;
        }
        static bool cy_prof_dumped = false;
        if (!cy_prof_dumped && p0 == 45 && getenv("QZ_NC_PROF")) {
            cy_prof_dumped = true;
            uint64_t cy[16] = {};
            on(0);
            NC_CHECK(hipMemcpy(cy, C[0].prof_cy_d, 16 * sizeof(uint64_t), hipMemcpyDeviceToHost));
            uint64_t tot = 0; for (int i = 0; i < 14; ++i) tot += cy[i];
            if (tot > 0) {
                // Convert clock64 ticks to percentage & approx ms (MI50 sclk ~1.725 GHz -> 1.725e6 ticks/ms)
                const double div = 1.725e6;
                fprintf(stderr,
                    "nc_cy_prof pos=45 tot=%.2fms | hc=%.2f gdp_mv=%.2f gdp_op=%.2f gdp_wo=%.2f att=%.2f ar_mix=%.2f "
                    "moe_p1=%.2f moe_p2=%.2f moe_up=%.2f moe_p3=%.2f ar_r=%.2f lat_up=%.2f ar_ffn=%.2f head=%.2f\n",
                    tot/div, cy[0]/div, cy[1]/div, cy[2]/div, cy[3]/div, cy[4]/div, cy[5]/div,
                    cy[6]/div, cy[7]/div, cy[8]/div, cy[9]/div, cy[10]/div, cy[11]/div, cy[12]/div, cy[13]/div);
            }
        }
        return C[win].argmax_ih[0];
    }

    // Forward pass for m tokens (1 <= m <= chunk_rows) starting at position p0; returns greedy argmax of last token if want_logits.
    int forward_chunk(const int32_t * toks, int m, int p0, bool want_logits,
                      const float * const * img_embd = nullptr, const int32_t * irow_host = nullptr, bool decode = false,
                      int32_t * predictions = nullptr, bool draft = false, nc_sequence *const *batch = nullptr) {
        if (m < 1 || m > chunk_rows) throw nc_error{};
        const bool verify = predictions && !batch;
#if QZ_NC == 3
        const bool prefill = !decode && !draft && !verify && !batch && m >= 32 && bulk;
        const bool parallel_conv = prefill && qz_env_int("QZ_NC_PF_CONV", chunk_rows > 512);
        const bool host_overlap = prefill && overlap && m >= 512;
        if (m > M_MAX && !host_overlap) throw nc_error{};
        transfer_bits = prefill ? prefill_bits() : 32;
        // A relay runs entirely on the transfer streams, so enqueue it as
        // soon as its input is ready. Only staging needs a deferred CPU wait.
        const bool defer_ar = host_overlap && !(relay && exchange && transfer_bits == 32);
#else
        constexpr bool host_overlap = false;
        constexpr bool defer_ar = false;
#endif
        if (batch && (!predictions || draft || m < 2 || m > max_streams)) throw nc_error{};
        if ((verify && (m < 2 || m > NC_MTP_MAX_T)) || (draft && m != 1)) throw nc_error{};
        const int D = hp.n_embd;
        const bool has_img = (img_embd != nullptr && irow_host != nullptr);
        const bool do_prof = (m == 1 && want_logits && prof_left > 0 && p0 >= 40) ||
                             (m >= 64 && pf_prof_left > 0);
        if (m >= 64 && pf_prof_left > 0) --pf_prof_left;
        if constexpr (TP == 4) {
            static const bool use_cycle = (getenv("QZ_USE_CYCLE") && atoi(getenv("QZ_USE_CYCLE")) != 0);
            static const bool no_graphs = (getenv("QZ_NO_GRAPHS") && atoi(getenv("QZ_NO_GRAPHS")) != 0);
            if (!has_img && !do_prof && qz_link == QZ_LINK_P2P && m == 1 && want_logits) {
                if (use_cycle && p0 < hp.idx_top_k) return run_decode_cycle(toks[0], p0);
                if (!no_graphs) return run_decode_graph(toks[0], p0, p0 >= hp.idx_top_k ? 3 : 0);
            }
        }
        struct prof_t {
            std::vector<std::pair<int, hipEvent_t>> evs;
            hipEvent_t e_start = nullptr;
            double t[16] = {};
            int dev0 = 0;
            hipStream_t st0 = nullptr;
            bool on = false;
            ~prof_t() {
                if (e_start) { (void) hipSetDevice(dev0); (void) hipEventDestroy(e_start); }
                for (auto & kv : evs) { (void) hipSetDevice(dev0); (void) hipEventDestroy(kv.second); }
            }
            void init(int d, hipStream_t s, bool en) {
                dev0 = d; st0 = s; on = en;
                if (!on) return;
                evs.reserve(512);
                (void) hipSetDevice(dev0);
                (void) hipEventCreate(&e_start);
                (void) hipEventRecord(e_start, st0);
            }
            void mark(int idx) {
                if (!on) return;
                (void) hipSetDevice(dev0);
                hipEvent_t e = nullptr;
                (void) hipEventCreate(&e);
                (void) hipEventRecord(e, st0);
                evs.push_back({idx, e});
            }
            void dump(int pos) {
                if (!on || evs.empty()) return;
                (void) hipSetDevice(dev0);
                (void) hipEventSynchronize(evs.back().second);
                hipEvent_t prev = e_start;
                for (auto & kv : evs) {
                    float ms = 0.0f;
                    (void) hipEventElapsedTime(&ms, prev, kv.second);
                    t[kv.first] += ms;
                    prev = kv.second;
                }
                double tot = 0;
                for (int i = 0; i < 16; ++i) tot += t[i];
                fprintf(stderr,
                    "nc_prof pos=%d total=%.2fms | emb=%.2f hc=%.2f gdp_mv=%.2f gdp_op=%.2f att_mv=%.2f att_op=%.2f "
                    "ar_mix=%.2f router=%.2f lat_dn=%.2f moe_up=%.2f moe_dn=%.2f shexp=%.2f ar_r=%.2f lat_up=%.2f ar_ffn=%.2f head=%.2f\n",
                    pos, tot, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10], t[11], t[12], t[13], t[14], t[15]);
            }
        } P;
        if (do_prof) { if (m == 1) --prof_left; P.init(C[0].dev, C[0].st, true); }
        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            memcpy(K.toks_h, toks, (size_t) m * sizeof(int32_t));
            NC_CHECK(hipMemcpyAsync(K.toks_d, K.toks_h, (size_t) m * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
            if (has_img) {
                memcpy(K.irow_h, irow_host, (size_t) m * sizeof(int32_t));
                NC_CHECK(hipMemcpyAsync(K.irow_d, K.irow_h, (size_t) m * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
            }
            if (draft) {
                // Feed the previous hidden state and current token to the extra block.
                const auto & ml = K.ly[hp.n_layer];
                k_nc_mtp_eh_concat_f16<<<1, 256, 0, K.st>>>(
                    (const uint16_t *) K.tok_embd.v, K.toks_d, hidden(K, seq),
                    ml.nextn_enorm, ml.nextn_hnorm, K.w_f16, D, hp.rms_eps, 1);
                k_nc_f16_to_f32<false><<<((2 * D >> 2) + 255) / 256, 256, 0, K.st>>>(K.w_f16, K.streams, 2 * D);
                gemm(c, K.streams, ml.nextn_eh_proj, K.mtp_x, 1);
                k_nc_rmsnorm<<<1, 256, 0, K.st>>>(K.mtp_x, ml.attn_norm, K.cur, D, hp.rms_eps, 1);
                k_nc_rmsnorm<<<1, 256, 0, K.st>>>(K.mtp_x, ml.ffn_pre_exp_norm, K.shortcut, D, hp.rms_eps, 1);
            } else {
                k_nc_embd_init_bf16<<<m, 256, 0, K.st>>>((const uint16_t *) K.tok_embd.v, K.toks_d, K.streams, D, m,
                                                         has_img ? img_embd[c] : nullptr, has_img ? K.irow_d : nullptr);
            }
        }
        P.mark(0);

        float * upd_ptrs[TP], * peer_ptrs[TP], * r_ptrs[TP], * rp_ptrs[TP];
        for (int c = 0; c < TP; ++c) {
            upd_ptrs[c] = C[c].upd; peer_ptrs[c] = C[c].peer_buf;
            r_ptrs[c] = C[c].routed; rp_ptrs[c] = C[c].routed_peer;
        }

        // Factored microbatch helpers (shared by single-chunk and 2-microbatch Ping-Pong SDMA overlap!)
        auto run_mixer_mb = [&](int il, int p0_mb, int off, int len, bool need_head_hc) {
            const nc_sequence *lane = batch ? batch[off] : seq;
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                const auto & l = K.ly[il];
                float * streams_mb  = K.streams  + (size_t) off * 3 * D;
                float * cur_mb      = K.cur      + (size_t) off * D;
                float * shortcut_mb = K.shortcut + (size_t) off * D;
                float * upd_mb      = K.upd      + (size_t) off * D;
                if (need_head_hc) {
                    if (l.hc_moe_read) {
                        k_nc_hc_read2_rmsnorm<<<len, 256, 0, K.st>>>(
                            streams_mb, l.hc_attn_read, l.attn_norm, cur_mb,
                            l.hc_moe_read, l.ffn_pre_exp_norm, shortcut_mb, D, hp.rms_eps, len);
                    } else {
                        k_nc_hc_read_rmsnorm<<<len, 256, 0, K.st>>>(streams_mb, l.hc_attn_read, l.attn_norm, cur_mb, D, hp.rms_eps, len);
                    }
                    if (c == 0) P.mark(1);
                }

                if (l.is_recr) {
                    const int conv_c = h_ssm_loc * (128 + 3 * 128 + 3 * 64);
                    if (len >= 128 && l.w_qkvgab_qv && l.n_qkvgab <= 4864 && (D % 128) == 0) {
                        gemm_q8_pf(c, cur_mb, l.w_qkvgab_qv, l.w_qkvgab_qs, (float *) K.c_f16, len, D, l.n_qkvgab, false);
                        if (c == 0) P.mark(2);
                        const int tot_ch = conv_c + h_ssm_loc * 64 + h_ssm_loc + 3 * h_ssm_loc;
                        k_nc_gdp_conv1d_pf_f16<float><<<dim3((tot_ch + 255) / 256, len), 256, 0, K.st>>>(
                            (const float *) K.c_f16, l.n_qkvgab, l.ssm_conv1d, (K.conv_hist[il] + state_offset(K, lane)), l.ssm_dt_b, l.ssm_a,
                            K.conv_out, K.g_buf, K.ssm_g, K.ssm_b, h_ssm_loc, hp.ssm_decay_min, len);
                        k_nc_gdp_conv_commit_f16<float><<<(conv_c + 255) / 256, 256, 0, K.st>>>(
                            (const float *) K.c_f16, l.n_qkvgab, (K.conv_hist[il] + state_offset(K, lane)), conv_c, len);
                    } else if (len >= 16 && K.rb && l.w_qkvgab && l.n_qkvgab <= 4864) {
                        const int n_a = len * D;
                        k_nc_f32_to_f16<<<((n_a >> 2) + 255) / 256, 256, 0, K.st>>>(cur_mb, (__half *) K.a_bf16, n_a);
                        const __half ah = __float2half(1.0f), bh = __float2half(0.0f);
                        rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                        l.n_qkvgab, len, D, &ah,
                                        l.w_qkvgab, rocblas_datatype_f16_r, D,
                                        K.a_bf16, rocblas_datatype_f16_r, D,
                                        &bh,
                                        K.c_f16, rocblas_datatype_f16_r, l.n_qkvgab,
                                        K.c_f16, rocblas_datatype_f16_r, l.n_qkvgab,
                                        rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
                        if (c == 0) P.mark(2);
                        const int tot_ch = conv_c + h_ssm_loc * 64 + h_ssm_loc + 3 * h_ssm_loc;
                        k_nc_gdp_conv1d_pf_f16<<<dim3((tot_ch + 255) / 256, len), 256, 0, K.st>>>(
                            K.c_f16, l.n_qkvgab, l.ssm_conv1d, (K.conv_hist[il] + state_offset(K, lane)), l.ssm_dt_b, l.ssm_a,
                            K.conv_out, K.g_buf, K.ssm_g, K.ssm_b, h_ssm_loc, hp.ssm_decay_min, len);
                        k_nc_gdp_conv_commit_f16<<<(conv_c + 255) / 256, 256, 0, K.st>>>(
                            K.c_f16, l.n_qkvgab, (K.conv_hist[il] + state_offset(K, lane)), conv_c, len);
                    } else {
#if QZ_NC == 3
                        if (fast_decode && packed_verify && packed_group && len <= max_streams && D == 3072 &&
                            l.wq.type == GGML_TYPE_F16 && l.wk.type == GGML_TYPE_F16 &&
                            l.wv.type == GGML_TYPE_F16 && l.wg.type == GGML_TYPE_F16 &&
                            l.wq.K == D && l.wk.K == D && l.wv.K == D && l.wg.K == D) {
                            nc_launch_packed(K.st, cur_mb, reinterpret_cast<__half *>(K.a_bf16), len,
                                {static_cast<const uint4 *>(l.wq.v), K.q_buf, l.wq.N}, 1.0f,
                                {static_cast<const uint4 *>(l.wk.v), K.k_buf, l.wk.N},
                                {static_cast<const uint4 *>(l.wv.v), K.v_buf, l.wv.N},
                                {static_cast<const uint4 *>(l.wg.v), K.g_buf, l.wg.N});
                        } else
#endif
                        {
                            gemm(c, cur_mb, l.wq, K.q_buf, len, 1.0f, false);
                            gemm(c, cur_mb, l.wk, K.k_buf, len, 1.0f, true);
                            gemm(c, cur_mb, l.wv, K.v_buf, len, 1.0f, true);
                            gemm(c, cur_mb, l.wg, K.g_buf, len, 1.0f, true);
                        }
                        gemm(c, cur_mb, l.ssm_alpha, K.ssm_g, len, 1.0f, true);
                        gemm(c, cur_mb, l.ssm_beta,  K.ssm_b, len, 1.0f, true);
                        if (c == 0) P.mark(2);
#if QZ_NC == 3
                        if (parallel_conv) {
                            auto *history = K.conv_hist[il] + state_offset(K, lane);
                            const int blocks = (conv_c + 255) / 256;
                            k_nc_tp3_conv<false><<<dim3(blocks, len), 256, 0, K.st>>>(
                                K.q_buf, K.k_buf, K.v_buf, l.ssm_conv1d, history, K.conv_out, h_ssm_loc, len);
                            k_nc_tp3_conv<true><<<dim3(blocks, 3), 256, 0, K.st>>>(
                                K.q_buf, K.k_buf, K.v_buf, nullptr, history, nullptr, h_ssm_loc, len);
                        } else
#endif
                        for (int j = 0; j < (batch ? len : 1); ++j) {
                            k_nc_gdp_conv1d<<<(conv_c + 255) / 256, 256, 0, K.st>>>(
                                K.q_buf + j*l.wq.N, K.k_buf + j*l.wk.N, K.v_buf + j*l.wv.N, l.ssm_conv1d,
                                K.conv_hist[il] + state_offset(K, batch ? batch[j] : lane), K.conv_out + j*conv_c,
                                h_ssm_loc, batch ? 1 : len, verify ? K.snap_ch[il] : nullptr);
                        }
                        k_nc_gdp_gates<<<(len * 3 * h_ssm_loc + 255) / 256, 256, 0, K.st>>>(
                            K.ssm_g, K.ssm_b, l.ssm_dt_b, l.ssm_a, K.ssm_g, K.ssm_b, h_ssm_loc, hp.ssm_decay_min, len);
                    }
                    const bool use_wo_q8 = (len >= 128 && l.wo_qv && (l.wo.K % 128) == 0);
                    bool wo_preq = false;
                    if (len >= 32) {
                        const int n_ch = (len + NC_WY_C - 1) / NC_WY_C;
                        k_nc_gdp_wy_prep16<<<dim3(h_ssm_loc, n_ch), 512, 0, K.st>>>(
                            K.conv_out, K.ssm_g, K.ssm_b, K.wy_WQT, K.wy_Kt, K.wy_U, K.wy_M, K.wy_ec, h_ssm_loc, len);
                        k_nc_gdp_wy_scan16<<<h_ssm_loc * 8, 512, 0, K.st>>>(
                            K.wy_WQT, K.wy_Kt, K.wy_U, K.wy_M, K.wy_ec, (K.ssm_st[il] + state_offset(K, lane)), K.attn_out, h_ssm_loc, len);
                        if (use_wo_q8) {
                            const int Mp = (len + PF_MT - 1) & ~(PF_MT - 1);
                            k_nc_gdp_out_norm_pf_q8<<<dim3(h_ssm_loc, len), 64, 0, K.st>>>(
                                K.attn_out, K.g_buf, l.ssm_norm, h_ssm_loc, hp.rms_eps, len, K.pf_Ag, K.pf_sag, Mp);
                            wo_preq = true;
                        } else {
                            k_nc_gdp_out_norm<<<dim3(h_ssm_loc, len), 64, 0, K.st>>>(
                                K.attn_out, K.g_buf, l.ssm_norm, h_ssm_loc, hp.rms_eps, len);
                        }
                    } else if (len >= 8) {
                        k_nc_gdp_l2norm_pf<<<dim3(h_ssm_loc, len), 256, 0, K.st>>>(K.conv_out, h_ssm_loc, len);
                        k_nc_gdp_scan_pf<<<h_ssm_loc * 16, 64, 0, K.st>>>(
                            K.conv_out, K.ssm_g, K.ssm_b, (K.ssm_st[il] + state_offset(K, lane)), K.attn_out, h_ssm_loc, len);
                        k_nc_gdp_out_norm<<<dim3(h_ssm_loc, len), 64, 0, K.st>>>(
                            K.attn_out, K.g_buf, l.ssm_norm, h_ssm_loc, hp.rms_eps, len);
                    } else {
                        for (int j = 0; j < (batch ? len : 1); ++j) {
                            k_nc_gdp_scan<<<h_ssm_loc, 256, 0, K.st>>>(
                                K.conv_out + j*conv_c, K.ssm_g + j*h_ssm_loc, K.ssm_b + j*3*h_ssm_loc,
                                K.ssm_st[il] + state_offset(K, batch ? batch[j] : lane),
                                K.attn_out + j*h_ssm_loc*64, h_ssm_loc, batch ? 1 : len,
                                K.g_buf + j*h_ssm_loc*64, l.ssm_norm, hp.rms_eps, verify ? K.snap_st[il] : nullptr);
                        }
                    }
                    if (c == 0) P.mark(3);
                    if (use_wo_q8)
                        gemm_q8_pf(c, K.attn_out, l.wo_qv, l.wo_qs, upd_mb, len, l.wo.K, D, wo_preq);
                    else
                        gemm(c, K.attn_out, l.wo, upd_mb, len);
                    if (c == 0) P.mark(2);
                } else {
                    const int *pages = lane ? lane->map[c] : nullptr;
                    const int fp_rows = l.is_mtp ? 0 : fp_kv_rows;
                    const bool need_sparse = (p0_mb + len > hp.idx_top_k);
                    const float idx_scale = 1.0f / std::sqrt((float) (hp.idx_n_head * hp.idx_head_dim));
                    if (len >= 16 && K.rb && l.w_att_qkv && l.n_att_qkv <= 4864) {
                        const int n_a = len * D;
                        k_nc_f32_to_f16<<<((n_a >> 2) + 255) / 256, 256, 0, K.st>>>(cur_mb, (__half *) K.a_bf16, n_a);
                        const __half ah = __float2half(1.0f), bh = __float2half(0.0f);
                        rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                        l.n_att_qkv, len, D, &ah,
                                        l.w_att_qkv, rocblas_datatype_f16_r, D,
                                        K.a_bf16, rocblas_datatype_f16_r, D,
                                        &bh,
                                        K.c_f16, rocblas_datatype_f16_r, l.n_att_qkv,
                                        K.c_f16, rocblas_datatype_f16_r, l.n_att_qkv,
                                        rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
                        const int n_tot = l.wq.N + l.wk.N + l.wv.N + l.idx_k.N + (need_sparse ? l.idx_proj.N : 0);
                        k_nc_att_qkv_unpack_f16<<<dim3((n_tot + 255) / 256, len), 256, 0, K.st>>>(
                            K.c_f16, l.n_att_qkv,
                            K.q_buf, l.wq.N, K.k_buf, l.wk.N, K.v_buf, l.wv.N,
                            K.idx_k, l.idx_k.N, need_sparse ? K.idx_w : nullptr, l.idx_proj.N, idx_scale, len);
                    } else {
                        gemm(c, cur_mb, l.wq, K.q_buf, len, 1.0f, false);
                        gemm(c, cur_mb, l.wk, K.k_buf, len, 1.0f, true);
                        gemm(c, cur_mb, l.wv, K.v_buf, len, 1.0f, true);
                        gemm(c, cur_mb, l.idx_k, K.idx_k, len, 1.0f, true);
                        if (need_sparse) gemm(c, cur_mb, l.idx_proj, K.idx_w, len, idx_scale, true);
                    }
                    if (need_sparse) {
                        k_nc_layernorm<<<len, 256, 0, K.st>>>(cur_mb, l.idx_q_norm, l.idx_q_norm_b, K.idx_tmp, D, hp.ln_eps, len);
                        if (len >= 128 && l.idx_q_b_qv && (D % 128) == 0 && (l.idx_q_b.N % 64) == 0)
                            gemm_q8_pf(c, K.idx_tmp, l.idx_q_b_qv, l.idx_q_b_qs, K.idx_q, len, D, l.idx_q_b.N, false);
                        else
                            gemm(c, K.idx_tmp, l.idx_q_b, K.idx_q, len);
                    }
                    k_nc_layernorm<<<len, 256, 0, K.st>>>(K.idx_k, l.idx_k_norm, l.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, len);
                    if (c == 0) P.mark(4);
                    k_nc_kv_store<<<len, 256, 0, K.st>>>(K.k_buf, K.v_buf, K.idx_k, K.kc[il], K.vc[il], K.ikc[il], p0_mb, nullptr, hp.head_dim, hp.idx_head_dim, len, K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], pages, fp_rows);
                    if (need_sparse) {
#if QZ_NC == 3
                        // Each batched history reaches this mixer separately. Only
                        // verification shares a cache across multiple decode rows.
                        const bool small = decode && len <= NC_MTP_MAX_T;
                        // All rows must be sparse for a valid histogram cutoff.
                        // Even a single local head provides 512*256 scratch words.
                        static_assert(NC_MTP_MAX_T * nc_hist_words <= 512 * 256);
                        uint32_t *work = small && parallel_topk && p0_mb >= hp.idx_top_k &&
                            p0_mb + len >= 16384 ? reinterpret_cast<uint32_t *>(K.attn_out) : nullptr;
#endif
                        auto select = [&](int begin, int rows, int stride) {
                            auto *dst = K.dsa_sel + (size_t) begin * hp.idx_top_k;
#if QZ_NC == 3
                            if (work) {
                                const int words = rows * nc_hist_words;
                                k_nc_dec_zero_u32<<<(words + 255) / 256, 256, 0, K.st>>>(work, words);
                            }
                            const bool q8 = draft && draft_index_q8;
                            if (q8)
                                nc_index_q8(K.st, rows, p0_mb, stride, pages, K.idx_q, K.idx_w,
                                            K.ikc_q8[il], K.ikc_qs[il], K.dsa_scores, work);
                            nc_index_select(K.st, K.dsa_scores, dst, p0_mb + begin, stride,
                                            hp.idx_top_k, rows, work, q8);
#else
                            k_nc_dsa_topk<false><<<rows, 512, 0, K.st>>>(
                                K.dsa_scores, dst, p0_mb + begin, stride, hp.idx_top_k, rows);
#endif
                        };
                        if (draft && draft_index_q8) {
                            select(0, len, index_stride());
                        } else if (K.rb) {
                            const int n_iq = len * hp.idx_n_head * hp.idx_head_dim;
                            k_nc_f32_to_f16<<<((n_iq >> 2) + 255) / 256, 256, 0, K.st>>>(K.idx_q, (__half *) K.a_bf16, n_iq);
                            const __half * iq_f16 = (const __half *) K.a_bf16;
                            const size_t max_ldc = TP == 3 ? (size_t(p0_mb + len) + 63) & ~size_t(63) : index_stride();
                            const int B_Q = std::min<size_t>(256, index_scratch() / (3 * max_ldc));
                            float * scores_strip = K.dsa_scores;
                            __half * dots_f16 = (__half *) (K.dsa_scores + B_Q * max_ldc);
                            const float alpha = 1.0f, beta = 0.0f;
                            for (int r0 = 0; r0 < len; r0 += B_Q) {
                                const int nb = std::min(B_Q, len - r0);
                                const int n_vis_b = p0_mb + r0 + nb;
                                if (n_vis_b <= hp.idx_top_k) continue;
                                const int ldc = (n_vis_b + 63) & ~63;
                                auto index_range = [&](int start, const __half *keys, int rows) {
                                    if (rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                            rows, nb * hp.idx_n_head, hp.idx_head_dim, &alpha,
                                            keys, rocblas_datatype_f16_r, hp.idx_head_dim,
                                            iq_f16 + (size_t) r0 * hp.idx_n_head * hp.idx_head_dim, rocblas_datatype_f16_r, hp.idx_head_dim,
                                            &beta, dots_f16 + start, rocblas_datatype_f16_r, ldc,
                                            dots_f16 + start, rocblas_datatype_f16_r, ldc,
                                            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0) != rocblas_status_success)
                                        throw nc_error{};
                                };
                                if (!lane) index_range(0, K.ikc[il], n_vis_b);
                                else {
                                    // Keep rocBLAS matrix dimensions independent of physical
                                    // fragmentation. A tile crossing a page gap uses the idle
                                    // conversion buffer (12M halves), with no new allocation.
                                    constexpr int tile = 12*1024*1024/128;
                                    auto span = lane->spans.begin();
                                    for (int start = 0; start < n_vis_b; start += tile) {
                                        const int rows = std::min(tile, n_vis_b-start);
                                        while (span->start+span->rows <= start) ++span;
                                        if (start+rows <= span->start+span->rows) {
                                            const int base = span->base + start - span->start;
                                            index_range(start, K.ikc[il] + (size_t)base*hp.idx_head_dim, rows);
                                        } else {
                                            k_nc_gather_index<<<(rows+15)/16,256,0,K.st>>>(
                                                K.ikc[il], K.w_f16, pages, start, rows);
                                            index_range(start, K.w_f16, rows);
                                        }
                                    }
                                }
                                k_nc_dsa_reduce4<<<dim3(((n_vis_b + 3) / 4 + 255) / 256, nb), 256, 0, K.st>>>(
                                    dots_f16, K.idx_w + (size_t) r0 * hp.idx_n_head, scores_strip, p0_mb + r0, n_vis_b, ldc, nb);
                                select(r0, nb, ldc);
                            }
                        } else {
                            const int limit = index_scratch() / index_stride();
                            for (int begin = 0; begin < len; begin += limit) {
                                const int n = std::min(limit, len - begin);
                                const int pos = p0_mb + begin;
                                k_nc_dsa_score_pf16<<<dim3((pos + n + 3) / 4, (n + 15) / 16), 256, 0, K.st>>>(
                                    K.idx_q + begin*hp.idx_n_head*hp.idx_head_dim, K.idx_w + begin*hp.idx_n_head,
                                    K.ikc[il], K.dsa_scores, pos, index_stride(), n, pages);
                                select(begin, n, index_stride());
                            }
                        }
                    }
                    const int heads = l.wq.N / hp.head_dim;
#if QZ_NC == 3
                    const int count = std::min(p0_mb + len, hp.idx_top_k);
                    // Reuse indexer and GDP scratch, both idle until attention finishes.
                    if (decode && fast_decode && count >= 64 && count <= decode_max_keys &&
                        (size_t) len * count * heads <= (size_t) M_MAX * D &&
                        (size_t) len * count * 256 <= (size_t) M_MAX * h_ssm_loc * 704) {
                        k_nc_decode_scores<<<dim3((count + 3) / 4, heads, len), 256, 0, K.st>>>(
                            K.q_buf, K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il],
                            need_sparse ? K.dsa_sel : nullptr, K.idx_tmp, K.conv_out, p0_mb + 1, hp.idx_top_k, pages, K.kc[il], K.vc[il], fp_rows);
                        k_nc_decode_weighted_sum<<<dim3(heads, len), 256, 0, K.st>>>(
                            K.idx_tmp, K.conv_out, K.attn_out, p0_mb + 1, hp.idx_top_k);
                    } else
#endif
                    if (heads == 4 && !K.kc[il] && !pages) {
                        k_nc_mqa_attn_sparse4<<<len, 256, 0, K.st>>>(
                            K.q_buf, K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], need_sparse ? K.dsa_sel : nullptr, K.attn_out, p0_mb, hp.idx_top_k, len);
                    } else {
                        k_nc_mqa_attn<<<dim3(heads, len), 64, 0, K.st>>>(
                            K.q_buf, K.kc[il], K.vc[il], need_sparse ? K.dsa_sel : nullptr, K.attn_out, p0_mb, nullptr, heads, hp.idx_top_k, len,
                            K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], pages, fp_rows);
                    }
                    if (c == 0) P.mark(5);
                    if (len >= 128 && l.wo_qv && (l.wo.K % 128) == 0)
                        gemm_q8_pf(c, K.attn_out, l.wo_qv, l.wo_qs, upd_mb, len, l.wo.K, D, false);
                    else
                        gemm(c, K.attn_out, l.wo, upd_mb, len);
                    if (c == 0) P.mark(4);
                }
            }
        };

        auto run_hc_after_mix = [&](int il, int off, int len) {
            const bool has_ffn_cur = C[0].ly[il].has_ffn;
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                const auto & l = K.ly[il];
                float * streams_mb = K.streams + (size_t) off * 3 * D;
                float * cur_mb     = K.cur     + (size_t) off * D;
                float * upd_mb     = K.upd     + (size_t) off * D;
                if (has_ffn_cur) {
                    k_nc_hc_write_read_rmsnorm<<<len, 256, 0, K.st>>>(
                        streams_mb, l.hc_attn_mix, l.hc_attn_write, upd_mb,
                        l.hc_ffn_read, l.ffn_norm, cur_mb,
                        nullptr, nullptr, nullptr, D, hp.rms_eps, len);
                } else {
                    k_nc_hc_write<<<len, 256, 0, K.st>>>(streams_mb, l.hc_attn_mix, l.hc_attn_write, upd_mb, D, len);
                }
            }
            P.mark(1);
        };

        auto run_ffn_mb = [&](int il, int off, int len) {
            if (!C[0].ly[il].is_moe) {
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    auto & K = C[c];
                    const auto & l = K.ly[il];
                    float * cur_mb = K.cur + (size_t) off * D;
                    float * upd_mb = K.upd + (size_t) off * D;
                    if (len >= 128 && l.ffn_up_qv && l.ffn_dn_qv && (D % 128) == 0 && (l.ffn_up.N % 128) == 0) {
                        gemm_q8_pf(c, cur_mb, l.ffn_up_qv, l.ffn_up_qs, K.ffn_mid, len, D, l.ffn_up.N, false);
                        gemm_q8_pf<true>(c, K.ffn_mid, l.ffn_dn_qv, l.ffn_dn_qs, upd_mb, len, l.ffn_down.K, D, false);
                    } else {
                        gemm(c, cur_mb, l.ffn_up, K.ffn_mid, len);
                        const int nf = len * l.ffn_up.N;
                        k_nc_act_relu_sqr_clamp16<<<(nf + 255) / 256, 256, 0, K.st>>>(K.ffn_mid, nf);
                        gemm(c, K.ffn_mid, l.ffn_down, upd_mb, len);
                    }
                    if (c == 0) P.mark(11);
                }
            } else {
                const size_t lat_q_off = (size_t) M_MAX * hp.moe_latent;
                const size_t lat_s_off = lat_q_off >> 5;
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    auto & K = C[c];
                    const auto & l = K.ly[il];
                    float * shortcut_mb = K.shortcut + (size_t) off * D;
                    if (len >= 128 && l.w_rtr_lat_qv && (D % 128) == 0 && (l.n_rtr_lat % 64) == 0) {
                        gemm_q8_pf(c, shortcut_mb, l.w_rtr_lat_qv, l.w_rtr_lat_qs, (float *) K.c_f16, len, D, l.n_rtr_lat, false);
                        k_nc_rtr_lat_unpack_f32_q8<<<len, 256, 0, K.st>>>(
                            (const float *) K.c_f16, hp.n_expert, hp.moe_latent, K.router_lg, K.aq, K.as, len);
                        if (c == 0) P.mark(8);
                        k_nc_router_topk<<<len, 64, 0, K.st>>>(K.router_lg, l.ffn_exp_probs_b, K.exp_ids, K.exp_wts,
                                                             hp.n_expert, hp.n_expert_used, hp.expert_scale,
                                                             hp.expert_norm, hp.router_bias_on_logits, len);
                        if (c == 0) P.mark(7);
                    } else if (len >= 128 && l.rtr_qv && l.lat_dn_qv && (D % 128) == 0) {
                        gemm_q8_pf(c, shortcut_mb, l.rtr_qv, l.rtr_qs, K.router_lg, len, D, hp.n_expert, false);
                        gemm_q8_pf(c, shortcut_mb, l.lat_dn_qv, l.lat_dn_qs, K.latent, len, D, hp.moe_latent, true);
                        const int nblk_lat = hp.moe_latent / 32;
                        k_nc_quant_q8<<<dim3((nblk_lat + 7) / 8, len), 256, 0, K.st>>>(K.latent, K.aq, K.as, hp.moe_latent, len);
                        if (c == 0) P.mark(8);
                        k_nc_router_topk<<<len, 64, 0, K.st>>>(K.router_lg, l.ffn_exp_probs_b, K.exp_ids, K.exp_wts,
                                                             hp.n_expert, hp.n_expert_used, hp.expert_scale,
                                                             hp.expert_norm, hp.router_bias_on_logits, len);
                        if (c == 0) P.mark(7);
                    } else if (!router_f32 && len >= 16 && K.rb && l.w_rtr_lat && l.n_rtr_lat <= 4864) {
                        const int n_a = len * D;
                        k_nc_f32_to_f16<<<((n_a >> 2) + 255) / 256, 256, 0, K.st>>>(shortcut_mb, (__half *) K.a_bf16, n_a);
                        const __half ah = __float2half(1.0f), bh = __float2half(0.0f);
                        rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                        l.n_rtr_lat, len, D, &ah,
                                        l.w_rtr_lat, rocblas_datatype_f16_r, D,
                                        K.a_bf16, rocblas_datatype_f16_r, D,
                                        &bh,
                                        K.c_f16, rocblas_datatype_f16_r, l.n_rtr_lat,
                                        K.c_f16, rocblas_datatype_f16_r, l.n_rtr_lat,
                                        rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
                        k_nc_rtr_lat_unpack_q8<<<len, 256, 0, K.st>>>(
                            K.c_f16, hp.n_expert, hp.moe_latent, K.router_lg, K.aq, K.as, len);
                        if (c == 0) P.mark(8);
                        k_nc_router_topk<<<len, 64, 0, K.st>>>(K.router_lg, l.ffn_exp_probs_b, K.exp_ids, K.exp_wts,
                                                             hp.n_expert, hp.n_expert_used, hp.expert_scale,
                                                             hp.expert_norm, hp.router_bias_on_logits, len);
                        if (c == 0) P.mark(7);
                    } else {
                        // The generic F32 prefill GEMM rounds both operands to half.
                        // Use SGEMM directly for the native router and give the
                        // latent projection its own input conversion below.
                        const bool full = router_f32 && len >= 16 && K.rb && l.ffn_gate_inp.type == GGML_TYPE_F32;
                        if (full) {
                            const float one = 1, zero = 0;
                            if (rocblas_sgemm(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                             hp.n_expert, len, D, &one, (const float *) l.ffn_gate_inp.v, D,
                                             shortcut_mb, D, &zero, K.router_lg, hp.n_expert) != rocblas_status_success)
                                throw nc_error{};
#if QZ_NC == 3
                        } else if (decode_moe && len >= 2 && len <= 5 && D == 3072 && hp.n_expert == 512 &&
                                   l.ffn_gate_inp.type == GGML_TYPE_F32 &&
                                   !((uintptr_t(shortcut_mb) | uintptr_t(l.ffn_gate_inp.v)) & 15)) {
                            auto *x = reinterpret_cast<const float4 *>(shortcut_mb);
                            auto *w = static_cast<const float4 *>(l.ffn_gate_inp.v);
                            if (len == 2) k_nc_tp3_router<2><<<128, 256, 0, K.st>>>(x, w, K.router_lg);
                            if (len == 3) k_nc_tp3_router<3><<<128, 256, 0, K.st>>>(x, w, K.router_lg);
                            if (len == 4) k_nc_tp3_router<4><<<128, 256, 0, K.st>>>(x, w, K.router_lg);
                            if (len == 5) k_nc_tp3_router<5><<<128, 256, 0, K.st>>>(x, w, K.router_lg);
#endif
                        } else if (len >= 16 && K.rb && l.ffn_gate_inp_f16) {
                            nc_w wf16 = l.ffn_gate_inp;
                            wf16.v = l.ffn_gate_inp_f16;
                            wf16.type = GGML_TYPE_F16;
                            gemm(c, shortcut_mb, wf16, K.router_lg, len, 1.0f, false);
                        } else {
                            gemm(c, shortcut_mb, l.ffn_gate_inp, K.router_lg, len, 1.0f, false);
                        }
#if QZ_NC == 3
                        if (decode_moe && len <= max_streams && hp.n_expert == 512 && hp.n_expert_used == 10) {
                            k_nc_tp3_top10<<<len, 64, 0, K.st>>>(
                                K.router_lg, l.ffn_exp_probs_b, K.exp_ids, K.exp_wts,
                                hp.expert_scale, hp.expert_norm, hp.router_bias_on_logits);
                        } else
#endif
                        {
                            k_nc_router_topk<<<len, 64, 0, K.st>>>(K.router_lg, l.ffn_exp_probs_b, K.exp_ids, K.exp_wts,
                                hp.n_expert, hp.n_expert_used, hp.expert_scale, hp.expert_norm, hp.router_bias_on_logits, len);
                        }
                        if (c == 0) P.mark(7);
                        gemm(c, shortcut_mb, l.ffn_latent_down, K.latent, len, 1.0f, !full);
                        const int nblk_lat = hp.moe_latent / 32;
                        k_nc_quant_q8<<<dim3((nblk_lat + 7) / 8, len), 256, 0, K.st>>>(K.latent, K.aq, K.as, hp.moe_latent, len);
                        if (c == 0) P.mark(8);
                    }
                    const int fl = l.ffn_down_exps.K;
                    static const bool use_moe32 = (getenv("QZ_NC_MOE32") && atoi(getenv("QZ_NC_MOE32")) != 0);
#ifdef QZ_NC_FIDELITY_TEST
                    if (audit::experts(K, l, hp, shortcut_mb, len, c, router_f32)) continue;
#endif
                    if (use_moe32 && len >= 256 && hp.n_expert <= 512 && (fl % 64) == 0 && (hp.moe_latent % 64) == 0) {
                        const int max_tiles = (len * hp.n_expert_used) / 32 + hp.n_expert;
                        k_nc_moe_group_sort<32><<<1, 512, 0, K.st>>>(
                            K.exp_ids, K.exp_wts, K.exp_off, K.grp_tok, K.grp_ek, K.grp_wt, K.moe_tiles,
                            hp.n_expert, hp.n_expert_used, len);
                        k_nc_moe_up_tiled32_mxfp4_q8<<<dim3(fl / 64, max_tiles), 128, 0, K.st>>>(
                            K.aq, K.as, (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                            K.exp_off, K.moe_tiles, K.grp_tok, K.grp_ek, K.aq + lat_q_off, K.as + lat_s_off,
                            hp.n_expert, hp.moe_latent, fl, hp.n_expert_used);
                        if (c == 0) P.mark(9);
                        k_nc_moe_down_tiled32_mxfp4<<<dim3(hp.moe_latent / 64, max_tiles), 128, 0, K.st>>>(
                            K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                            K.exp_off, K.moe_tiles, K.grp_tok, K.grp_ek, K.grp_wt, (__half *) K.moe_mid,
                            hp.n_expert, fl, hp.moe_latent, hp.n_expert_used);
                        k_nc_moe_slot_reduce<<<dim3(((hp.moe_latent >> 2) + 255) / 256, len), 256, 0, K.st>>>(
                            (const __half *) K.moe_mid, K.routed, hp.moe_latent, hp.n_expert_used, len);
                    } else if (len >= 16 && hp.n_expert <= 512 && (fl % 64) == 0 && (hp.moe_latent % 64) == 0) {
                        const int max_tiles = (len * hp.n_expert_used) / 16 + hp.n_expert;
                        k_nc_moe_group_sort<16><<<1, 512, 0, K.st>>>(
                            K.exp_ids, K.exp_wts, K.exp_off, K.grp_tok, K.grp_ek, K.grp_wt, K.moe_tiles,
                            hp.n_expert, hp.n_expert_used, len);
                        k_nc_moe_up_tiled_mxfp4_q8<<<dim3(fl / 64, max_tiles), 64, 0, K.st>>>(
                            K.aq, K.as, (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                            K.exp_off, K.moe_tiles, K.grp_tok, K.grp_ek, K.aq + lat_q_off, K.as + lat_s_off,
                            hp.n_expert, hp.moe_latent, fl, hp.n_expert_used);
                        if (c == 0) P.mark(9);
                        k_nc_moe_down_tiled_mxfp4<<<dim3(hp.moe_latent / 64, max_tiles), 64, 0, K.st>>>(
                            K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                            K.exp_off, K.moe_tiles, K.grp_tok, K.grp_ek, K.grp_wt, (__half *) K.moe_mid,
                            hp.n_expert, fl, hp.moe_latent, hp.n_expert_used);
                        k_nc_moe_slot_reduce<<<dim3(((hp.moe_latent >> 2) + 255) / 256, len), 256, 0, K.st>>>(
                            (const __half *) K.moe_mid, K.routed, hp.moe_latent, hp.n_expert_used, len);
                    } else {
                        k_nc_moe_up_mxfp4_q8<<<dim3(fl / 32, hp.n_expert_used, len), 256, 0, K.st>>>(
                            K.aq, K.as, (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                            K.exp_ids, K.aq + lat_q_off, K.as + lat_s_off, hp.moe_latent, fl, hp.n_expert_used, len);
                        if (c == 0) P.mark(9);
#if QZ_NC == 3
                        if (decode_moe && len <= max_streams && hp.moe_latent == 768 &&
                            hp.n_expert_used == 10 && (fl == 1344 || fl == 1408)) {
                            k_nc_tp3_expert_down<<<dim3(192, len), 256, 0, K.st>>>(
                                K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v,
                                (const uint8_t *) l.ffn_down_exps.s, K.exp_ids, K.exp_wts, K.routed, fl);
                        } else
#endif
                        {
                            k_nc_moe_down_mxfp4<<<dim3((hp.moe_latent + 7) / 8, len), 256, 0, K.st>>>(
                                K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                                K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used, len);
                        }
                    }
                    if (c == 0) P.mark(10);
                    if (host_overlap || (TP == 4 && qz_link == QZ_LINK_P2P && len >= 16))
                        NC_CHECK(hipEventRecord(K.ev_r_ready, K.st));
                }
                const bool ovl_ar_r = (TP == 4 && qz_link == QZ_LINK_P2P && len >= 16);
                auto launch_latent = [&]() {
                    for (int c = 0; c < TP; ++c) {
                        on(c);
                        NC_CHECK(hipStreamWaitEvent(C[c].st_ar, C[c].ev_r_ready, 0));
                    }
                    all_reduce(r_ptrs, rp_ptrs, len * hp.moe_latent, nullptr, true);
                    for (int c = 0; c < TP; ++c) {
                        on(c);
                        NC_CHECK(hipEventRecord(C[c].ev_r_done, C[c].st_ar));
                    }
                };
                if (ovl_ar_r || (host_overlap && !defer_ar)) launch_latent();
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    auto & K = C[c];
                    const auto & l = K.ly[il];
                    float * cur_mb = K.cur + (size_t) off * D;
                    float * upd_mb = K.upd + (size_t) off * D;
                    const int fl = l.ffn_down_exps.K;
                    if (len >= 128 && l.sh_up_qv && l.sh_dn_qv && (D % 128) == 0 && (fl % 128) == 0) {
                        gemm_q8_pf(c, cur_mb, l.sh_up_qv, l.sh_up_qs, K.ffn_mid, len, D, fl, false);
                        gemm_q8_pf<true>(c, K.ffn_mid, l.sh_dn_qv, l.sh_dn_qs, upd_mb, len, fl, D, false);
                    } else if (len >= 16 && K.rb && l.ffn_up_shexp.type == GGML_TYPE_F16 && l.ffn_down_shexp.type == GGML_TYPE_F16 &&
                        fl <= 4096 && D <= 4096) {
                        const int n_a = len * D;
                        k_nc_f32_to_f16<<<((n_a >> 2) + 255) / 256, 256, 0, K.st>>>(cur_mb, (__half *) K.a_bf16, n_a);
                        const __half ah = __float2half(1.0f), bh = __float2half(0.0f);
                        rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                        fl, len, D, &ah,
                                        l.ffn_up_shexp.v, rocblas_datatype_f16_r, D,
                                        K.a_bf16, rocblas_datatype_f16_r, D,
                                        &bh,
                                        K.c_f16, rocblas_datatype_f16_r, fl,
                                        K.c_f16, rocblas_datatype_f16_r, fl,
                                        rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
                        const int nsf = len * fl;
                        k_nc_f16_relu_sqr_clamp16_inplace<<<((nsf >> 1) + 255) / 256, 256, 0, K.st>>>(K.c_f16, nsf);
                        rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                        D, len, fl, &ah,
                                        l.ffn_down_shexp.v, rocblas_datatype_f16_r, fl,
                                        K.c_f16, rocblas_datatype_f16_r, fl,
                                        &bh,
                                        K.a_bf16, rocblas_datatype_f16_r, D,
                                        K.a_bf16, rocblas_datatype_f16_r, D,
                                        rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
                        k_nc_f16_to_f32<false><<<((n_a >> 2) + 255) / 256, 256, 0, K.st>>>((const __half *) K.a_bf16, upd_mb, n_a);
                    } else {
                        gemm(c, cur_mb, l.ffn_up_shexp, K.ffn_mid, len);
                        const int nsf = len * fl;
                        k_nc_act_relu_sqr_clamp16<<<(nsf + 255) / 256, 256, 0, K.st>>>(K.ffn_mid, nsf);
                        gemm(c, K.ffn_mid, l.ffn_down_shexp, upd_mb, len);
                    }
                    if (c == 0) P.mark(11);
                }
                if (defer_ar) launch_latent();
                if (ovl_ar_r || host_overlap) {
                    for (int c = 0; c < TP; ++c) {
                        on(c);
                        NC_CHECK(hipStreamWaitEvent(C[c].st, C[c].ev_r_done, 0));
                    }
                } else {
                    reduce_rows(r_ptrs, rp_ptrs, len * hp.moe_latent, decode);
                }
                P.mark(12);
                const int dl = hp.moe_latent / TP;
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    auto & K = C[c];
                    const auto & l = K.ly[il];
                    float * upd_mb = K.upd + (size_t) off * D;
                    if (len >= 16 && K.rb && l.ffn_latent_up.type == GGML_TYPE_F16) {
                        k_nc_rmsnorm_slice_f16<<<len, 256, 0, K.st>>>(
                            K.routed, l.ffn_routed_norm, (__half *) K.a_bf16,
                            hp.moe_latent, c * dl, dl, hp.rms_eps, len);
                        gemm<true>(c, nullptr, l.ffn_latent_up, upd_mb, len, 1.0f, true);
                    } else if ((verify || batch) && l.ffn_latent_up.type == GGML_TYPE_F16) {
                        // Read each local column slice directly from the full latent row.
                        k_nc_rmsnorm<<<len, 256, 0, K.st>>>(K.routed, l.ffn_routed_norm, K.latent, hp.moe_latent, hp.rms_eps, len);
                        k_nc_gemv_f16_32<true><<<dim3((D + 7) / 8, len), 256, 0, K.st>>>(
                            K.latent + c * dl, (const __half *) l.ffn_latent_up.v, upd_mb, dl, D, len, 1.0f, hp.moe_latent);
                    } else if (len == 1) {
                        k_nc_rmsnorm<<<1, 256, 0, K.st>>>(K.routed, l.ffn_routed_norm, K.latent, hp.moe_latent, hp.rms_eps, 1);
                        gemm<true>(c, K.latent + c * dl, l.ffn_latent_up, upd_mb, 1);
                    } else {
                        k_nc_rmsnorm<<<len, 256, 0, K.st>>>(K.routed, l.ffn_routed_norm, K.latent, hp.moe_latent, hp.rms_eps, len);
                        NC_CHECK(hipMemcpy2DAsync(K.routed, dl * sizeof(float),
                                                  K.latent + c * dl, hp.moe_latent * sizeof(float),
                                                  dl * sizeof(float), len, hipMemcpyDeviceToDevice, K.st));
                        gemm<true>(c, K.routed, l.ffn_latent_up, upd_mb, len);
                    }
                    if (c == 0) P.mark(13);
                }
            }
        };

        auto run_hc_after_ffn = [&](int il, int off, int len) {
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                const auto & l = K.ly[il];
                float * streams_mb  = K.streams  + (size_t) off * 3 * D;
                float * cur_mb      = K.cur      + (size_t) off * D;
                float * shortcut_mb = K.shortcut + (size_t) off * D;
                float * upd_mb      = K.upd      + (size_t) off * D;
                if (il + 1 < hp.n_layer) {
                    const auto & ln = K.ly[il + 1];
                    k_nc_hc_write_read_rmsnorm<<<len, 256, 0, K.st>>>(
                        streams_mb, l.hc_ffn_mix, l.hc_ffn_write, upd_mb,
                        ln.hc_attn_read, ln.attn_norm, cur_mb,
                        ln.hc_moe_read, ln.ffn_pre_exp_norm, shortcut_mb, D, hp.rms_eps, len);
                } else {
                    k_nc_hc_write<<<len, 256, 0, K.st>>>(streams_mb, l.hc_ffn_mix, l.hc_ffn_write, upd_mb, D, len);
                }
            }
            P.mark(1);
        };

        const bool use_pingpong = host_overlap || (TP == 4 && qz_link == QZ_LINK_P2P && m >= 1536);
        if (draft) {
            // The MTP block shares attention and MoE sharding with the trunk,
            // but uses a single residual stream and no hyper-connections.
            const int il = hp.n_layer;
            run_mixer_mb(il, p0, 0, 1, false);
            reduce_rows(upd_ptrs, peer_ptrs, D, true);
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                k_nc_add_inplace<<<(D + 255) / 256, 256, 0, K.st>>>(K.mtp_x, K.upd, D);
                k_nc_rmsnorm<<<1, 256, 0, K.st>>>(K.mtp_x, K.ly[il].ffn_norm, K.cur, D, hp.rms_eps, 1);
            }
            run_ffn_mb(il, 0, 1);
            reduce_rows(upd_ptrs, peer_ptrs, D, true);
        } else if (use_pingpong) {
            // Round the first half up on TP3 so even a 2,047-row tail
            // fits in two 1,024-row workspaces.
            const int m0 = host_overlap ? ((m / 2 + 15) & ~15) : (m / 2) & ~15;
            const int mb_off[2] = {0, m0};
            const int mb_len[2] = {m0, m - m0};
            auto launch_ar_mb = [&](int b) {
                float * up[TP], * pp[TP];
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    up[c] = C[c].upd      + (size_t) mb_off[b] * D;
                    // TP3 orders both reductions on the same transfer stream.
                    pp[c] = C[c].peer_buf + (host_overlap ? 0 : (size_t) mb_off[b] * D);
                    NC_CHECK(hipStreamWaitEvent(C[c].st_ar, C[c].ev_mb_ready[b], 0));
                }
                all_reduce(up, pp, mb_len[b] * D, nullptr, true);
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    NC_CHECK(hipEventRecord(C[c].ev_mb_done[b], C[c].st_ar));
                }
            };
            auto enqueue_ar_mb = [&](int b) {
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    NC_CHECK(hipEventRecord(C[c].ev_mb_ready[b], C[c].st));
                }
                if (!defer_ar) launch_ar_mb(b);
            };
            auto wait_ar_mb = [&](int b, int prof_idx) {
                // Host transfers wait on the CPU. Queue the other microbatch's
                // independent compute before entering that wait.
                if (defer_ar) launch_ar_mb(b);
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    NC_CHECK(hipStreamWaitEvent(C[c].st, C[c].ev_mb_done[b], 0));
                }
                P.mark(prof_idx);
            };
            bool pend_ffn[2] = {false, false};
            int  pend_il[2]  = {-1, -1};
            for (int il = 0; il < hp.n_layer; ++il) {
                const bool need_head_hc = (il == 0 || !C[0].ly[il - 1].has_ffn);
                for (int b = 0; b < 2; ++b) {
                    if (pend_ffn[b]) {
                        wait_ar_mb(b, 14);
                        run_hc_after_ffn(pend_il[b], mb_off[b], mb_len[b]);
                        pend_ffn[b] = false;
                    }
                    run_mixer_mb(il, p0 + mb_off[b], mb_off[b], mb_len[b], need_head_hc);
                    enqueue_ar_mb(b);
                }
                const bool has_ffn_cur = C[0].ly[il].has_ffn;
                if (!has_ffn_cur) {
                    for (int b = 0; b < 2; ++b) {
                        wait_ar_mb(b, 6);
                        run_hc_after_mix(il, mb_off[b], mb_len[b]);
                    }
                    continue;
                }
                for (int b = 0; b < 2; ++b) {
                    wait_ar_mb(b, 6);
                    run_hc_after_mix(il, mb_off[b], mb_len[b]);
                    run_ffn_mb(il, mb_off[b], mb_len[b]);
                    enqueue_ar_mb(b);
                    pend_ffn[b] = true;
                    pend_il[b]  = il;
                }
            }
            for (int b = 0; b < 2; ++b) {
                if (pend_ffn[b]) {
                    wait_ar_mb(b, 14);
                    run_hc_after_ffn(pend_il[b], mb_off[b], mb_len[b]);
                }
            }
        } else {
            for (int il = 0; il < hp.n_layer; ++il) {
                const bool need_head_hc = (il == 0 || !C[0].ly[il - 1].has_ffn);
                // The recurrent projections, experts, reductions and output head
                // share their weights. Indexed attention has one history per row.
                if (batch && !hp.is_recr[il]) {
                    for (int j = 0; j < m; ++j) run_mixer_mb(il, batch[j]->pos, j, 1, need_head_hc);
                } else run_mixer_mb(il, p0, 0, m, need_head_hc);
                reduce_rows(upd_ptrs, peer_ptrs, m * D, decode);
                P.mark(6);
                run_hc_after_mix(il, 0, m);
                if (!C[0].ly[il].has_ffn) continue;
                run_ffn_mb(il, 0, m);
                reduce_rows(upd_ptrs, peer_ptrs, m * D, decode);
                P.mark(14);
                run_hc_after_ffn(il, 0, m);
            }
        }

        if (!draft) pos_cur = p0 + m;
        if (batch && has_mtp()) {
            for (int j = 0; j < m; ++j)
                prefill_mtp_kv(toks + j, 1, batch[j]->pos, nullptr, false, j, batch[j]);
        } else if (!draft && !verify && has_mtp()) prefill_mtp_kv(toks, m, p0, has_img ? img_embd : nullptr, has_img);
        if (!want_logits) {
            for (int c = 0; c < TP; ++c) { on(c); NC_CHECK(hipStreamSynchronize(C[c].st)); }
#if QZ_NC == 3
            check_exchange();
#endif
            P.dump(m);
            return 0;
        }

        // Verify every candidate in one pass. Keep each resulting hidden
        // state until the accepted prefix is known.
        const int rows = predictions ? m : 1;
        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            if (draft) {
                k_nc_add_inplace<<<(D + 255) / 256, 256, 0, K.st>>>(K.mtp_x, K.upd, D);
                k_nc_rmsnorm<<<1, 256, 0, K.st>>>(
                    K.mtp_x, K.ly[hp.n_layer].nextn_shared_head_norm, hidden(K, seq), D, hp.rms_eps, 1);
            } else {
                k_nc_hc_read_rmsnorm<<<rows, 256, 0, K.st>>>(
                    K.streams + (size_t) (m - rows) * 3 * D, K.hc_head_read, K.output_norm,
                    verify ? hidden(K, seq) : K.cur, D, hp.rms_eps, rows);
            }
            const int valid = std::min(nvl, std::max(0, hp.n_vocab - c * nvl));
            if (draft && K.out_qv) {
                const int blocks = (valid + 31) / 32;
                auto * ids = (int32_t *) (K.logits + blocks);
                k_nc_quant_q8<<<((D / 32) + 7) / 8, 256, 0, K.st>>>(hidden(K, seq), K.aq_cur, K.as_cur, D, 1);
                k_nc_lm_head_q8_preq_argmax<<<blocks, 256, 0, K.st>>>(
                    K.aq_cur, K.as_cur, K.out_qv, K.out_qs, K.logits, ids, D, valid, c * nvl);
                k_nc_argmax_reduce<<<1, 256, 0, K.st>>>(K.logits, ids, blocks, K.argmax_v, K.argmax_i);
            } else {
                gemm(c, verify || draft ? hidden(K, seq) : K.cur, K.output, K.logits, rows);
                k_nc_argmax<<<rows, 256, 0, K.st>>>(K.logits, valid, c * nvl, K.argmax_v, K.argmax_i, nvl);
            }
            NC_CHECK(hipMemcpyAsync(K.argmax_vh, K.argmax_v, rows * sizeof(float), hipMemcpyDeviceToHost, K.st));
            NC_CHECK(hipMemcpyAsync(K.argmax_ih, K.argmax_i, rows * sizeof(int32_t), hipMemcpyDeviceToHost, K.st));
        }
        P.mark(15);
        P.dump(p0);
        for (int c = 0; c < TP; ++c) {
            on(c);
            NC_CHECK(hipStreamSynchronize(C[c].st));
        }
        int32_t first = 0;
        for (int t = 0; t < rows; ++t) {
            int win = 0;
            for (int c = 1; c < TP; ++c) {
                if (C[c].argmax_vh[t] > C[win].argmax_vh[t] ||
                    (C[c].argmax_vh[t] == C[win].argmax_vh[t] && C[c].argmax_ih[t] < C[win].argmax_ih[t]))
                    win = c;
            }
            if (predictions) predictions[t] = C[win].argmax_ih[t];
            if (t == 0) first = C[win].argmax_ih[t];
        }
        static bool cy_prof_dumped = false;
        if (!cy_prof_dumped && p0 == 45 && getenv("QZ_NC_PROF")) {
            cy_prof_dumped = true;
            uint64_t cy[16] = {};
            on(0);
            NC_CHECK(hipMemcpy(cy, C[0].prof_cy_d, 16 * sizeof(uint64_t), hipMemcpyDeviceToHost));
            uint64_t tot = 0; for (int i = 0; i < 14; ++i) tot += cy[i];
            if (tot > 0) {
                // Convert clock64 ticks to percentage & approx ms (MI50 sclk ~1.725 GHz -> 1.725e6 ticks/ms)
                const double div = 1.725e6;
                fprintf(stderr,
                    "nc_cy_prof pos=45 tot=%.2fms | hc=%.2f gdp_mv=%.2f gdp_op=%.2f gdp_wo=%.2f att=%.2f ar_mix=%.2f "
                    "moe_p1=%.2f moe_p2=%.2f moe_up=%.2f moe_p3=%.2f ar_r=%.2f lat_up=%.2f ar_ffn=%.2f head=%.2f\n",
                    tot/div, cy[0]/div, cy[1]/div, cy[2]/div, cy[3]/div, cy[4]/div, cy[5]/div,
                    cy[6]/div, cy[7]/div, cy[8]/div, cy[9]/div, cy[10]/div, cy[11]/div, cy[12]/div, cy[13]/div);
            }
        }
#if QZ_NC == 3
        check_exchange();
#endif
        return first;
    }
};

} // namespace nc
