// Pixtral / Mistral-3+ vision encoder (NemoChonk), matching llama.cpp's mtmd_graph_pixtral.
// 14 px patches, proportional bicubic resize to fit image_size (1540) aligned to 28 px,
// CLIP normalization, conv patch projection, pre-RMSNorm, 30 pre-RMSNorm layers with
// 2D interleaved RoPE (pos_h on dims 0..63, pos_w on dims 64..127) and SwiGLU FFN,
// mm.input_norm RMSNorm, 2x2 unfold patch merger (d*4 + dy*2 + dx), 2-layer GELU-tanh MLP,
// and [IMG_BREAK] embedding insertion between rows. TP3 places contiguous groups of layers on each card.
#include "pixtral.h"
#include "loader.h"
#include "core/devices.h"
#include "gguf.h"
#include "mem.h"
#include "resize.h"
#include "kernels/dev.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>

#include "stb/stb_image.h"   // implementation in qwen3vl.cpp

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace pixtral {

#include "common.h"

static constexpr int V_D = 2048, V_H = 16, V_HD = 128, V_PATCH = 14, V_MERGE = 2, V_K = 3 * V_PATCH * V_PATCH;
static constexpr int V_FF = 6144, V_MM = 4 * V_D;
static constexpr size_t V_SBUF = (size_t) 32 << 20;     // score buffer per chunk, floats (128 MB f32 + 64 MB f16)

// ---- conversion & helper kernels ----

__global__ void __launch_bounds__(256) v_bf16_to_f16_inplace(uint16_t * __restrict__ data, size_t n) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const uint32_t u = (uint32_t) data[i] << 16;
    const float f = __uint_as_float(u);
    reinterpret_cast<__half *>(data)[i] = __float2half(f);
}

__global__ void __launch_bounds__(256) v_f32_to_f16(const float * __restrict__ src, __half * __restrict__ dst, size_t n) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2half(src[i]);
}

// Pixels (W x H, RGB, exact multiples of 14) to patch rows [N][588] f16, columns in (c, ky, kx) conv order.
__global__ void __launch_bounds__(256) v_patchify(const unsigned char * __restrict__ rgb, int W, int pw,
                                                  float m0, float m1, float m2, float is0, float is1, float is2,
                                                  __half * __restrict__ P) {
    const int n = blockIdx.x, py = n / pw, px = n % pw;
    const float mean[3] = { m0, m1, m2 };
    const float istd[3] = { is0, is1, is2 };
    for (int j = threadIdx.x; j < V_K; j += 256) {
        const int c = j / (V_PATCH * V_PATCH), ky = (j / V_PATCH) % V_PATCH, kx = j % V_PATCH;
        const int y = py * V_PATCH + ky, x = px * V_PATCH + kx;
        const float u = (float) rgb[((size_t) y * W + x) * 3 + c] * (1.f / 255.f);
        P[(size_t) n * V_K + j] = __float2half((u - mean[c]) * istd[c]);
    }
}

// RMSNorm of one f32 row of V_D = 2048; out may alias x, f32 or f16.
template <typename T>
__global__ void __launch_bounds__(256) v_rmsnorm(const float * __restrict__ x, const float * __restrict__ w,
                                                 float eps, T * __restrict__ out) {
    constexpr int PT = V_D / 256;
    __shared__ float red[4];
    const float * r = x + (size_t) blockIdx.x * V_D;
    float v[PT], q = 0.f;
    #pragma unroll
    for (int i = 0; i < PT; i++) { v[i] = r[threadIdx.x + i * 256]; q += v[i] * v[i]; }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) q += __shfl_xor(q, off, 64);
    if ((threadIdx.x & 63) == 0) red[threadIdx.x >> 6] = q;
    __syncthreads();
    const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.f / (float) V_D) + eps);
    #pragma unroll
    for (int i = 0; i < PT; i++) {
        const int d = threadIdx.x + i * 256;
        out[(size_t) blockIdx.x * V_D + d] = (T) (v[i] * inv * w[d]);
    }
}

// 2D interleaved RoPE matching llama.cpp build_rope_2d(..., pos_h, pos_w, theta, interleave_freq=true):
// adjacent pairs (2j, 2j+1); dims 0..63 use pos_h with even freqs 2*i, dims 64..127 use pos_w with odd freqs 2*i+1.
__global__ void __launch_bounds__(256) v_qkv_rope(const float * __restrict__ y, size_t plane, int pw, float theta,
                                                  __half * __restrict__ Q, __half * __restrict__ K, __half * __restrict__ V) {
    const int r = blockIdx.x;
    const int phr = r / pw, pwr = r % pw;
    const float * yq = y + (size_t) r * V_D;
    const float * yk = yq + plane;
    const float * yv = yq + 2 * plane;
    const size_t o = (size_t) r * V_D;
    for (int idx = threadIdx.x; idx < V_D / 2; idx += 256) {
        const int h = idx / (V_HD / 2), j = idx % (V_HD / 2);   // pair j in 0..63 of head h
        const int half = j >> 5, i = j & 31;                    // half 0: pos_h (even freq), half 1: pos_w (odd freq)
        const float p = (float) (half == 0 ? phr : pwr);
        const float ang = p * powf(theta, -2.f * (float) (2 * i + half) / (float) V_HD);
        const float cs = cosf(ang), sn = sinf(ang);
        const int d0 = h * V_HD + 2 * j;
        const float q0 = yq[d0], q1 = yq[d0 + 1];
        const float k0 = yk[d0], k1 = yk[d0 + 1];
        Q[o + d0] = __float2half(q0 * cs - q1 * sn); Q[o + d0 + 1] = __float2half(q0 * sn + q1 * cs);
        K[o + d0] = __float2half(k0 * cs - k1 * sn); K[o + d0 + 1] = __float2half(k0 * sn + k1 * cs);
        V[o + d0] = __float2half(yv[d0]);            V[o + d0 + 1] = __float2half(yv[d0 + 1]);
    }
}

__global__ void __launch_bounds__(256) v_softmax(const float * __restrict__ s, int n, __half * __restrict__ p) {
    __shared__ float red[4];
    const float * r = s + (size_t) blockIdx.x * n;
    __half * o = p + (size_t) blockIdx.x * n;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < n; j += 256) m = fmaxf(m, r[j]);
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 64));
    if ((threadIdx.x & 63) == 0) red[threadIdx.x >> 6] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    float l = 0.f;
    for (int j = threadIdx.x; j < n; j += 256) l += expf(r[j] - m);
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) l += __shfl_xor(l, off, 64);
    if ((threadIdx.x & 63) == 0) red[threadIdx.x >> 6] = l;
    __syncthreads();
    const float il = 1.f / (red[0] + red[1] + red[2] + red[3]);
    for (int j = threadIdx.x; j < n; j += 256) o[j] = __float2half(expf(r[j] - m) * il);
}

__global__ void __launch_bounds__(256) v_add_resid(float * __restrict__ x, const float * __restrict__ y, size_t n) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] += y[i];
}

__global__ void __launch_bounds__(256) v_silu_f16(const float * __restrict__ y, __half * __restrict__ g, size_t n) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float v = y[i];
    g[i] = __float2half(v / (1.f + expf(-v)));
}

__global__ void __launch_bounds__(256) v_mul_f16(const float * __restrict__ y, __half * __restrict__ g, size_t n) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    g[i] = __float2half(__half2float(g[i]) * y[i]);
}

__global__ void __launch_bounds__(256) v_gelu_tanh_f16(const float * __restrict__ y, __half * __restrict__ out, size_t n) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float v = y[i];
    const float t = tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v));
    out[i] = __float2half(0.5f * v * (1.f + t));
}

// 2x2 unfold patch merger matching Mistral3 PatchMerger / ggml_im2col on [pw, ph, V_D]:
// for merged token t = by * nx + bx, element e = d * 4 + dy * 2 + dx.
__global__ void __launch_bounds__(256) v_merge_unfold(const float * __restrict__ x, int pw, __half * __restrict__ M) {
    const int t = blockIdx.x, nx = pw / V_MERGE, by = t / nx, bx = t % nx;
    for (int e = threadIdx.x; e < V_MM; e += 256) {
        const int d = e >> 2, sub = e & 3, dy = sub >> 1, dx = sub & 1;
        const size_t src = (size_t) (V_MERGE * by + dy) * pw + (V_MERGE * bx + dx);
        M[(size_t) t * V_MM + e] = __float2half(x[src * V_D + d]);
    }
}

// Copies projected patch rows [ny, nx, D] into out [ny * nx + ny - 1, D], inserting
// img_break at the end of every row except the last.
__global__ void __launch_bounds__(256) v_insert_breaks(const float * __restrict__ src, const float * __restrict__ brk,
                                                       int nx, int D, float * __restrict__ out) {
    const int r = blockIdx.x;
    const int row_y = r / (nx + 1), col_x = r % (nx + 1);
    const float * s = (col_x == nx) ? brk : (src + (size_t) (row_y * nx + col_x) * D);
    float * o = out + (size_t) r * D;
    for (int d = threadIdx.x; d < D; d += 256) o[d] = s[d];
}

// ---- host ----

namespace {
struct vlayer {
    const __half * q_w, * k_w, * v_w, * o_w, * gate_w, * up_w, * down_w;
    const float * ln1_w, * ln2_w;
};
}   // namespace

struct vision_stage {
    int first = 0, end = 0;
    int dev = -1;
    hipStream_t st = nullptr;
    rocblas_handle blas = nullptr;
    qz_loader ld;
    std::vector<vlayer> L;
    std::vector<void *> extra_allocs;
    // Live across a layer: residual x, input h, FP32 projections y and FFN gate G.
    // Q/K/V share G, attention output shares h, scores and probabilities share y.
    __half * h = nullptr, * G = nullptr;
    float * x = nullptr, * y = nullptr;
};

struct qz_vision {
    std::vector<vision_stage> stages;
    float * bridge = nullptr;
    static constexpr size_t bridge_floats = 1 << 20;
    const __half * patch_w = nullptr, * merger_w = nullptr, * mm1_w = nullptr, * mm2_w = nullptr;
    const float * pre_w = nullptr, * mm_in_norm_w = nullptr, * img_break = nullptr;
    float eps = 1e-5f, theta = 10000.f;
    float mean[3] = { 0.48145467f, 0.45782751f, 0.40821072f };
    float istd[3] = { 1.f / 0.26862955f, 1.f / 0.26130259f, 1.f / 0.27577711f };
    int image_size = 1540, n_out = 0, max_tok = 3025, np_max = 12100;
    unsigned char * rgb = nullptr;
    size_t rgb_cap = 0;
    float * out = nullptr;
    int n_tok = 0;
    double ms = 0;
};

static std::string proj_type(const qz_gguf & g) {
    const std::string t = g.str("clip.projector_type");
    return t.empty() ? g.str("clip.vision.projector_type") : t;
}

bool qz_vision_is(const char * path) {
    qz_gguf g;
    return path && g.open(path) && proj_type(g) == "pixtral";
}

void qz_vision_free(qz_vision * v) {
    if (!v) return;
    for (auto & part : v->stages) {
        if (part.dev < 0 || hipSetDevice(part.dev) != hipSuccess) continue;
        if (part.st) (void) hipStreamSynchronize(part.st);
        if (&part == &v->stages.front() && v->rgb) (void) qz_dfree(v->rgb);
        if (&part == &v->stages.back() && v->out) (void) qz_dfree(v->out);
        for (void * p : {(void *)part.x, (void *)part.y, (void *)part.h, (void *)part.G})
            if (p) (void) qz_dfree(p);
        for (void * p : part.extra_allocs) if (p) (void) qz_dfree(p);
        for (auto & t : part.ld.ts) if (!t.shared) {
            if (t.vals) (void) qz_dfree(t.vals);
            if (t.scal) (void) qz_dfree(t.scal);
        }
        if (part.blas) rocblas_destroy_handle(part.blas);
        if (part.st) (void) hipStreamDestroy(part.st);
    }
    if (v->bridge) (void) hipHostFree(v->bridge);
    delete v;
}

static bool init_stage(qz_vision * v, vision_stage & part) {
    if (hipSetDevice(part.dev) != hipSuccess ||
        hipStreamCreateWithFlags(&part.st, hipStreamNonBlocking) != hipSuccess) return false;
    // Convert a matmul tensor (F16, BF16, or F32) to F16 on GPU. BF16 converts in-place.
    auto as_f16 = [&](const char * n, int64_t expected_nel) -> const __half * {
        const qz_dev_tensor * t = part.ld.get(n);
        if (!t) return nullptr;
        const int64_t nel = t->ne0 * t->ne1;
        if (expected_nel > 0 && nel != expected_nel) return nullptr;
        if (t->type == GGML_TYPE_F16) return (const __half *) t->vals;
        if (t->type == GGML_TYPE_BF16) {
            v_bf16_to_f16_inplace<<<(nel + 255) / 256, 256, 0, part.st>>>((uint16_t *) t->vals, (size_t) nel);
            return (const __half *) t->vals;
        }
        if (t->type == GGML_TYPE_F32) {
            __half * buf = nullptr;
            qz_mem_scope mem("vision");
            if (qz_dmalloc(&buf, (size_t) nel * 2, "w_f16") != hipSuccess) return nullptr;
            part.extra_allocs.push_back(buf);
            v_f32_to_f16<<<(nel + 255) / 256, 256, 0, part.st>>>((const float *) t->vals, buf, (size_t) nel);
            return buf;
        }
        return nullptr;
    };
    auto f32 = [&](const char * n, int64_t len) -> const float * {
        const qz_dev_tensor * t = part.ld.get(n);
        if (!t || t->type != GGML_TYPE_F32 || t->ne0 * t->ne1 != len) return nullptr;
        return (const float *) t->vals;
    };

    if (&part == &v->stages.front()) {
        v->patch_w = as_f16("v.patch_embd.weight", (int64_t) V_K * V_D);
        v->pre_w = f32("v.pre_ln.weight", V_D);
        if (!v->patch_w || !v->pre_w) return false;
    }
    if (&part == &v->stages.back()) {
        v->mm_in_norm_w = f32("mm.input_norm.weight", V_D);
        v->merger_w = as_f16("mm.patch_merger.weight", (int64_t) V_MM * V_D);
        const qz_dev_tensor * m2 = part.ld.get("mm.2.weight");
        if (!m2 || m2->ne1 <= 0 || m2->ne1 > V_FF) return false;
        v->n_out = (int) m2->ne1;
        v->mm1_w = as_f16("mm.1.weight", (int64_t) V_D * v->n_out);
        v->mm2_w = as_f16("mm.2.weight", (int64_t) v->n_out * v->n_out);
        v->img_break = f32("v.token_embd.img_break", v->n_out);
        if (!v->mm_in_norm_w || !v->merger_w || !v->mm1_w || !v->mm2_w)
            return false;
    }
    char nm[64];
    for (int l = part.first; l < part.end; l++) {
        auto n = [&](const char * s) { snprintf(nm, sizeof nm, "v.blk.%d.%s", l, s); return nm; };
        vlayer y{};
        y.q_w    = as_f16(n("attn_q.weight"),    (int64_t) V_D * V_D);
        y.k_w    = as_f16(n("attn_k.weight"),    (int64_t) V_D * V_D);
        y.v_w    = as_f16(n("attn_v.weight"),    (int64_t) V_D * V_D);
        y.o_w    = as_f16(n("attn_out.weight"),  (int64_t) V_D * V_D);
        y.gate_w = as_f16(n("ffn_gate.weight"),  (int64_t) V_D * V_FF);
        y.up_w   = as_f16(n("ffn_up.weight"),    (int64_t) V_D * V_FF);
        y.down_w = as_f16(n("ffn_down.weight"),  (int64_t) V_FF * V_D);
        y.ln1_w  = f32(n("ln1.weight"), V_D);
        y.ln2_w  = f32(n("ln2.weight"), V_D);
        if (!y.q_w || !y.k_w || !y.v_w || !y.o_w || !y.gate_w || !y.up_w || !y.down_w || !y.ln1_w || !y.ln2_w)
            return false;
        part.L.push_back(y);
    }
    if (hipStreamSynchronize(part.st) != hipSuccess) return false;

    qz_mem_scope mem("vision");
    const size_t np = v->np_max;
    static_assert(V_FF == 3 * V_D, "QKV storage must fit the FFN scratch");
    return qz_dmalloc(&part.x, np * V_D * sizeof(float), "residual") == hipSuccess &&
           qz_dmalloc(&part.h, np * V_D * sizeof(__half), "norm") == hipSuccess &&
           qz_dmalloc(&part.y, np * V_FF * sizeof(float), "projections") == hipSuccess &&
           qz_dmalloc(&part.G, np * V_FF * sizeof(__half), "gate") == hipSuccess &&
           rocblas_create_handle(&part.blas) == rocblas_status_success &&
           rocblas_set_stream(part.blas, part.st) == rocblas_status_success;
}

qz_vision * qz_vision_load(const char * path) {
    if (qz_dev_select()) return nullptr;
    qz_gguf g;
    if (!g.open(path)) { fprintf(stderr, "quartz_vision(pixtral): cannot open %s\n", path); return nullptr; }
    if (proj_type(g) != "pixtral" || g.u32("clip.vision.embedding_length") != V_D ||
        g.u32("clip.vision.attention.head_count") != V_H || g.u32("clip.vision.patch_size") != V_PATCH ||
        g.u32("clip.vision.spatial_merge_size", 2) != V_MERGE || g.u32("clip.vision.feed_forward_length") != V_FF) {
        fprintf(stderr, "quartz_vision(pixtral): %s is not a supported pixtral projector\n", path); return nullptr;
    }
    const int nl = (int) g.u32("clip.vision.block_count");
    qz_vision * v = new qz_vision;
    v->eps = g.f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    v->theta = g.f32("clip.rope.freq_base", 10000.f);
    v->image_size = (int) g.u32("clip.vision.image_size", 1540);
    auto fail = [&](const char * what) { fprintf(stderr, "quartz_vision(pixtral): %s\n", what); qz_vision_free(v); return (qz_vision *) nullptr; };
    if (nl < 1 || v->image_size < V_PATCH * V_MERGE || v->image_size > 1024 * V_PATCH * V_MERGE)
        return fail("invalid vision dimensions");
    const int side_tok = (v->image_size + V_PATCH * V_MERGE - 1) / (V_PATCH * V_MERGE);
    v->max_tok = std::clamp(qz_env_int("QZ_IMG_MAX_TOKENS", side_tok * side_tok), 1, side_tok * side_tok);
    v->np_max = v->max_tok * V_MERGE * V_MERGE;
    // The 6-head language shard leaves about 950 MiB less room on card 0.
    // Put 5/13/12 of the 30 blocks on TP3, leaving space for the final MLP.
    const int count = qz_ncard == 3 && nl >= 3 ? 3 : 1;
    v->stages.resize(count);
    const int first_end = std::max(1, nl / 6);
    const int cuts[] = {0, first_end, first_end + (nl - first_end + 1) / 2, nl};
    std::vector<qz_load_target> targets;
    for (int c = 0; c < count; ++c) {
        auto & part = v->stages[c];
        part.dev = qz_dev_of(c);
        part.first = cuts[c];
        part.end = count == 1 ? nl : cuts[c + 1];
        part.ld.skip = [first = part.first, end = part.end, nl](const char * name) {
            int layer;
            if (sscanf(name, "v.blk.%d.", &layer) == 1) return layer < first || layer >= end;
            const bool input = !strcmp(name, "v.patch_embd.weight") || !strcmp(name, "v.pre_ln.weight");
            return input ? first != 0 : end != nl;
        };
        targets.push_back({&part.ld, part.dev, c});
    }
    qz_mem_scope mem("vision");
    if (!qz_load_weights(path, g, targets)) return fail("weights failed to load");
    for (auto & part : v->stages) {
        if (!init_stage(v, part)) return fail("stage tensors or scratch allocation failed");
        fprintf(stderr, "quartz_vision(pixtral): HIP %d layers %d..%d, %.1f MiB weights\n",
                part.dev, part.first, part.end - 1, part.ld.need_bytes / 1048576.);
    }
    const size_t max_out_tok = (size_t) v->max_tok + side_tok;
    if (qz_dmalloc(&v->out, max_out_tok * v->n_out * sizeof(float), "out") != hipSuccess)
        return fail("output allocation failed");
    if (count > 1 && hipHostMalloc(&v->bridge, v->bridge_floats * sizeof(float), hipHostMallocPortable) != hipSuccess)
        return fail("vision transfer buffer allocation failed");
    fprintf(stderr, "quartz_vision(pixtral): loaded %d layers, D=%d -> %d, max_size=%d\n", nl, V_D, v->n_out, v->image_size);
    return v;
}

int qz_vision_n_embd(const qz_vision * v) { return v->n_out; }
double qz_vision_last_ms(const qz_vision * v) { return v->ms; }

int qz_vision_copy_rows(const qz_vision * v, float * host) {
    int previous;
    VCHK(hipGetDevice(&previous));
    VCHK(hipSetDevice(v->stages.back().dev));
    const auto rc = hipMemcpy(host, v->out, (size_t) v->n_tok * v->n_out * sizeof(float), hipMemcpyDeviceToHost);
    VCHK(hipSetDevice(previous));
    VCHK(rc);
    return v->n_tok;
}

// Peer access is unavailable on this host. Only the residual moves at
// each stage boundary, in bounded chunks, without rounding to FP16.
static int transfer_residual(qz_vision * v, vision_stage & src, vision_stage & dst, size_t n) {
    VCHK(hipSetDevice(src.dev));
    VCHK(hipStreamSynchronize(src.st));
    for (size_t off = 0; off < n; off += v->bridge_floats) {
        const size_t bytes = std::min(n - off, v->bridge_floats) * sizeof(float);
        VCHK(hipSetDevice(src.dev));
        VCHK(hipMemcpy(v->bridge, src.x + off, bytes, hipMemcpyDeviceToHost));
        VCHK(hipSetDevice(dst.dev));
        VCHK(hipMemcpyAsync(dst.x + off, v->bridge, bytes, hipMemcpyHostToDevice, dst.st));
        VCHK(hipStreamSynchronize(dst.st));
    }
    return 0;
}

static int encode_stage(qz_vision * v, vision_stage & part, int N, int pw) {
    VCHK(hipSetDevice(part.dev));
    hipStream_t s = part.st;
    const size_t nd = (size_t) N * V_D;
    const size_t nff = (size_t) N * V_FF;
    // After RoPE, y is idle until the output projection. Lay the FP32
    // scores and FP16 probabilities side by side in it, chunking queries.
    const size_t scores = std::min(V_SBUF, (size_t) v->np_max * V_FF * sizeof(float) /
                                            (sizeof(float) + sizeof(__half)));
    const int qc = (int) std::min<size_t>(N, scores / ((size_t) V_H * N));
    float * S = part.y;
    __half * Pa = reinterpret_cast<__half *>(S + scores);
    __half * Q = part.G, * K = Q + nd, * V = K + nd, * O = part.h;
    const float scale = 1.f / std::sqrt((float) V_HD), one = 1.f, zero = 0.f;

    for (const vlayer & l : part.L) {
        v_rmsnorm<__half><<<N, 256, 0, s>>>(part.x, l.ln1_w, v->eps, part.h);
        if (vgemm(part.blas, l.q_w, part.h, part.y,          false, V_D, N, V_D) ||
            vgemm(part.blas, l.k_w, part.h, part.y + nd,     false, V_D, N, V_D) ||
            vgemm(part.blas, l.v_w, part.h, part.y + 2 * nd, false, V_D, N, V_D)) return -1;
        v_qkv_rope<<<N, 256, 0, s>>>(part.y, nd, pw, v->theta, Q, K, V);

        for (int q0 = 0; q0 < N; q0 += qc) {
            const int nq = std::min(qc, N - q0);
            VBLAS(rocblas_gemm_strided_batched_ex(part.blas, rocblas_operation_transpose, rocblas_operation_none, N, nq, V_HD, &scale,
                                                  K, rocblas_datatype_f16_r, V_D, V_HD,
                                                  Q + (size_t) q0 * V_D, rocblas_datatype_f16_r, V_D, V_HD, &zero,
                                                  S, rocblas_datatype_f32_r, N, (rocblas_stride) nq * N,
                                                  S, rocblas_datatype_f32_r, N, (rocblas_stride) nq * N, V_H,
                                                  rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
            v_softmax<<<V_H * nq, 256, 0, s>>>(S, N, Pa);
            VBLAS(rocblas_gemm_strided_batched_ex(part.blas, rocblas_operation_none, rocblas_operation_none, V_HD, nq, N, &one,
                                                  V, rocblas_datatype_f16_r, V_D, V_HD,
                                                  Pa, rocblas_datatype_f16_r, N, (rocblas_stride) nq * N, &zero,
                                                  O + (size_t) q0 * V_D, rocblas_datatype_f16_r, V_D, V_HD,
                                                  O + (size_t) q0 * V_D, rocblas_datatype_f16_r, V_D, V_HD, V_H,
                                                  rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        }
        if (vgemm(part.blas, l.o_w, O, part.y, false, V_D, N, V_D)) return -1;
        v_add_resid<<<(nd + 255) / 256, 256, 0, s>>>(part.x, part.y, nd);

        // SwiGLU FFN: down(silu(gate(h)) * up(h))
        v_rmsnorm<__half><<<N, 256, 0, s>>>(part.x, l.ln2_w, v->eps, part.h);
        if (vgemm(part.blas, l.gate_w, part.h, part.y, false, V_FF, N, V_D)) return -1;
        v_silu_f16<<<(nff + 255) / 256, 256, 0, s>>>(part.y, part.G, nff);
        if (vgemm(part.blas, l.up_w, part.h, part.y, false, V_FF, N, V_D)) return -1;
        v_mul_f16<<<(nff + 255) / 256, 256, 0, s>>>(part.y, part.G, nff);
        if (vgemm(part.blas, l.down_w, part.G, part.y, false, V_D, N, V_FF)) return -1;
        v_add_resid<<<(nd + 255) / 256, 256, 0, s>>>(part.x, part.y, nd);
    }

    VCHK(hipGetLastError());
    return 0;
}

int qz_vision_encode_rgb(qz_vision * v, const unsigned char * rgb, int w, int h, int * nx_out, int * ny_out) {
    if (w <= 0 || h <= 0) return -1;
    const auto t0 = std::chrono::steady_clock::now();
    const int al = V_PATCH * V_MERGE;   // 28

    // Pixtral longest_edge resize: scale down proportionally if max(w,h) > image_size,
    // then round each side to nearest positive multiple of 28 within max_tok.
    double rw = (double) w, rh = (double) h;
    const double longest = std::max(rw, rh);
    if (longest > (double) v->image_size) {
        const double s = (double) v->image_size / longest;
        rw *= s;
        rh *= s;
    }
    int W = std::max(al, (int) std::round(rw / (double) al) * al);
    int H = std::max(al, (int) std::round(rh / (double) al) * al);
    if (W > v->image_size) W = (v->image_size / al) * al;
    if (H > v->image_size) H = (v->image_size / al) * al;
    const int64_t maxp = (int64_t) v->max_tok * al * al;
    if ((int64_t) W * H > maxp) {
        const double beta = std::sqrt((double) W * H / (double) maxp);
        W = std::max(al, (int) std::floor(W / beta / al) * al);
        H = std::max(al, (int) std::floor(H / beta / al) * al);
    }

    std::vector<unsigned char> img;
    if (W == w && H == h) {
        img.assign(rgb, rgb + (size_t) w * h * 3);
    } else {
        qz_img::resize_bicubic(rgb, w, h, img, W, H);
    }

    const int pw = W / V_PATCH, ph = H / V_PATCH, N = pw * ph;
    const int nx = pw / V_MERGE, ny = ph / V_MERGE, T_grid = nx * ny;
    const int T_out = v->img_break ? (T_grid + ny - 1) : T_grid;
    if (T_grid > v->max_tok || N > v->np_max) {
        fprintf(stderr, "quartz_vision(pixtral): %dx%d tokens over limit\n", nx, ny);
        return -1;
    }

    auto & first = v->stages.front();
    VCHK(hipSetDevice(first.dev));
    hipStream_t s = first.st;
    if (img.size() > v->rgb_cap) {
        if (v->rgb) (void) qz_dfree(v->rgb);
        v->rgb = nullptr;
        v->rgb_cap = 0;
        qz_mem_scope mem("vision");
        VCHK(qz_dmalloc(&v->rgb, img.size(), "image"));
        v->rgb_cap = img.size();
    }
    VCHK(hipMemcpyAsync(v->rgb, img.data(), img.size(), hipMemcpyHostToDevice, s));

    __half * patches = reinterpret_cast<__half *>(first.y);
    // Patchify + patch_embd + pre_ln (RMSNorm)
    v_patchify<<<N, 256, 0, s>>>(v->rgb, W, pw, v->mean[0], v->mean[1], v->mean[2],
                                 v->istd[0], v->istd[1], v->istd[2], patches);
    if (vgemm(first.blas, v->patch_w, patches, first.x, false, V_D, N, V_K)) return -1;
    v_rmsnorm<float><<<N, 256, 0, s>>>(first.x, v->pre_w, v->eps, first.x);

    for (size_t i = 0; i < v->stages.size(); ++i) {
        auto & part = v->stages[i];
        if (i && transfer_residual(v, v->stages[i-1], part, (size_t) N * V_D)) return -1;
        if (encode_stage(v, part, N, pw)) return -1;
    }
    auto & last = v->stages.back();
    s = last.st;
    // Patch merger: mm.input_norm -> 2x2 unfold (into last.h, exact same size N*V_D) -> mm.patch_merger -> mm.1 -> GELU-tanh -> mm.2
    v_rmsnorm<float><<<N, 256, 0, s>>>(last.x, v->mm_in_norm_w, v->eps, last.x);
    v_merge_unfold<<<T_grid, 256, 0, s>>>(last.x, pw, last.h);
    if (vgemm(last.blas, v->merger_w, last.h, last.y, false, V_D, T_grid, V_MM)) return -1;
    v_f32_to_f16<<<((size_t) T_grid * V_D + 255) / 256, 256, 0, s>>>(last.y, last.h, (size_t) T_grid * V_D);
    if (vgemm(last.blas, v->mm1_w, last.h, last.y, false, v->n_out, T_grid, V_D)) return -1;
    v_gelu_tanh_f16<<<((size_t) T_grid * v->n_out + 255) / 256, 256, 0, s>>>(last.y, last.G, (size_t) T_grid * v->n_out);

    if (v->img_break) {
        if (vgemm(last.blas, v->mm2_w, last.G, last.y, false, v->n_out, T_grid, v->n_out)) return -1;
        v_insert_breaks<<<T_out, 256, 0, s>>>(last.y, v->img_break, nx, v->n_out, v->out);
    } else {
        if (vgemm(last.blas, v->mm2_w, last.G, v->out, false, v->n_out, T_grid, v->n_out)) return -1;
    }

    VCHK(hipGetLastError());
    VCHK(hipStreamSynchronize(s));
    v->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    v->n_tok = T_out;
    if (nx_out) *nx_out = nx;
    if (ny_out) *ny_out = ny;
    return T_out;
}

}   // namespace pixtral
