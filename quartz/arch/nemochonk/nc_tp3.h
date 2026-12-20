// TP3 decode and speculative verification on gfx906.
#pragma once
#include "nc_kernels.h"
#include <type_traits>

namespace nc {

// The 512-to-10 router has exactly eight candidates per lane. Constant
// subscripts keep them in registers. Preserve smaller-ID ties and the
// sequential FP32 sum used by k_nc_router_topk.
__global__ void __launch_bounds__(64) k_nc_tp3_top10(
        const float * __restrict__ logits, const float * __restrict__ bias,
        int32_t * __restrict__ ids, float * __restrict__ weights,
        float scale, bool normalize, bool bias_on_logits) {
    const int row = blockIdx.x, lane = threadIdx.x;
    float scores[8], probs[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int id = i*64 + lane;
        const float v = logits[row*512 + id];
        probs[i] = nc_sigmoid(v);
        scores[i] = (bias_on_logits ? v : probs[i]) + (bias ? bias[id] : 0.0f);
    }
    float sum = 0, selected = 0;
    int winner = 0;
    #pragma unroll 1
    for (int rank = 0; rank < 10; ++rank) {
        float best = -1e30f, p = 0;
        int id = 512;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (scores[i] > best || (scores[i] == best && id == 512)) {
                best = scores[i];
                id = i*64 + lane;
                p = probs[i];
            }
        }
        #pragma unroll
        for (int off = 32; off; off /= 2) {
            float other = __shfl_xor(best, off, 64);
            int index = __shfl_xor(id, off, 64);
            if (other > best || (other == best && index < id)) {
                best = other;
                id = index;
            }
        }
        p = __shfl(p, id & 63, 64);
        sum += p;
        if (lane == rank) { winner = id; selected = p; }
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            if (id == i*64 + lane) scores[i] = -1e30f;
    }
    if (lane < 10) {
        const float inv = (normalize && sum > 1e-20f) ? scale/sum : scale;
        ids[row*10+lane] = winner;
        weights[row*10+lane] = selected * inv;
    }
}

// Four columns per block. The two halves work through even and odd experts
// concurrently. Only the final pass combines the ten partials, in exactly
// the lane and expert order of k_nc_moe_down_mxfp4.
__global__ void __launch_bounds__(256) k_nc_tp3_expert_down(
        const int8_t * __restrict__ act, const float * __restrict__ scales,
        const uint8_t * __restrict__ weights, const uint8_t * __restrict__ exponents,
        const int32_t * __restrict__ ids, const float * __restrict__ probs,
        float * __restrict__ out, int k) {
    __shared__ float partial[10][128];
    const int row = blockIdx.y, j = threadIdx.x % 128;
    const int lane = j % 32, col = blockIdx.x * 4 + j / 32;
    const int blocks = k / 32;
    const auto *a = reinterpret_cast<const int4 *>(act);
    const auto *w = reinterpret_cast<const uint4 *>(weights);
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        const int expert = i * 2 + threadIdx.x / 128;
        const int slot = row * 10 + expert;
        const size_t wb = (size_t(ids[slot]) * 768 + col) * blocks;
        const int ab = slot * blocks;
        float sum = 0;
        #pragma unroll
        for (int b = lane; b < 64; b += 32) {
            if (b < blocks)
                sum += nc_mxfp4_dot32(w[wb+b], exponents[wb+b],
                                      a[2*(ab+b)], a[2*(ab+b)+1], scales[ab+b]);
        }
        partial[expert][j] = sum;
    }
    __syncthreads();
    if (threadIdx.x >= 128) return;
    float total = 0;
    #pragma unroll
    for (int expert = 0; expert < 10; ++expert)
        total = __builtin_fmaf(probs[row*10+expert], partial[expert][j], total);
    total = nc_wsum32(total);
    if (!lane) out[row*768+col] = total;
}

// Share the router weight reads across verification rows. The FP32 dot
// products keep k_nc_gemv_f32's aligned float4 order and wave reduction.
template<int T>
__global__ void __launch_bounds__(256) k_nc_tp3_router(
        const float4 * __restrict__ a, const float4 * __restrict__ w, float * __restrict__ out) {
    const int lane = threadIdx.x & 63, col = blockIdx.x * 4 + threadIdx.x / 64;
    float sum[T] = {};
    #pragma unroll 2
    for (int j = lane; j < 768; j += 64) {
        const float4 b = w[col*768+j];
        #pragma unroll
        for (int r = 0; r < T; ++r) {
            const float4 x = a[r*768+j];
            sum[r] = __builtin_fmaf(x.x, b.x, sum[r]);
            sum[r] = __builtin_fmaf(x.y, b.y, sum[r]);
            sum[r] = __builtin_fmaf(x.z, b.z, sum[r]);
            sum[r] = __builtin_fmaf(x.w, b.w, sum[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < T; ++r) {
        const float v = nc_wsum64(sum[r]);
        if (!lane) out[r*512+col] = v;
    }
}

// Load a weight vector once for the entire verification batch. Use the same
// fdot2 accumulation and reduction order as k_nc_gemv_f16 for each row.
template<int T>
__global__ void __launch_bounds__(256) k_nc_tp3_verify_f16(
        const float * __restrict__ a, const __half * __restrict__ w,
        float * __restrict__ out, int k, int n, float scale) {
    const int col = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (col >= n) return;
    const int lane = threadIdx.x & 63;
    const uint4 * w4 = (const uint4 *)(w + (size_t) col * k);
    float sums[T] = {};
    for (int i = lane; i < k / 8; i += 64) {
        const uint4 v = w4[i];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 * row = (const float4 *)(a + t * k);
            sums[t] = nc_fdot2_u4(row[2*i], row[2*i+1], v, sums[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sum = nc_wsum64(sums[t]) * scale;
        if (lane == 0) out[t*n + col] = sum;
    }
}

// Prepack a 3072-wide input only once. Keep six bundles of eight per lane
// in the original order. Fully unrolling this loop increases register pressure.
struct nc_projection {
    const uint4 * w;
    float * out;
    int cols;
};

template<int T>
__device__ __forceinline__ void nc_project_packed(
        const uint4 * __restrict__ a, nc_projection p, int col, float scale) {
    if (col >= p.cols) return;
    constexpr int stride = 3072 / 8;
    const int lane = threadIdx.x & 63;
    float sums[T] = {};
    #pragma unroll 2
    for (int j = lane; j < stride; j += 64) {
        const uint4 w = p.w[col * stride + j];
        #pragma unroll
        for (int t = 0; t < T; ++t)
            sums[t] = nc_fdot2_u4_h(a[t * stride + j], w, sums[t]);
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = nc_wsum64(sums[t]) * scale;
        if (lane == 0) p.out[t * p.cols + col] = v;
    }
}

template<int T>
__global__ void __launch_bounds__(256) k_nc_packed_projection(
        const uint4 * a, nc_projection p, float scale) {
    nc_project_packed<T>(a, p, blockIdx.x * 4 + (threadIdx.x >> 6), scale);
}

// All four projections see the same normalized activation. Route a whole
// wave at a time to one matrix without concatenating weights in VRAM.
template<int T>
__global__ void __launch_bounds__(256) k_nc_packed_gdp(
        const uint4 * a, nc_projection q, nc_projection k, nc_projection v, nc_projection g) {
    int col = blockIdx.x * 4 + (threadIdx.x >> 6);
    nc_projection p = q;
    if (col >= q.cols) {
        col -= q.cols;
        p = k;
        if (col >= k.cols) {
            col -= k.cols;
            p = v;
            if (col >= v.cols) {
                col -= v.cols;
                p = g;
            }
        }
    }
    nc_project_packed<T>(a, p, col, 1.0f);
}

// Reuse the rocBLAS input buffer on the same stream. The small-row path
// doesn't need its contents. Never reuse a pack across distinct inputs.
inline void nc_launch_packed(hipStream_t st, const float * a, __half * scratch,
                             int rows, nc_projection q, float scale = 1.0f,
                             nc_projection k = {}, nc_projection v = {}, nc_projection g = {}) {
    k_nc_f32_to_f16<<<rows * 3, 256, 0, st>>>(a, scratch, rows * 3072);
    auto * packed = reinterpret_cast<const uint4 *>(scratch);
    const int grid = (q.cols + k.cols + v.cols + g.cols + 3) / 4;
    auto launch = [&](auto count) {
        constexpr int T = decltype(count)::value;
        if (k.w) k_nc_packed_gdp<T><<<grid, 256, 0, st>>>(packed, q, k, v, g);
        else k_nc_packed_projection<T><<<grid, 256, 0, st>>>(packed, q, scale);
    };
    switch (rows) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
    }
}

// Each wave scores one (head, key) pair with the same FP32 reduction as
// k_nc_mqa_attn. Gather and dequantize each V just once across all the heads.
__global__ void __launch_bounds__(256) k_nc_decode_scores(
        const float * __restrict__ q, const int8_t * __restrict__ keys, const float * ks,
        const int8_t * __restrict__ values, const float * vs, const int32_t * sel,
        float * __restrict__ scores, float * __restrict__ gathered, int n, int top_k = 2048, const int *pages = nullptr,
        const __half *fp_keys = nullptr, const __half *fp_values = nullptr, int fp_rows = 0) {
    const int row = blockIdx.z;
    const int stride = min(n + (int) gridDim.z - 1, top_k);
    q += row * gridDim.y * 256;
    scores += row * gridDim.y * stride;
    gathered += row * stride * 256;
    if (sel) sel = n + row > top_k ? sel + row * top_k : nullptr;
    n = min(n + row, top_k);
    const int i = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (i >= n) return;
    const int h = blockIdx.y, lane = threadIdx.x & 63;
    const int p = nc_physical(pages, sel ? sel[i] : i);
    q += h * 256;
    float dot;
    if (p < fp_rows) {
        const __half *k = fp_keys + (size_t) p * 256;
        dot = q[lane] * 0.0625f * __half2float(k[lane]) + q[lane + 64] * 0.0625f * __half2float(k[lane + 64])
            + q[lane + 128] * 0.0625f * __half2float(k[lane + 128]) + q[lane + 192] * 0.0625f * __half2float(k[lane + 192]);
        if (h == 0) {
            #pragma unroll
            for (int j = lane; j < 256; j += 64)
                gathered[i * 256 + j] = __half2float(fp_values[(size_t) p * 256 + j]);
        }
    } else {
        const int r = p - fp_rows;
        const int8_t *k = keys + (size_t) r * 256;
        dot = (q[lane] * 0.0625f * k[lane] + q[lane + 64] * 0.0625f * k[lane + 64]
             + q[lane + 128] * 0.0625f * k[lane + 128] + q[lane + 192] * 0.0625f * k[lane + 192]) * ks[r];
        if (h == 0) {
            const float scale = vs[r];
            #pragma unroll
            for (int j = lane; j < 256; j += 64)
                gathered[i * 256 + j] = values[(size_t) r * 256 + j] * scale;
        }
    }
    // Round scaling before the wave sum, even when clang can fuse its first add.
    asm("" : "+v"(dot));
    const float score = nc_wsum64(dot);
    if (lane == 0) scores[h * n + i] = score;
}

// Compute the running maximum for 64 keys in parallel. Each weight uses
// the same before/after maxima as the scalar online softmax. Accumulate
// in key order so the result still matches k_nc_mqa_attn exactly.
constexpr int decode_max_keys = 2048;
__global__ void __launch_bounds__(256) k_nc_decode_weighted_sum(
        const float * __restrict__ scores, const float * __restrict__ gathered,
        float * __restrict__ out, int n, int top_k = 2048) {
    const int row = blockIdx.y;
    const int stride = min(n + (int) gridDim.y - 1, top_k);
    scores += row * gridDim.x * stride;
    gathered += row * stride * 256;
    out += row * gridDim.x * 256;
    n = min(n + row, top_k);
    __shared__ float2 weights[decode_max_keys];
    const int h = blockIdx.x, d = threadIdx.x;
    if (d < 64) {
        float carry = -1e30f;
        for (int i = 0; i < n; i += 64) {
            const float s = i + d < n ? scores[h * n + i + d] : -1e30f;
            float m = fmaxf(s, carry);
            #pragma unroll
            for (int step = 1; step < 64; step *= 2)
                m = fmaxf(m, __shfl_up(m, step, 64));
            float prev = __shfl_up(m, 1, 64);
            if (d == 0) prev = carry;
            weights[i + d] = make_float2(expf(prev - m), expf(s - m));
            carry = __shfl(m, 63, 64);
        }
    }
    __syncthreads();

    // Issue independent loads in full tiles to hide memory latency.
    float sum = 0, acc = 0;
    constexpr int tile = 64;
    int i = 0;
    for (; i + tile <= n; i += tile) {
        float v[tile];
        #pragma unroll
        for (int j = 0; j < tile; ++j) v[j] = gathered[(i + j) * 256 + d];
        #pragma unroll
        for (int j = 0; j < tile; ++j) {
            const float2 w = weights[i + j];
            sum = sum * w.x + w.y;
            acc = acc * w.x + w.y * v[j];
        }
    }
    for (; i < n; ++i) {
        const float2 w = weights[i];
        sum = sum * w.x + w.y;
        acc = acc * w.x + w.y * gathered[i * 256 + d];
    }
    out[h * 256 + d] = acc * (sum > 0 ? 1.0f / sum : 0.0f);
}

// Preserve the same FP32 addition order across prefill, verification and decode.
__device__ __forceinline__ float4 nc_sum_three(float4 a, float4 b, float4 c) {
    return make_float4(a.x+b.x+c.x, a.y+b.y+c.y, a.z+b.z+c.z, a.w+b.w+c.w);
}

// TP3 stores the recurrent projections separately. Parallelize over time
// while retaining the scalar convolution's FMA order and three-row history.
// A second launch commits history only after all readers have finished.
template<bool Commit>
__global__ void k_nc_tp3_conv(const float *q, const float *k, const float *v,
                               const float *weights, float *hist, float *out, int heads, int rows) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int width = heads * 704;
    if (ch >= width) return;
    const int a = heads * 128, b = heads * 512;
    const float *x = ch < a ? q + ch : ch < b ? k + (ch-a) : v + (ch-b);
    const int stride = ch < a ? a : ch < b ? b-a : width-b;
    const int t = blockIdx.y;
    if constexpr (Commit) {
        hist[t*width + ch] = x[(rows-3+t)*stride];
    } else {
        auto read = [&](int i) { return i < 0 ? hist[(i+3)*width + ch] : x[i*stride]; };
        const float4 w = ((const float4 *)weights)[ch];
        const float pair = __builtin_fmaf(read(t-3), w.x, read(t-2) * w.y);
        const float y = __builtin_fmaf(read(t), w.w, __builtin_fmaf(read(t-1), w.z, pair));
        out[t*width + ch] = nc_silu(y);
    }
}

// Expand identical inputs in rank order on every card. Each GPU reads
// its own packed contribution locally and the other two from pinned RAM.
template<bool Q8>
__global__ void k_nc_tp3_gather(float *out, const float *a, const float *b, const float *c, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n/4) return;
    auto read = [&](const float *p) {
        if constexpr (Q8) {
            const char4 v = ((const char4 *)p)[i];
            const float s = p[n/4 + i/8];
            return make_float4(v.x*s, v.y*s, v.z*s, v.w*s);
        } else {
            const __half2 *h = (const __half2 *)p;
            const float2 x = __half22float2(h[2*i]), y = __half22float2(h[2*i+1]);
            return make_float4(x.x, x.y, y.x, y.y);
        }
    };
    ((float4 *)out)[i] = nc_sum_three(read(a), read(b), read(c));
}

// Card 1 reads both peers from mapped memory and publishes the result in
// the middle slot while keeping its own copy in VRAM.
__global__ void __launch_bounds__(256) k_nc_bulk_sum(float4 * buf, float4 * slots, int n4, int stride4) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n4) return;
    const float4 sum = nc_sum_three(slots[i], buf[i], slots[2*stride4 + i]);
    buf[i] = sum;
    slots[stride4 + i] = sum;
}

// Each block handles one 4 KiB stripe at a time. Only a small fixed grid
// waits for peers, even for a full prefill chunk. The two senders cannot
// publish stripe r+1 until they have consumed r. That also keeps the relay
// from overwriting r before both readers finish.
struct nc_relay {
    static constexpr int blocks = 32;
    struct alignas(64) signal { uint32_t ready; };
    struct slot {
        float4 data[blocks * 256];
        signal flags[blocks];
    } slots[3];
};

__device__ __forceinline__ bool nc_wait_ready(uint32_t *flag, uint32_t round, uint32_t *failed) {
    const auto start = clock64();
    while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != round) {
        if (clock64() - start > 2000000000LL ||
            __hip_atomic_load(failed, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)) {
            __hip_atomic_store(failed, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            return false;
        }
        __builtin_amdgcn_s_sleep(1);
    }
    return true;
}

// Rank 2 can reduce through host memory on its dedicated PCIe path.
// Alternatively rank 1 reduces, exchanging with rank 0 via posted writes
// to uncached peer VRAM. Signals and the third rank always use host RAM.
__global__ void __launch_bounds__(256) k_nc_relay_sum(
        float4 *buf, nc_relay *relay, uint32_t *failed, int c, int n4, uint32_t round,
        float4 *inbox, float4 *outbox, int leader) {
    const int tid = threadIdx.x, b = blockIdx.x, j = b * 256 + tid;
    auto *slots = relay->slots;
    __shared__ int ok;
    for (int start = 0; start < n4; start += gridDim.x * 256, ++round) {
        // The tail still participates in the handshake on all blocks.
        const int i = start + j;
        if (c != leader) {
            if (i < n4) (outbox ? outbox : slots[c].data)[j] = buf[i];
            __threadfence_system();
            __syncthreads();
            if (tid == 0) {
                __hip_atomic_store(&slots[c].flags[b].ready, round, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                ok = nc_wait_ready(&slots[leader].flags[b].ready, round, failed);
            }
            __syncthreads();
            if (!ok) return;
            __builtin_amdgcn_buffer_wbinvl1();
            if (i < n4) buf[i] = (inbox ? inbox : slots[leader].data)[j];
        } else {
            if (tid == 0)
                ok = nc_wait_ready(&slots[0].flags[b].ready, round, failed) &&
                     nc_wait_ready(&slots[3-leader].flags[b].ready, round, failed);
            __syncthreads();
            if (!ok) return;
            __builtin_amdgcn_buffer_wbinvl1();
            if (i < n4) {
                const float4 a = (inbox ? inbox : slots[0].data)[j];
                const float4 sum = leader == 2 ? nc_sum_three(a, slots[1].data[j], buf[i])
                                               : nc_sum_three(a, buf[i], slots[2].data[j]);
                buf[i] = sum;
                slots[leader].data[j] = sum;
                if (outbox) outbox[j] = sum;
            }
            __threadfence_system();
            __syncthreads();
            if (tid == 0)
                __hip_atomic_store(&slots[c].flags[b].ready, round, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        __syncthreads();
    }
}

// Each block publishes one slice to coherent host memory, then reads
// the other two in parallel. Reaching round r+1 implies that all r inputs were
// published. Reaching r+2 implies all readers finished r, so two banks suffice.
struct nc_host_exchange {
    struct alignas(64) slot {
        float4 data[5 * 3072 / 4];
        nc_relay::signal flags[15];  // 5 rows x 3 blocks of 256 float4 values
    };
    slot bank[2][3];
    uint32_t failed;
};

__global__ void __launch_bounds__(256) k_nc_host_sum(
        float4 * buf, nc_host_exchange * exchange, int c, int n4, uint32_t round) {
    auto * slots = exchange->bank[round & 1];
    const int tid = threadIdx.x, b = blockIdx.x;
    const int first = b * 256 + tid, step = gridDim.x * 256;
    for (int i = first; i < n4; i += step) slots[c].data[i] = buf[i];
    __threadfence_system();
    __syncthreads();
    __shared__ int failed;
    if (tid == 0) {
        __hip_atomic_store(&slots[c].flags[b].ready, round, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        failed = 0;
        for (int peer = 0; peer < 3; ++peer) {
            if (peer != c && !nc_wait_ready(&slots[peer].flags[b].ready, round, &exchange->failed)) {
                failed = 1;
                break;
            }
        }
    }
    __syncthreads();
    if (failed) return;
    __builtin_amdgcn_buffer_wbinvl1();
    // Match the staging path's addition order on every GPU.
    for (int i = first; i < n4; i += step) {
        const float4 a = c == 0 ? buf[i] : slots[0].data[i];
        const float4 b = c == 1 ? buf[i] : slots[1].data[i];
        const float4 d = c == 2 ? buf[i] : slots[2].data[i];
        buf[i] = nc_sum_three(a, b, d);
    }
}

} // namespace nc
