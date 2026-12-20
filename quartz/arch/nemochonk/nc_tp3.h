// TP3 decode and speculative verification on gfx906.
#pragma once
#include "nc_kernels.h"
#include <type_traits>

namespace nc {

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
        float * __restrict__ scores, float * __restrict__ gathered, int n, int top_k = 2048, const int *pages = nullptr) {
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
    const int8_t * k = keys + (size_t) p * 256;
    q += h * 256;
    float dot = (q[lane] * 0.0625f * k[lane] + q[lane + 64] * 0.0625f * k[lane + 64]
                     + q[lane + 128] * 0.0625f * k[lane + 128] + q[lane + 192] * 0.0625f * k[lane + 192]) * ks[p];
    // Round scaling before the wave sum, even when clang can fuse its first add.
    asm("" : "+v"(dot));
    const float score = nc_wsum64(dot);
    if (lane == 0) scores[h * n + i] = score;
    if (h == 0) {
        const float scale = vs[p];
        #pragma unroll
        for (int j = lane; j < 256; j += 64)
            gathered[i * 256 + j] = values[(size_t) p * 256 + j] * scale;
    }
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

// Card 1 reads both peers from mapped memory and publishes the result in
// the middle slot while keeping its own copy in VRAM.
__global__ void __launch_bounds__(256) k_nc_bulk_sum(float4 * buf, float4 * slots, int n4, int stride4) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n4) return;
    const float4 sum = nc_sum_three(slots[i], buf[i], slots[2*stride4 + i]);
    buf[i] = sum;
    slots[stride4 + i] = sum;
}

// One block per GPU publishes its vector to coherent host memory, then reads
// the other two in parallel. Reaching round r+1 implies that all r inputs were
// published. Reaching r+2 implies all readers finished r, so two banks suffice.
struct nc_host_exchange {
    struct alignas(64) slot {
        float4 data[5 * 3072 / 4];
        uint32_t ready;
    };
    slot bank[2][3];
    uint32_t failed;
};

__global__ void __launch_bounds__(256) k_nc_host_sum(
        float4 * buf, nc_host_exchange * exchange, int c, int n4, uint32_t round) {
    auto * slots = exchange->bank[round & 1];
    const int tid = threadIdx.x;
    for (int i = tid; i < n4; i += 256) slots[c].data[i] = buf[i];
    __threadfence_system();
    __syncthreads();
    __shared__ int failed;
    if (tid == 0) {
        __hip_atomic_store(&slots[c].ready, round, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const auto start = clock64();
        failed = 0;
        for (int peer = 0; peer < 3; ++peer) {
            if (peer == c) continue;
            while (__hip_atomic_load(&slots[peer].ready, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != round) {
                if (clock64() - start > 2000000000LL ||
                    __hip_atomic_load(&exchange->failed, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)) {
                    __hip_atomic_store(&exchange->failed, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    failed = 1;
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
    if (failed) return;
    __builtin_amdgcn_buffer_wbinvl1();
    // Match the staging path's addition order on every GPU.
    for (int i = tid; i < n4; i += 256) {
        const float4 a = c == 0 ? buf[i] : slots[0].data[i];
        const float4 b = c == 1 ? buf[i] : slots[1].data[i];
        const float4 d = c == 2 ? buf[i] : slots[2].data[i];
        buf[i] = nc_sum_three(a, b, d);
    }
}

} // namespace nc
