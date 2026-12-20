// Sparse decode indexer for TP3. Reuse the verification scorer and its
// two 12-bit histograms, but never race for output slots at the cutoff.
#pragma once
#include "kernels/dev.h"
#include "nc_mtp.h"
#include <type_traits>

namespace nc {

constexpr int nc_hist_words = 8196; // two histograms, then four metadata words
constexpr int nc_rank_waves = 256;

__device__ __forceinline__ uint32_t nc_index_key(float score) {
    const uint32_t u = __float_as_uint(score);
    return ((u & 0x80000000u) ? ~u : u ^ 0x80000000u) >> 8;
}

template<bool Fine>
__global__ void k_nc_index_hist(const float *scores, uint32_t *work, int pos, int stride) {
    const int row = blockIdx.y;
    const int n = pos + row + 1;
    work += row * nc_hist_words;
    scores += (size_t) row * stride;
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < n; p += gridDim.x * blockDim.x) {
        const uint32_t key = nc_index_key(scores[p]);
        if (Fine && (key >> 12) != work[8192]) continue;
        const uint32_t bin = Fine ? (key & 4095) : (key >> 12);
        // Many keys score exactly zero. Aggregate these increments per wave.
        const auto mask = __ballot(bin == (Fine ? 0u : 2048u));
        uint32_t *counter = work + (Fine ? 4096 : 0) + bin;
        if (bin != (Fine ? 0u : 2048u)) atomicAdd(counter, 1u);
        else if (int(threadIdx.x & 63) == __ffsll(mask) - 1)
            atomicAdd(counter, (uint32_t) __popcll(mask));
    }
}

// Each wave owns a contiguous range. Count winners and ties separately,
// then repeat the same traversal with exclusive offsets for both groups.
// After the fine cutoff is known, the histogram doubles as offset storage.
template<bool Emit>
__global__ void k_nc_index_rank(const float *scores, int32_t *selected, uint32_t *work,
                                int pos, int stride, int top_k) {
    const int row = blockIdx.y;
    const int n = pos + row + 1;
    const int lane = threadIdx.x & 63;
    const int wave = (blockIdx.x * blockDim.x + threadIdx.x) >> 6;
    const int span = ((n + nc_rank_waves * 64 - 1) / (nc_rank_waves * 64)) * 64;
    const int first = wave * span;
    const int end = min(n, first + span);
    work += row * nc_hist_words;
    const uint32_t cut = (work[8192] << 12) | work[8194];
    scores += (size_t) row * stride;
    selected += row * top_k;
    uint32_t a = Emit ? work[wave] : 0;
    uint32_t b = Emit ? work[wave + nc_rank_waves] : 0;
    const unsigned long long lower = (1ull << lane) - 1;
    for (int i = first; i < end; i += 64) {
        const bool valid = i + lane < end;
        const uint32_t key = valid ? nc_index_key(scores[i + lane]) : 0;
        const auto win = __ballot(valid && key > cut);
        const auto tie = __ballot(valid && key == cut);
        if constexpr (Emit) {
            const uint32_t idx = key > cut ? a + __popcll(win & lower) : b + __popcll(tie & lower);
            if (valid && key >= cut && idx < (uint32_t) top_k) selected[idx] = i + lane;
        }
        a += __popcll(win);
        b += __popcll(tie);
    }
    if (!Emit && lane == 0) {
        work[wave] = a;
        work[wave + nc_rank_waves] = b;
    }
}

__global__ void k_nc_index_offsets(uint32_t *work) {
    __shared__ uint32_t wins[nc_rank_waves / 64], ties[nc_rank_waves / 64];
    work += blockIdx.x * nc_hist_words;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const uint32_t a = work[tid], b = work[tid + nc_rank_waves];
    uint32_t x = a, y = b;
    #pragma unroll
    for (int d = 1; d < 64; d *= 2) {
        const auto dx = __shfl_up(x, d, 64), dy = __shfl_up(y, d, 64);
        if (lane >= d) { x += dx; y += dy; }
    }
    if (lane == 63) { wins[wave] = x; ties[wave] = y; }
    __syncthreads();
    x -= a;
    y -= b;
    #pragma unroll
    for (int w = 0; w < nc_rank_waves / 64; ++w) {
        if (w < wave) { x += wins[w]; y += ties[w]; }
        y += wins[w]; // ties follow every strictly greater score
    }
    work[tid] = x;
    work[tid + nc_rank_waves] = y;
}

// One sequence, one to four causal rows. The caller reuses the idle attention
// output for work. Passing null to the Q8 scorer skips the fused histogram.
inline void nc_index_q8(hipStream_t stream, int rows, int pos, int stride, const int *pages,
                        const float *q, const float *weights, const int8_t *keys,
                        const float *scales, float *scores, uint32_t *work) {
    auto launch = [&](auto count) {
        constexpr int T = decltype(count)::value;
        k_nc_ver_dsa_score<T><<<240, 256, 0, stream>>>(
            q, weights, keys, scales, scores, work, nullptr, stride, pages, pos);
    };
    switch (rows) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
    }
}

inline void nc_index_select(hipStream_t stream, const float *scores, int32_t *selected,
                            int pos, int stride, int top_k, int rows, uint32_t *work,
                            bool coarse_ready) {
    if (!work) {
        k_nc_dsa_topk<true><<<rows, 512, 0, stream>>>(scores, selected, pos, stride, top_k, rows);
        return;
    }
    const dim3 grid(nc_rank_waves / 4, rows);
    if (!coarse_ready)
        k_nc_index_hist<false><<<grid, 256, 0, stream>>>(scores, work, pos, stride);
    k_nc_ver_dsa_find_cut<<<rows, 512, 0, stream>>>(work, 0, top_k);
    k_nc_index_hist<true><<<grid, 256, 0, stream>>>(scores, work, pos, stride);
    k_nc_ver_dsa_find_cut<<<rows, 512, 0, stream>>>(work, 1, top_k);
    k_nc_index_rank<false><<<grid, 256, 0, stream>>>(scores, selected, work, pos, stride, top_k);
    k_nc_index_offsets<<<rows, nc_rank_waves, 0, stream>>>(work);
    k_nc_index_rank<true><<<grid, 256, 0, stream>>>(scores, selected, work, pos, stride, top_k);
}
} // namespace nc
