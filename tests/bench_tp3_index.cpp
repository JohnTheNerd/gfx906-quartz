// Synthetic timing of the TP3 sparse indexer. No model, one idle gfx906 GPU.
// hipcc -O2 -std=c++17 --offload-arch=gfx906 -fno-strict-aliasing -Iquartz \
//   -Ithird_party -DQZ_NC=3 tests/bench_tp3_index.cpp -lrocblas -o build/test-index
#include "arch/nemochonk/nc_kernels.h"
#include <rocblas/rocblas.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <cstdlib>
#include <vector>

#define CHECK(op) do { if ((op) != 0) { fprintf(stderr, "failed: %s\n", #op); exit(1); } } while (0)

__global__ void random_half(__half * keys, int size) {
    unsigned i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i >= size) return;
    unsigned v = 2654435761u * i;
    v ^= v >> 16;
    v *= 1103515245u;
    keys[i] = __float2half_rn((int(v >> 8) - 8388608) * 1.e-7f);
}

// Test position order, the 24-bit cutoff, and tie selection. The first
// case is one token past dense attention, with all but one key selected.
static void parity(float * scores, int * indices) {
    constexpr int count = 2048;
    std::vector<int> ref(count), result(count), first(count);
    unsigned state = 5;
    int cases = 0, different_order = 0, different_set = 0;
    for (int n : {2049, 2051, 2176, 4096, 8193, 16384, 65535, 800000}) {
        for (int pattern : {0, 1, 2}) {
            std::vector<float> values(n);
            std::vector<uint32_t> keys(n);
            for (int i = 0; i < n; ++i) {
                state = state*1664525u + 1013904223u;
                float v = (int(state >> 8) - 8388608) * 1.e-6f;
                if (pattern == 1) v = float(int(state >> 29) - 4);
                if (pattern == 2) v = 0;
                values[i] = v;
                uint32_t bits;
                memcpy(&bits, &v, sizeof(bits));
                keys[i] = ((bits >> 31) ? ~bits : (bits ^ 0x80000000u)) >> 8;
            }
            auto sorted = keys;
            std::nth_element(sorted.begin(), sorted.begin()+count-1, sorted.end(), std::greater<uint32_t>());
            uint32_t cut = sorted[count-1];
            int offset = 0;
            for (int i = 0; i < n; ++i) if (keys[i] > cut) ref[offset++] = i;
            for (int i = 0; i < n && offset < count; ++i) if (keys[i] == cut) ref[offset++] = i;
            CHECK(hipMemcpy(scores, values.data(), n*sizeof(float), hipMemcpyHostToDevice));
            for (int rep = 0; rep < 5; ++rep) {
                nc::k_nc_dsa_topk<false><<<1, 512>>>(scores, indices, n-1, n, count, 1);
                CHECK(hipMemcpy(result.data(), indices, count*sizeof(int), hipMemcpyDeviceToHost));
                if (rep == 0) first = result;
                else if (result != first) {
                    ++different_order;
                    auto a = first;
                    std::sort(a.begin(), a.end());
                    std::sort(result.begin(), result.end());
                    if (a != result) ++different_set;
                }
                CHECK(hipMemset(indices, 0xff, count*sizeof(int)));
                nc::k_nc_dsa_topk<true><<<1, 512>>>(scores, indices, n-1, n, count, 1);
                CHECK(hipMemcpy(result.data(), indices, count*sizeof(int), hipMemcpyDeviceToHost));
                if (result != ref) {
                    fprintf(stderr, "selection mismatch n=%d pattern=%d repeat=%d\n", n, pattern, rep);
                    exit(4);
                }
                ++cases;
            }
        }
    }
    printf("ordered CPU reference passes %d, legacy order changes %d, legacy set changes %d\n",
           cases, different_order, different_set);
}

int main() {
    constexpr int max_n = 800000, slots = 3 * max_n, top = 2048;
    size_t free, total;
    CHECK(hipMemGetInfo(&free, &total));
    if (free < (440u << 20)) return 2;
    rocblas_handle rb;
    CHECK(rocblas_create_handle(&rb));
    __half * keys, * q, * dots;
    float * weights, * scores;
    int * indices;
    CHECK(hipMalloc(&keys, (size_t) max_n * 128 * sizeof(__half)));
    CHECK(hipMalloc(&q, 42 * 512 * sizeof(__half)));
    CHECK(hipMalloc(&dots, 4 * slots * sizeof(__half)));
    CHECK(hipMalloc(&scores, slots * sizeof(float)));
    CHECK(hipMalloc(&indices, 42 * top * sizeof(int)));
    CHECK(hipMalloc(&weights, 42 * 4 * sizeof(float)));
    random_half<<<max_n/2, 256>>>(keys, max_n*128);
    random_half<<<84, 256>>>(q, 42*512);
    std::vector<float> host(42 * 4, 0.125f);
    CHECK(hipMemcpy(weights, host.data(), host.size()*sizeof(float), hipMemcpyHostToDevice));
    parity(scores, indices);
    hipEvent_t ev[4];
    for (auto & e : ev) CHECK(hipEventCreate(&e));
    puts("keys rows gemm_us reduce_us select_us");
    for (int n : {8192, 16384, 32768, 65536, 131072, 262144, 800000}) {
        for (int rows : {1, 3, 42}) {
            if (n * rows > slots) continue;
            const float alpha = 1, beta = 0;
            std::vector<float> times[3];
            for (int rep = -3; rep < 21; ++rep) {
                CHECK(hipEventRecord(ev[0]));
                CHECK(rocblas_gemm_ex(rb, rocblas_operation_transpose, rocblas_operation_none,
                    n, 4*rows, 128, &alpha, keys, rocblas_datatype_f16_r, 128,
                    q, rocblas_datatype_f16_r, 128, &beta, dots, rocblas_datatype_f16_r, n,
                    dots, rocblas_datatype_f16_r, n, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
                CHECK(hipEventRecord(ev[1]));
                nc::k_nc_dsa_reduce4<<<dim3((n+1023)/1024, rows), 256>>>(dots, weights, scores, n-rows, n, n, rows);
                CHECK(hipEventRecord(ev[2]));
                nc::k_nc_dsa_topk<true><<<rows, 512>>>(scores, indices, n-rows, n, top, rows);
                CHECK(hipEventRecord(ev[3]));
                CHECK(hipEventSynchronize(ev[3]));
                if (rep < 0) continue;
                for (int j = 0; j < 3; ++j) {
                    float ms;
                    CHECK(hipEventElapsedTime(&ms, ev[j], ev[j+1]));
                    times[j].push_back(ms*1000);
                }
            }
            std::vector<int> sel(rows*top);
            CHECK(hipMemcpy(sel.data(), indices, sel.size()*sizeof(int), hipMemcpyDeviceToHost));
            for (int j = 0; j < rows; ++j) {
                auto b = sel.begin() + j*top;
                std::sort(b, b+top);
                if (*b < 0 || b[top-1] >= n-rows+j+1 || std::adjacent_find(b,b+top) != b+top) return 3;
            }
            printf("%6d %2d", n, rows);
            for (auto & t : times) {
                std::sort(t.begin(), t.end());
                printf(" %8.2f", t[t.size()/2]);
            }
            puts("");
        }
    }
    for (auto e : ev) CHECK(hipEventDestroy(e));
    CHECK(rocblas_destroy_handle(rb));
    CHECK(hipFree(keys));
    CHECK(hipFree(q));
    CHECK(hipFree(dots));
    CHECK(hipFree(scores));
    CHECK(hipFree(weights));
    CHECK(hipFree(indices));
}
