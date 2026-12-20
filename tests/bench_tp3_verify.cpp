// Isolated experiment. No GGUF, server or changes to inference required.
// Build and profiling instructions in docs/nemochonk-profile.md.
#include "arch/nemochonk/nc_tp3.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace nc;
constexpr int K = 3072, max_n = 16384;
#define CHECK(x) do { hipError_t err = (x); if (err != hipSuccess) { \
    fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(err)); exit(1); } } while (0)

__global__ void fill_weights(__half* w) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned v = i * 2654435761u;
    w[i] = __float2half_rn((int(v >> 8) - 8388608) * 1e-8f);
}

// Each lane gets six bundles of eight. Preserve both fdot2 and reduction order.
template<int T, bool packed, int unroll = 6>
__global__ void __launch_bounds__(256) verify_3072(
        const float* __restrict__ a, const uint4* __restrict__ half_a,
        const uint4* __restrict__ w, float* __restrict__ out, int n) {
    int col = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (col >= n) return;
    float sums[T] = {};
    #pragma unroll unroll
    for (int i = 0; i < K/512; ++i) {
        int j = (threadIdx.x & 63) + 64*i;
        uint4 weight = w[col * (K/8) + j];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            int off = t*(K/8) + j;
            if constexpr (packed)
                sums[t] = nc_fdot2_u4_h(half_a[off], weight, sums[t]);
            else {
                auto av = reinterpret_cast<const float4*>(a) + 2*off;
                sums[t] = nc_fdot2_u4(av[0], av[1], weight, sums[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = nc_wsum64(sums[t]);
        if ((threadIdx.x & 63) == 0) out[t*n + col] = v;
    }
}

template<int T>
int test(const float* a, __half* packed, const __half* w, float* out, int n, bool counters) {
    std::vector<float> ref, result(n*T);
    hipEvent_t start, stop;
    CHECK(hipEventCreate(&start));
    CHECK(hipEventCreate(&stop));
    const int slots = max_n / n;
    auto launch = [&](int variant, int rep) {
        const int grid = (n+3)/4;
        auto weights = w + (rep % slots)*K*n;
        auto qw = reinterpret_cast<const uint4*>(weights);
        auto qa = reinterpret_cast<const uint4*>(packed);
        if (variant == 0)
            k_nc_tp3_verify_f16<T><<<grid, 256>>>(a, weights, out, K, n, 1);
        else if (variant == 1)
            verify_3072<T,false><<<grid, 256>>>(a, qa, qw, out, n);
        else {
            k_nc_f32_to_f16<<<T*K/1024, 256>>>(a, packed, T*K);
            if (variant == 2)
                verify_3072<T,true><<<grid, 256>>>(a, qa, qw, out, n);
            else
                verify_3072<T,true,2><<<grid, 256>>>(a, qa, qw, out, n);
        }
    };
    constexpr int variants = 4;
    int failures[variants] = {};
    for (int rep = 0; rep < (counters ? 1 : 32); ++rep) {
        for (int mode = 0; mode < variants; ++mode) {
            CHECK(hipMemset(out, 0xff, n*T*sizeof(float)));
            CHECK(hipDeviceSynchronize());
            launch(mode, 0);
            CHECK(hipDeviceSynchronize());
            CHECK(hipMemcpy(result.data(), out, n*T*sizeof(float), hipMemcpyDeviceToHost));
            if (ref.empty()) ref = result;
            if (memcmp(result.data(), ref.data(), n*T*sizeof(float))) ++failures[mode];
        }
    }
    printf("T=%d N=%5d differing runs", T, n);
    int errors = 0;
    for (int count : failures) {
        printf(" %d", count);
        errors += count;
    }
    if (!counters) {
        std::vector<float> us[variants];
        for (int trial = 0; trial < 8; ++trial) for (int i = 0; i < variants; ++i) {
            int mode = (trial + i) % variants;
            int reps = slots*12;
            CHECK(hipEventRecord(start));
            for (int j = 0; j < reps; ++j) launch(mode, j);
            CHECK(hipEventRecord(stop));
            CHECK(hipEventSynchronize(stop));
            float ms;
            CHECK(hipEventElapsedTime(&ms, start, stop));
            us[mode].push_back(ms*1000/reps);
        }
        printf("   median us");
        for (auto& times : us) {
            std::sort(times.begin(), times.end());
            printf(" %7.2f", (times[3]+times[4])/2);
        }
    }
    puts("");
    CHECK(hipEventDestroy(start));
    CHECK(hipEventDestroy(stop));
    return errors;
}

int main(int argc, char**) {
    const bool counters = argc > 1;
    float *a, *out;
    __half *w, *packed;
    size_t avail, total;
    CHECK(hipMemGetInfo(&avail, &total));
    if (avail < (320u << 20)) return 3;
    CHECK(hipMalloc(&w, max_n*K*sizeof(__half)));
    CHECK(hipMalloc(&a, 4*K*sizeof(float)));
    CHECK(hipMalloc(&packed, 4*K*sizeof(__half)));
    CHECK(hipMalloc(&out, 4*max_n*sizeof(float)));
    std::vector<float> host(4*K);
    unsigned seed = 1;
    for (auto& v : host) {
        seed = 1664525u*seed + 1013904223u;
        v = (int(seed >> 8) - 8388608)*1e-6f;
    }
    CHECK(hipMemcpy(a, host.data(), 4*K*sizeof(float), hipMemcpyHostToDevice));
    fill_weights<<<max_n*K/256,256>>>(w);
    CHECK(hipDeviceSynchronize());
    int errors = 0;
    puts("columns: current, unrolled, packed, packed unroll 2");
    for (int n : {512, 1024, 1408, 3072, max_n}) {
        if (counters && n != 3072 && n != max_n) continue;
        errors += test<2>(a, packed, w, out, n, counters);
        errors += test<3>(a, packed, w, out, n, counters);
        errors += test<4>(a, packed, w, out, n, counters);
    }
    CHECK(hipFree(a));
    CHECK(hipFree(w));
    CHECK(hipFree(out));
    CHECK(hipFree(packed));
    return errors ? 2 : 0;
}
