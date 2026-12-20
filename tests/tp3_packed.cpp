// hipcc -O2 -std=c++17 --offload-arch=gfx906 -Iquartz -Ithird_party -DQZ_NC=3 \
//   -fno-strict-aliasing tests/tp3_packed.cpp -o build/test-packed
// Run with all three GPUs idle. Does not load any model weights.
#include "arch/nemochonk/nc_tp3.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace nc;

#define CHECK(x) do { hipError_t err = (x); if (err != hipSuccess) { \
    fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(err)); exit(1); } } while (0)

constexpr int dim = 3072;
constexpr int max_cols = 16384;

__global__ void random_weights(__half * weights, unsigned seed) {
    unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned v = (x ^ seed) * 2654435761u;
    v ^= v >> 16;
    v *= 1103515245u;
    weights[x] = __float2half_rn((int(v >> 8) - 8388608) * 1.e-8f);
}

template<int T>
static void reference(const float * x, nc_projection p, float scale) {
    const int grid = (p.cols + 3) / 4;
    auto w = reinterpret_cast<const __half *>(p.w);
    if constexpr (T == 1)
        k_nc_gemv_f16<<<grid, 256>>>(x, w, p.out, dim, p.cols, 1, scale);
    else
        k_nc_tp3_verify_f16<T><<<grid, 256>>>(x, w, p.out, dim, p.cols, scale);
}

static int check(int card, int trials) {
    CHECK(hipSetDevice(card));
    size_t available, total;
    CHECK(hipMemGetInfo(&available, &total));
    if (available < (320u << 20)) return 1;
    __half * w, * packed;
    float * a, * out;
    CHECK(hipMalloc(&w, dim * max_cols * sizeof(__half)));
    CHECK(hipMalloc(&packed, 4 * dim * sizeof(__half)));
    CHECK(hipMalloc(&a, 4 * dim * sizeof(float)));
    CHECK(hipMalloc(&out, 4 * max_cols * sizeof(float)));
    std::vector<float> host(4 * dim), ref(4 * max_cols), actual(4 * max_cols);
    unsigned seed = 1234;
    int errors = 0, count = 0;
    for (int trial = 0; trial < trials; ++trial) {
        for (auto & v : host) {
            seed = 1664525u * seed + 1013904223u;
            v = (int(seed >> 8) - 8388608) * 1.e-6f;
        }
        if (trial % 4 == 1) {
            for (int i = 0; i < 4 * dim; i += 5) host[i] *= 0.000001f;
        }
        CHECK(hipMemcpy(a, host.data(), host.size() * sizeof(float), hipMemcpyHostToDevice));
        random_weights<<<dim * max_cols / 256, 256>>>(w, seed);
        for (int n : {0, 1024, 1344, 1408, 1536, 3072, 16383, max_cols}) {
            for (int rows : {1, 2, 3, 4}) {
                const bool grouped = n == 0;
                const int cols[] = {grouped ? 1024 : n, 3072, 1536, 512};
                const float scale = grouped || trial % 2 == 0 ? 1.f : 0.125f;
                nc_projection proj[4] = {};
                int offset = 0;
                for (int j = 0; j < (grouped ? 4 : 1); ++j) {
                    auto & p = proj[j];
                    p = {reinterpret_cast<uint4 *>(w + offset * dim), out + offset * rows, cols[j]};
                    switch (rows) {
                        case 1: reference<1>(a, p, scale); break;
                        case 2: reference<2>(a, p, scale); break;
                        case 3: reference<3>(a, p, scale); break;
                        case 4: reference<4>(a, p, scale); break;
                    }
                    offset += cols[j];
                }
                const size_t bytes = offset * rows * sizeof(float);
                CHECK(hipMemcpy(ref.data(), out, bytes, hipMemcpyDeviceToHost));
                CHECK(hipMemset(out, 0xff, bytes));
                nc_launch_packed(nullptr, a, packed, rows, proj[0], scale, proj[1], proj[2], proj[3]);
                CHECK(hipMemcpy(actual.data(), out, bytes, hipMemcpyDeviceToHost));
                ++count;
                if (memcmp(ref.data(), actual.data(), bytes) && ++errors <= 8)
                    fprintf(stderr, "card %d trial %d rows %d cols %d mismatch\n", card, trial, rows, n);
            }
        }
    }
    CHECK(hipFree(w));
    CHECK(hipFree(a));
    CHECK(hipFree(packed));
    CHECK(hipFree(out));
    printf("card %d: %d bitwise comparisons, %d failures\n", card, count, errors);
    return errors;
}

int main(int argc, char ** argv) {
    int errors = 0;
    const int trials = argc > 1 ? std::max(1, atoi(argv[1])) : 16;
    for (int c = 0; c < 3; ++c) errors += check(c, trials);
    return errors != 0;
}
