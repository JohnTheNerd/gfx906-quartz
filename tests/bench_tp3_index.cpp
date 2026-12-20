// Synthetic timing of the TP3 sparse indexer. No model, one idle gfx906 GPU.
// hipcc -O2 -std=c++17 --offload-arch=gfx906 -fno-strict-aliasing -Iquartz \
//   -Ithird_party -DQZ_NC=3 tests/bench_tp3_index.cpp -lrocblas -o build/test-index
#include "arch/nemochonk/nc_tp3_index.h"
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
static void parity(float * scores, int * indices, uint32_t *work) {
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
                CHECK(hipMemset(indices, 0xff, count*sizeof(int)));
                CHECK(hipMemset(work, 0, nc::nc_hist_words*sizeof(uint32_t)));
                nc::nc_index_select(nullptr, scores, indices, n-1, n, count, 1, work, false);
                CHECK(hipMemcpy(result.data(), indices, count*sizeof(int), hipMemcpyDeviceToHost));
                if (result != ref) {
                    fprintf(stderr, "parallel mismatch n=%d pattern=%d repeat=%d\n", n, pattern, rep);
                    exit(5);
                }
                ++cases;
            }
        }
    }
    printf("ordered CPU reference passes %d, legacy order changes %d, legacy set changes %d\n",
           cases, different_order, different_set);
}

// Exact integer inputs exercise query quantization, all four heads, negative
// weights, a nontrivial page map and the causal tail of each row.
static void check_q8(int8_t *keys, float *scales, float *q, float *weights,
                     float *scores, int *indices, uint32_t *work) {
    constexpr int stride = 16896, top = 2048, pages = stride / nc::nc_page_size;
    std::vector<int8_t> k(stride*128);
    std::vector<float> s(stride), query(4*512), w(16), got(4*stride);
    std::vector<int> map(pages), ref(4*top), output(4*top);
    for (int i=0; i<pages; ++i) map[i]=(7*i+5)%pages;
    for (int i=0; i<stride; ++i) {
        s[i] = 1 << (i%3);
        for (int d=0; d<128; ++d) k[i*128+d] = ((i*73 + d*17 + i*d)%127)-63;
    }
    for (int h=0; h<16; ++h) {
        w[h] = h%3-1;
        for (int d=0; d<128; ++d)
            query[h*128+d] = h==3 ? 0 : (d==0 ? 127 : (h*13+d*7)%23-11);
    }
    int *table;
    CHECK(hipMalloc(&table,pages*sizeof(int)));
    CHECK(hipMemcpy(table,map.data(),pages*sizeof(int),hipMemcpyHostToDevice));
    CHECK(hipMemcpy(keys,k.data(),k.size(),hipMemcpyHostToDevice));
    CHECK(hipMemcpy(scales,s.data(),stride*sizeof(float),hipMemcpyHostToDevice));
    CHECK(hipMemcpy(q,query.data(),query.size()*sizeof(float),hipMemcpyHostToDevice));
    CHECK(hipMemcpy(weights,w.data(),w.size()*sizeof(float),hipMemcpyHostToDevice));
    for (int rows : {1,2,3,4}) for (bool paged : {false,true}) {
        const int pos = 16386-rows;
        CHECK(hipMemset(scores,0xff,got.size()*sizeof(float)));
        CHECK(hipMemset(work,0,rows*nc::nc_hist_words*sizeof(uint32_t)));
        nc::nc_index_q8(nullptr, rows, pos, stride, paged ? table : nullptr, q, weights,
                        keys, scales, scores, work);
        CHECK(hipMemcpy(got.data(),scores,got.size()*sizeof(float),hipMemcpyDeviceToHost));
        for (int t=0; t<rows; ++t) for (int i=0; i<stride; ++i) {
            if (i>pos+t) {
                if (!std::isnan(got[t*stride+i])) exit(6);
                continue;
            }
            const int p = paged ? map[i/512]*512 + i%512 : i;
            float expected=0;
            for (int h=t*4; h<t*4+4; ++h) {
                int dot=0;
                for (int d=0; d<128; ++d) dot+=int(query[h*128+d])*k[p*128+d];
                expected+=std::max(0,dot)*w[h]*s[p];
            }
            if (got[t*stride+i]!=expected) {
                fprintf(stderr,"Q8 mismatch row=%d key=%d got=%f ref=%f\n", t,i,got[t*stride+i],expected);
                exit(7);
            }
        }
        nc::nc_index_select(nullptr,scores,indices,pos,stride,top,rows,nullptr,false);
        CHECK(hipMemcpy(ref.data(),indices,rows*top*sizeof(int),hipMemcpyDeviceToHost));
        CHECK(hipMemset(indices,0xff,rows*top*sizeof(int)));
        nc::nc_index_select(nullptr,scores,indices,pos,stride,top,rows,work,true);
        CHECK(hipMemcpy(output.data(),indices,rows*top*sizeof(int),hipMemcpyDeviceToHost));
        if (output!=ref) { fprintf(stderr,"fused selection mismatch\n"); exit(8); }
    }
    CHECK(hipFree(table));
    puts("Q8 score and fused selection checks passed");
}

__global__ void index_inputs(const __half *src, int8_t *keys, float *scales,
                             const __half *q, float *query, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i<n*128) keys[i] = (int8_t) __float2int_rn(__half2float(src[i])*128.f);
    if (i<n) scales[i] = 1.f/128.f;
    if (i<4*512) query[i] = __half2float(q[i]);
}

int main() {
    constexpr int max_n = 1048576, slots = 4 * max_n, top = 2048;
    size_t free, total;
    CHECK(hipMemGetInfo(&free, &total));
    if (free < (600u << 20)) return 2;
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
    uint32_t *work;
    int8_t *qkeys;
    float *scales, *query;
    CHECK(hipMalloc(&work, 4*nc::nc_hist_words*sizeof(uint32_t)));
    CHECK(hipMalloc(&qkeys, max_n*128));
    CHECK(hipMalloc(&scales, max_n*sizeof(float)));
    CHECK(hipMalloc(&query, 4*512*sizeof(float)));
    check_q8(qkeys, scales, query, weights, scores, indices, work);
    random_half<<<max_n/2, 256>>>(keys, max_n*128);
    random_half<<<84, 256>>>(q, 42*512);
    std::vector<float> host(42 * 4, 0.125f);
    CHECK(hipMemcpy(weights, host.data(), host.size()*sizeof(float), hipMemcpyHostToDevice));
    index_inputs<<<max_n/2,256>>>(keys,qkeys,scales,q,query,max_n);
    parity(scores, indices, work);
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
    puts("keys rows q8_us ordered_us parallel_us q8_fused_total_us");
    for (int n : {4096,8192,16384,32768,65536,131072,262144,800000,max_n}) {
        for (int rows : {1,2,3,4}) {
            const int words = rows*nc::nc_hist_words;
            auto time_us = [&](auto launch) {
                std::vector<float> times;
                for (int rep=-3; rep<21; ++rep) {
                    CHECK(hipEventRecord(ev[0]));
                    launch();
                    CHECK(hipEventRecord(ev[1]));
                    CHECK(hipEventSynchronize(ev[1]));
                    float ms;
                    CHECK(hipEventElapsedTime(&ms,ev[0],ev[1]));
                    if (rep>=0) times.push_back(ms*1000);
                }
                std::sort(times.begin(),times.end());
                return times[times.size()/2];
            };
            auto score = [&](uint32_t *scratch) {
                nc::nc_index_q8(nullptr,rows,n-rows,n,nullptr,query,weights,qkeys,scales,scores,scratch);
            };
            auto clear = [&]() { nc::k_nc_dec_zero_u32<<<(words+255)/256,256>>>(work,words); };
            auto select = [&](uint32_t *scratch, bool ready) {
                nc::nc_index_select(nullptr,scores,indices,n-rows,n,top,rows,scratch,ready);
            };
            float q8 = time_us([&]{ score(nullptr); });
            float ordered = time_us([&]{ select(nullptr,false); });
            std::vector<int> ref(rows*top), got(rows*top);
            CHECK(hipMemcpy(ref.data(),indices,rows*top*sizeof(int),hipMemcpyDeviceToHost));
            float parallel = time_us([&]{ clear(); select(work,false); });
            CHECK(hipMemcpy(got.data(),indices,rows*top*sizeof(int),hipMemcpyDeviceToHost));
            if (got!=ref) return 9;
            float fused = time_us([&]{ clear(); score(work); select(work,true); });
            CHECK(hipMemcpy(got.data(),indices,rows*top*sizeof(int),hipMemcpyDeviceToHost));
            if (got!=ref) return 10;
            printf("%7d %2d %8.2f %8.2f %8.2f %8.2f\n",n,rows,q8,ordered,parallel,fused);
        }
    }
    CHECK(hipFree(work));
    CHECK(hipFree(query));
    CHECK(hipFree(qkeys));
    CHECK(hipFree(scales));
    for (auto e : ev) CHECK(hipEventDestroy(e));
    CHECK(rocblas_destroy_handle(rb));
    CHECK(hipFree(keys));
    CHECK(hipFree(q));
    CHECK(hipFree(dots));
    CHECK(hipFree(scores));
    CHECK(hipFree(weights));
    CHECK(hipFree(indices));
}
