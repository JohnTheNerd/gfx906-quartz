// hipcc -O2 -std=c++17 --offload-arch=gfx906 -fno-strict-aliasing -DQZ_NC=3 \
//   -Iquartz -Ithird_party tests/nemochonk_tp3.cpp -lrocblas -o build/test_tp3
// QZ_TP=3 QZ_LINK=host timeout 60 build/test_tp3
#include "arch/nemochonk/nc_engine.h"

using nc::nc_error;
using engine = nc::nc_engine;
static_assert(engine::TP == 3);

// Compare tied scores across lanes and within a lane, both bias placements,
// and the five-row scheduler case outside the MTP width range.
static bool router(float *input, float *scratch) {
    using namespace nc;
    constexpr int rows = 5, width = 512, n = rows*width;
    std::vector<float> host(n+width);
    for (int i=width; i<n+width; ++i)
        host[i] = (int((i*2654435761u >> 16) % 33) - 16) * .125f;
    NC_CHECK(hipMemcpy(input,host.data(),host.size()*sizeof(float),hipMemcpyHostToDevice));
    auto *ids = reinterpret_cast<int32_t *>(scratch);
    auto *weights = scratch+rows*10;
    std::vector<float> ref(rows*20), got(rows*20);
    for (int flags=0; flags<8; ++flags) {
        auto *bias = flags&1 ? input+n : nullptr;
        k_nc_router_topk<<<rows,64>>>(input,bias,ids,weights,width,10,1.3f,flags&2,flags&4,rows);
        NC_CHECK(hipMemcpy(ref.data(),scratch,ref.size()*sizeof(float),hipMemcpyDeviceToHost));
        k_nc_tp3_top10<<<rows,64>>>(input,bias,ids,weights,1.3f,flags&2,flags&4);
        NC_CHECK(hipMemcpy(got.data(),scratch,got.size()*sizeof(float),hipMemcpyDeviceToHost));
        if (memcmp(ref.data(),got.data(),got.size()*sizeof(float))) return false;
    }
    puts("TP3 router IDs and weights matched with ties, bias and normalization");
    return true;
}

static bool partition(int width, int tile) {
    int start = 0;
    for (int c = 0; c < engine::TP; ++c) {
        auto part = engine::split(width, c, tile);
        if (part.start != start || part.size <= 0 || part.size % tile) return false;
        start += part.size;
    }
    return start == width;
}

__global__ void fill(float *dst, int card, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = float(i % 31 + card);
}

// Compare dense and selected-index decode against the original single-wave
// attention on identical data, including a tail wave and both TP3 head counts.
static bool attention(float *work, float *scratch) {
    constexpr int capacity = 4096;
    auto *keys = reinterpret_cast<int8_t *>(work);
    auto *values = keys + capacity * 256;
    auto *ks = reinterpret_cast<float *>(values + capacity * 256);
    float *vs = ks + capacity, *q = vs + capacity;
    float *ref = q + 4*6*256, *fast = ref + 4*6*256;
    auto *indices = reinterpret_cast<int *>(fast + 4*6*256);
    float *scores = scratch + 4*2048*256;
    std::vector<int8_t> kv(capacity * 512);
    std::vector<float> inputs(capacity * 2 + 4*6*256);
    std::vector<int> sel(4*2048);
    uint32_t seed = 12;
    auto next = [&]() { return seed = seed * 1664525u + 1013904223u; };
    for (auto &x : kv) x = (int8_t)(next() >> 24);
    for (auto &x : inputs) x = (next() >> 16) * 0.0000003f;
    for (int i = 0; i < 4*6*256; ++i) inputs[2*capacity + i] = (int(next() >> 16) - 32768) * 0.0001f;
    for (int i = 0; i < 4*2048; ++i) sel[i] = (i * 83) % capacity;
    NC_CHECK(hipMemcpy(keys, kv.data(), kv.size(), hipMemcpyHostToDevice));
    NC_CHECK(hipMemcpy(ks, inputs.data(), inputs.size() * sizeof(float), hipMemcpyHostToDevice));
    NC_CHECK(hipMemcpy(indices, sel.data(), sel.size() * sizeof(int), hipMemcpyHostToDevice));
    auto *map = indices + 4*2048;
    auto *fp_k = reinterpret_cast<__half *>(map + 8);
    auto *fp_v = fp_k + 2048*256;
    const int perm[] = {6,1,4,3,0,5,2,7};
    NC_CHECK(hipMemcpy(map, perm, sizeof(perm), hipMemcpyHostToDevice));
    for (int fp : {0, 2048}) {
        const int *pages = fp ? map : nullptr;
        if (fp) {
            // Fill both tiers and cross the physical boundary
            // repeatedly using a permuted page table.
            for (int i=0; i<capacity; i+=512) {
                fill<<<512,256>>>(scratch, i/512, 512*256);
                fill<<<512,256>>>(scratch+512*256, 8-i/512, 512*256);
                nc::k_nc_kv_store<<<512,256>>>(scratch, scratch+512*256, nullptr, fp_k, fp_v, nullptr,
                    i, nullptr, 256, 128, 512, nullptr, nullptr, keys, ks, values, vs, pages, fp);
            }
            for (int i=0; i<8; ++i) {
                int pos=perm[i]*512;
                if (pos<fp) {
                    __half x;
                    NC_CHECK(hipMemcpy(&x,fp_k+pos*256,sizeof(x),hipMemcpyDeviceToHost));
                    if (__half2float(x)!=i) return false;
                } else {
                    float scale;
                    NC_CHECK(hipMemcpy(&scale,ks+pos-fp,sizeof(scale),hipMemcpyDeviceToHost));
                    if (fabsf(scale-(30+i)/127.f)>1e-6f) return false;
                }
            }
        }
        for (int heads : {5, 6}) for (int rows : {1, 2, 3, 4})
        for (int len : {64, 65, 127, 512, 2047, 2048, 2049, 2050, capacity}) {
            const int *idx = len > 2048 ? indices : nullptr;
            const int count = std::min(len, 2048);
            const int first = len - rows + 1;
            nc::k_nc_mqa_attn<<<dim3(heads, rows), 64>>>(q, fp ? fp_k : nullptr, fp ? fp_v : nullptr, idx, ref, first-1, nullptr, heads,
                                                       2048, rows, keys, ks, values, vs, pages, fp);
            nc::k_nc_decode_scores<<<dim3((count+3)/4, heads, rows), 256>>>(
                q, keys, ks, values, vs, idx, scores, scratch, first, 2048, pages, fp_k, fp_v, fp);
            nc::k_nc_decode_weighted_sum<<<dim3(heads, rows), 256>>>(scores, scratch, fast, first);
            std::vector<float> a(rows*heads*256), b(rows*heads*256);
            NC_CHECK(hipMemcpy(a.data(), ref, a.size()*sizeof(float), hipMemcpyDeviceToHost));
            NC_CHECK(hipMemcpy(b.data(), fast, b.size()*sizeof(float), hipMemcpyDeviceToHost));
            if (a != b) {
                fprintf(stderr, "attention mismatch: %d heads, %d rows, %d positions\n", heads, rows, len);
                return false;
            }
        }
    }
    puts("TP3 Q8 and mixed decode attention matched single-wave attention");
    return true;
}

// A rejected draft must restore both recurrence and convolution history
// exactly as if the accepted input rows had run one at a time.
static bool rollback(float *work, float *scratch) {
    constexpr int heads = 8, channels = heads * 704, state = heads * 128 * 64;
    constexpr int hist = channels * 3, rows = 4;
    float *q = work, *k = q + rows*heads*128, *v = k + rows*heads*384;
    float *w = v + rows*heads*192, *g = w + channels*4, *b = g + rows*heads;
    float *gate = b + rows*heads*3, *norm = gate + rows*heads*64;
    float *ch = norm + heads*64, *st = ch + hist;
    float *out = st + state, *conv = out + rows*heads*64;
    float *snap_ch = scratch, *snap_st = snap_ch + (rows-1)*hist;
    std::vector<float> inputs(st + state - work);
    uint32_t seed = 7;
    for (float &x : inputs) {
        seed = seed * 1664525u + 1013904223u;
        x = (int(seed >> 16) - 32768) * 0.00002f;
    }
    auto copy = [](float *src, int n) {
        std::vector<float> result(n);
        NC_CHECK(hipMemcpy(result.data(), src, n*sizeof(float), hipMemcpyDeviceToHost));
        return result;
    };
    auto step = [&](int t, int n) {
        nc::k_nc_gdp_conv1d<<<channels/256, 256>>>(
            q + t*heads*128, k + t*heads*384, v + t*heads*192, w, ch, conv, heads, n,
            n > 1 ? snap_ch : nullptr);
        nc::k_nc_gdp_scan<<<heads, 256>>>(conv, g + t*heads, b + t*heads*3, st, out,
            heads, n, gate + t*heads*64, norm, 1e-5f, n > 1 ? snap_st : nullptr);
    };
    for (int n : {2, 3, 4}) {
        NC_CHECK(hipMemcpy(work, inputs.data(), inputs.size()*sizeof(float), hipMemcpyHostToDevice));
        step(0, n);
        const auto batch_out = copy(out, n*heads*64);
        const auto final_ch = copy(ch, hist), final_st = copy(st, state);
        NC_CHECK(hipMemcpy(work, inputs.data(), inputs.size()*sizeof(float), hipMemcpyHostToDevice));
        for (int t = 0; t < n; ++t) {
            step(t, 1);
            const auto single = copy(out, heads*64);
            if (!std::equal(single.begin(), single.end(), batch_out.begin() + t*heads*64) ||
                copy(ch, hist) != (t+1 == n ? final_ch : copy(snap_ch + t*hist, hist)) ||
                copy(st, state) != (t+1 == n ? final_st : copy(snap_st + t*state, state))) {
                fprintf(stderr, "rollback mismatch at row %d of %d\n", t, n);
                return false;
            }
        }
    }
    puts("TP3 verification snapshots matched sequential recurrence");
    return true;
}

// Compare every row and the state carried into the next chunk. In particular,
// the first three time steps read history across the previous chunk boundary.
static bool prefill_conv(float *work, float *scratch) {
    constexpr int heads = 8, w = 704*heads, blocks = w/256;
    float *weights = work, *hist = weights + 4*w, *copy = hist + 3*w, *q = copy + 3*w;
    for (int n : {32, 33, 127, 512, 911, 1024, 2048}) {
        auto *k = q + n*heads*128, *v = k + n*heads*384;
        std::vector<float> in(q-work + n*w), ref(n*w), got(n*w);
        uint32_t seed = 17;
        for (float &x : in) {
            seed = seed * 1664525u + 1013904223u;
            x = (int(seed >> 16)-32768) * 0.00008f;
        }
        std::copy_n(in.data()+4*w, 3*w, in.data()+7*w);
        NC_CHECK(hipMemcpy(work, in.data(), in.size()*4, hipMemcpyHostToDevice));
        nc::k_nc_gdp_conv1d<<<blocks,256>>>(q,k,v,weights,hist,scratch,heads,n);
        NC_CHECK(hipMemcpy(ref.data(), scratch, n*w*4, hipMemcpyDeviceToHost));
        nc::k_nc_tp3_conv<false><<<dim3(blocks,n),256>>>(q,k,v,weights,copy,scratch,heads,n);
        nc::k_nc_tp3_conv<true><<<dim3(blocks,3),256>>>(q,k,v,nullptr,copy,nullptr,heads,n);
        NC_CHECK(hipMemcpy(got.data(), scratch, n*w*4, hipMemcpyDeviceToHost));
        NC_CHECK(hipMemcpy(in.data(), hist, 6*w*4, hipMemcpyDeviceToHost));
        if (ref != got || !std::equal(in.begin(), in.begin()+3*w, in.begin()+3*w)) {
            fprintf(stderr, "TP3 convolution mismatch at %d rows\n", n);
            return false;
        }
    }
    puts("TP3 parallel prefill convolution and history matched sequential reference");
    return true;
}

static bool transfers(engine &e, float **buf, float **tmp) {
    // Repeated bank reuse with different payload lengths. Each group of
    // 32 has an exact power-of-two quantization scale and signed inputs.
    const int count = e.bulk_max;
    std::vector<float> src(count), got(count);
    int errors=0;
    for (int bits : {16, 8}) {
        e.transfer_bits = bits;
        for (int r=0; r<9; ++r) {
            const int n = r%3 == 0 ? count : r%3 == 1 ? count/4 : 33*3072;
            auto value = [&](int i, int c) {
                return ((i%32 == 0 ? 127 : (i*3+c+r)%251-125) * (1<<c)) * 0.125f;
            };
            for (int c=0; c<3; ++c) {
                for (int i=0; i<n; ++i) src[i] = value(i,c);
                e.on(c);
                NC_CHECK(hipMemcpy(buf[c],src.data(),n*4,hipMemcpyHostToDevice));
            }
            e.reduce_rows(buf,tmp,n,false);
            for (int c=0; c<3; ++c) {
                e.on(c);
                NC_CHECK(hipStreamSynchronize(e.C[c].st));
                NC_CHECK(hipMemcpy(got.data(),buf[c],n*4,hipMemcpyDeviceToHost));
                for (int i=0; i<n; ++i)
                    if (got[i] != value(i,0)+value(i,1)+value(i,2)) {
                        if (++errors <= 12) {
                            fprintf(stderr, "TP3 %d-bit transfer mismatch round %d card %d i %d got %g ref %g",bits,r,c,i,got[i],value(i,0)+value(i,1)+value(i,2));
                            if (bits == 16) {
                                for (int j=0;j<3;++j) {
                                    auto slot = (const __half *)e.bulk_host + (e.bank*3+j)*e.bulk_max;
                                    fprintf(stderr," %g vs %g",__half2float(slot[i]),value(i,j));
                                }
                            }
                            fprintf(stderr,"\n");
                        }
                    }
            }
        }
        printf("TP3 %d-bit prefill transfers cumulative errors %d\n",bits,errors);
    }
    e.transfer_bits = 32;
    return !errors;
}

// Vary the grid size and end mid-stripe on the transfer streams. Losing
// the original FP32 addition order changes (large + -large) + small.
static bool check_relay(engine &e, float *buf[3], float *tmp[3]) {
    if (!e.relay) return true;
    std::vector<float> data(e.bulk_max);
    for (int c = 0; c < 3; ++c) {
        e.on(c);
        NC_CHECK(qz_card_stream(c, &e.C[c].st_ar));
    }
    for (int n : {3072*1024, 769*4, 3072*33, 128, 3072*1009, 3072*257}) {
        for (int c = 0; c < 3; ++c) {
            e.on(c);
            for (int i = 0; i < n; ++i)
                data[i] = c == 0 ? 1.e10f : c == 1 ? -1.e10f : float((i+n)%113 + 1);
            NC_CHECK(hipMemcpy(buf[c], data.data(), n*sizeof(float), hipMemcpyHostToDevice));
        }
        for (int j = 0; j < 4; ++j) e.all_reduce(buf, tmp, n, nullptr, true);
        for (int c = 0; c < 3; ++c) {
            e.on(c);
            NC_CHECK(hipStreamSynchronize(e.C[c].st_ar));
            NC_CHECK(hipMemcpy(data.data(), buf[c], n*sizeof(float), hipMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i) {
                if (data[i] != 27 * ((i+n)%113 + 1)) {
                    fprintf(stderr, "TP3 relay mismatch rank=%d n=%d i=%d got=%g\n", c, n, i, data[i]);
                    return false;
                }
            }
        }
        e.check_exchange();
    }
    puts("TP3 relay passed transfer-stream tails and FP32 addition order");
    return true;
}

int main() {
    if (!partition(16, 1) || !partition(4096, engine::expert_tile)) return 1;
    if (qz_dev_select() || qz_ncard != 3 || qz_link != QZ_LINK_HOST) return 1;

    engine e;
    e.M_MAX = 2048;
    const int nmax = e.M_MAX * 3072;
    float *buf[3], *tmp[3];
    for (int c = 0; c < 3; ++c) {
        auto &card = e.C[c];
        card.dev = qz_dev_of(c);
        e.on(c);
        NC_CHECK(qz_card_stream(c, &card.st));
        NC_CHECK(qz_dmalloc(&card.upd, nmax * sizeof(float)));
        // Four verification rows of gathered values plus six score vectors per row.
        constexpr int scratch = 4 * 2048 * (256 + 6);
        NC_CHECK(qz_dmalloc(&card.peer_buf, std::max(nmax, scratch) * sizeof(float)));
        buf[c] = card.upd;
        tmp[c] = card.peer_buf;
    }
    e.init_decode();
    if (!e.exchange) return 1;
    if (!check_relay(e, buf, tmp)) return 1;

    // Chain reductions across bank reuse. Stress both tiny and full prefill
    // transfers repeatedly so stale reads cannot hide at a single size.
    std::vector<float> host(nmax);
    const int repeats = std::max(1, qz_env_int("QZ_TEST_REPEATS", 1));
    for (int rep = 0; rep < repeats; ++rep)
    for (bool decode : {false, true}) for (int n : {768, 3072, 6144, 9216, 12288, 15360, nmax, 3072}) {
        for (int c = 0; c < 3; ++c) {
            e.on(c);
            fill<<<(n+255)/256, 256, 0, e.C[c].st>>>(buf[c], c, n);
        }
        int factor = 1;
        for (int round = 0; round < 12; ++round) {
            e.reduce_rows(buf, tmp, n, decode);
            factor *= 3;
        }
        for (int c = 0; c < 3; ++c) {
            e.on(c);
            NC_CHECK(hipStreamSynchronize(e.C[c].st));
            NC_CHECK(hipMemcpy(host.data(), buf[c], n * sizeof(float), hipMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i) {
                const int expected = factor * (i % 31 + 1);
                if (host[i] != expected) {
                    fprintf(stderr, "card %d element %d: got %g, expected %d\n", c, i, host[i], expected);
                    return 1;
                }
            }
        }
        if (rep + 1 == repeats) printf("TP3 host all-reduce passed for %d floats (decode=%d)\n", n, decode);
    }
    // Alternate full and latent widths with no host pause between calls.
    // This also exercises reuse of the broadcast slot when the width grows.
    for (int rep = 0; rep < repeats; ++rep) {
        for (int c = 0; c < 3; ++c) {
            e.on(c);
            fill<<<nmax/256, 256, 0, e.C[c].st>>>(buf[c], c, nmax);
        }
        for (int i = 0; i < 6; ++i) {
            e.reduce_rows(buf, tmp, nmax/4, false);
            e.reduce_rows(buf, tmp, nmax, false);
        }
        for (int c = 0; c < 3; ++c) {
            e.on(c);
            NC_CHECK(hipStreamSynchronize(e.C[c].st));
            NC_CHECK(hipMemcpy(host.data(), buf[c], nmax*sizeof(float), hipMemcpyDeviceToHost));
            for (int i = 0; i < nmax; ++i) {
                const int factor = i < nmax/4 ? 531441 : 729; // 3^12 or 3^6
                if (host[i] != factor * (i % 31 + 1)) {
                    fprintf(stderr, "alternating reduction mismatch on card %d at %d\n", c, i);
                    return 1;
                }
            }
        }
    }
    if (e.exchange_host->failed || !e.round) return 1;
    bool valid = transfers(e,buf,tmp);
    for (int c=0; c<3; ++c) {
        e.on(c);
        if (!router(buf[c],tmp[c])) return 1;
    }
    e.on(0);
    constexpr size_t conv_bytes = size_t(2048+10)*704*8*4;
    float *x = nullptr, *y = nullptr;
    NC_CHECK(hipMalloc(&x,conv_bytes));
    NC_CHECK(hipMalloc(&y,conv_bytes));
    bool ok = prefill_conv(x,y);
    NC_CHECK(hipFree(x));
    NC_CHECK(hipFree(y));
    return ok && valid && attention(buf[0], tmp[0]) && rollback(buf[0], tmp[0]) ? 0 : 1;
}
