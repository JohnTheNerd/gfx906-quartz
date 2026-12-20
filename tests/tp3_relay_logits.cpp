// Offline FP32 relay audit. Build with QZ_NC=3 and run on three idle GPUs.
#include "arch/nemochonk/nc_engine.h"
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>

extern "C" void *qz_tok_open(const char *);
extern "C" int qz_tok_encode(void *, const char *, int, int, int32_t *, int);

using namespace nc;
using Scores = std::vector<float>;

// Copy only valid vocabulary entries. The last shard may contain padding.
static void collect(nc_engine &e, int rows, Scores &scores) {
    const int width = e.hp.n_vocab;
    size_t offset = scores.size();
    scores.resize(offset + size_t(rows)*width);
    for (int c=0; c<3; ++c) {
        e.on(c);
        auto &k = e.C[c];
        NC_CHECK(hipStreamSynchronize(k.st));
        int n = std::min(e.nvl, width - c*e.nvl);
        NC_CHECK(hipMemcpy2D(scores.data()+offset+c*e.nvl, width*sizeof(float),
                    k.logits, e.nvl*sizeof(float), n*sizeof(float), rows, hipMemcpyDeviceToHost));
    }
}

static Scores evaluate(nc_engine &e, const int *tokens, int end, bool decode) {
    e.reset();
    Scores out;
    for (int p=0; p<end; p+=e.chunk_rows)
        e.forward_chunk(tokens+p, std::min(e.chunk_rows,end-p), p, true);
    collect(e,1,out);
    // Re-score 64 positions from the last chunk with the four-row target head.
    int last = (end-1)%e.chunk_rows + 1;
    for (int first=last-512; first<last; first+=32) {
        for (int c=0; c<3; ++c) {
            e.on(c);
            auto &k=e.C[c];
            const int d=e.hp.n_embd;
            k_nc_hc_read_rmsnorm<<<4,256,0,k.st>>>(k.streams+size_t(first)*3*d,k.hc_head_read,
                    k.output_norm,k.cur,d,e.hp.rms_eps,4);
            e.gemm(c,k.cur,k.output,k.logits,4);
        }
        collect(e,4,out);
    }
    // Feed the same continuation to both runs, regardless of argmax.
    e.forward_chunk(tokens+end,1,end,true,nullptr,nullptr,true);
    collect(e,1,out);
    int pred[4];
    int pos = end+1;
    for (int rows = decode ? 2 : 4; rows <= 4; ++rows) {
        e.forward_chunk(tokens+pos,rows,pos,true,nullptr,nullptr,true,pred);
        collect(e,rows,out);
        pos += rows;
    }
    return out;
}

int main(int argc, char **argv) {
    const bool decode = argc == 3 && std::string(argv[2]) == "--decode";
    if (argc!=2 && !decode) return 2;
    setvbuf(stdout,nullptr,_IOLBF,0);
    auto *tok=qz_tok_open(argv[1]);
    if (!tok || qz_dev_select() || qz_ncard!=3 || qz_link!=QZ_LINK_HOST) return 2;
    nc_engine e;
    if (!e.init(argv[1],1048576) || !e.relay || e.inbox[0] || e.chunk_rows!=2048 ||
        !e.overlap || e.prefill_bits()!=32 || !e.router_f32 || !e.load_mtp || e.fp_kv_rows!=524288) return 2;
    auto *relay=e.relay;
    bool ok=true;
    for (int end : {2048, 3072, 4866}) {
        std::ifstream f(end==3072 ? "quartz/arch/nemochonk/nc_engine.h" : "docs/architecture.md");
        if (!f) return 2;
        std::string text((std::istreambuf_iterator<char>(f)),{});
        // Repeat the prose corpus so it also covers the three-chunk case.
        if (end!=3072) text+=text;
        std::vector<int> ids(32768);
        int n=qz_tok_encode(tok,text.substr(0,24000).c_str(),0,0,ids.data(),ids.size());
        if (n<end+10 || (end-1)%e.chunk_rows+1<512) return 2;
        if (decode) e.decode_moe=false;
        else e.relay=nullptr;
        Scores base=evaluate(e,ids.data(),end,decode);
        if (decode) e.decode_moe=true;
        else e.relay=relay;
        Scores test=evaluate(e,ids.data(),end,decode);
        if (base.size()!=test.size()) return 2;
        size_t changed=0, bad=0, top=0;
        const int v=e.hp.n_vocab;
        for (size_t i=0; i<base.size(); ++i) {
            changed += std::memcmp(&base[i],&test[i],sizeof(float))!=0;
            bad += !std::isfinite(base[i]) || !std::isfinite(test[i]);
            if (i%v==0) {
                auto best=[&](const Scores &s) {
                    auto p=s.begin()+i;
                    return std::max_element(p,p+v)-p;
                };
                top += best(base)!=best(test);
            }
        }
        printf("context=%d rows=%zu vocab=%d scores=%zu bitwise_mismatches=%zu nonfinite=%zu top_changed=%zu\n",
                end,base.size()/v,v,base.size(),changed,bad,top);
        ok &= !changed && !bad;
    }
    return ok ? 0 : 1;
}
