// Offline comparison only. See docs/nemochonk-fidelity.md.
#ifdef NDEBUG
#error "Build the fidelity checks with assertions enabled"
#endif
#define QZ_NC_FIDELITY_TEST
namespace nc {
struct nc_card;
struct nc_layer;
struct hparams;
namespace audit {
bool experts(nc_card &, const nc_layer &, const hparams &, float *, int, int, bool);
}
}
#include "arch/nemochonk/nc_engine.h"
#include <cassert>
#include <chrono>
#include <fstream>
#include <random>

extern "C" void *qz_tok_open(const char *);
extern "C" int qz_tok_encode(void *, const char *, int, int, int32_t *, int);

namespace nc::audit {
enum { Router = 1, Experts = 2, Cache = 4, All = 7, SameInput = 8 };
int mode;
long rows, changed, replaced, reordered;

// Use the GGUF's exact MXFP4 weights. Keep each activation in floating
// point through both projections, avoiding Q8 rounding and half slot stores.
template<bool Up>
__global__ void project(const float *x, const uint8_t *v, const uint8_t *s,
                        const int *ids, const float *weights, float *y, int k, int n, int used) {
    int row = blockIdx.y, lane = threadIdx.x % 32, col = blockIdx.x * 8 + threadIdx.x / 32;
    int start = Up ? row : row * used;
    float sum = 0;
    for (int j = start; j < start + (Up ? 1 : used); j++) {
        size_t offset = (size_t(ids[j]) * n + col) * (k / 32);
        auto a = x + (Up ? row / used : j) * k;
        float dot = 0;
        for (int b = lane; b < k / 32; b += 32) {
            int4 lo, hi;
            float scale;
            nc_mxfp4_unpack32(reinterpret_cast<const uint4 *>(v)[offset+b], s[offset+b], lo, hi, scale);
            float part = 0;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                part += float(reinterpret_cast<signed char *>(&lo)[i]) * a[32*b+i];
                part += float(reinterpret_cast<signed char *>(&hi)[i]) * a[32*b+i+16];
            }
            dot += part * scale;
        }
        sum += Up ? dot : dot * weights[j];
    }
    sum = nc_wsum32(sum);
    if (!lane) y[row*n+col] = Up ? nc_relu_sqr_clamp16(sum) : sum;
}

__global__ void unpack(const __half *packed, float *latent, int n, int width) {
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        latent[blockIdx.x * width+i] = __half2float(packed[blockIdx.x*(width+n)+n+i]);
}

bool experts(nc_card &K, const nc_layer &l, const hparams &hp, float *input, int m, int c, bool full) {
    const int used = hp.n_expert_used, n = hp.n_expert, k = hp.moe_latent, f = l.ffn_down_exps.K;
    if (mode == SameInput && m >= 16) {
        // Replace only routing, retaining the exact packed latent GEMM.
        assert(l.w_rtr_lat && !full && l.ffn_gate_inp.type == GGML_TYPE_F32);
        std::vector<int> before(m*used), after(m*used);
        auto read = [&](std::vector<int> &buf) {
            if (c) return;
            NC_CHECK(hipStreamSynchronize(K.st));
            NC_CHECK(hipMemcpy(buf.data(), K.exp_ids, buf.size()*sizeof(int), hipMemcpyDeviceToHost));
        };
        read(before);
        const float a = 1, b = 0;
        int d = hp.n_embd;
        assert(rocblas_sgemm(K.rb, rocblas_operation_transpose, rocblas_operation_none, n, m, d,
                             &a, (const float *) l.ffn_gate_inp.v, d, input, d, &b, K.router_lg, n) == rocblas_status_success);
        k_nc_router_topk<<<m,64,0,K.st>>>(K.router_lg, l.ffn_exp_probs_b, K.exp_ids, K.exp_wts,
            n, used, hp.expert_scale, hp.expert_norm, hp.router_bias_on_logits, m);
        read(after);
        if (!c) for (int i = 0; i < m*used; i += used) {
            int count = 0;
            for (int j = i; j < i+used; ++j)
                count += std::find(&after[i], &after[i]+used, before[j]) == &after[i]+used;
            rows++;
            changed += count != 0;
            replaced += count;
            reordered += !std::equal(&before[i], &before[i]+used, &after[i]);
        }
    }
    if (!(mode & Experts)) return false;
    assert(!l.w_rtr_lat_qv && f % 32 == 0 && k % 32 == 0);
    if (!full && m >= 16 && l.w_rtr_lat)
        unpack<<<m,256,0,K.st>>>(K.c_f16,K.latent,n,k);
    project<true><<<dim3(f/8,m*used),256,0,K.st>>>(K.latent, (const uint8_t *)l.ffn_up_exps.v,
        (const uint8_t *)l.ffn_up_exps.s,K.exp_ids,K.exp_wts,K.moe_mid,k,f,used);
    project<false><<<dim3(k/8,m),256,0,K.st>>>(K.moe_mid, (const uint8_t *)l.ffn_down_exps.v,
        (const uint8_t *)l.ffn_down_exps.s,K.exp_ids,K.exp_wts,K.routed,f,k,used);
    return true;
}
}

using namespace nc;
using namespace nc::audit;
using Clock = std::chrono::steady_clock;
using Vec = std::vector<float>;
using Tokens = std::vector<int>;
void *vocab;
Tokens encode(std::string text) {
    Tokens t(16384);
    int n = qz_tok_encode(vocab,text.c_str(),0,0,t.data(),t.size());
    assert(n > 0);
    t.resize(n);
    return t;
}

struct Bench {
    nc_engine e;
    std::vector<__half *> keys[3], vals[3];
    void init(const char *path) {
        // The audit needs the optional FP16 buffers for its baseline passes.
        if (setenv("QZ_NC_ROUTER_F32", "0", 1) != 0) throw nc_error{};
        // This audit installs its own FP16 copies alongside the full Q8 cache.
        if (setenv("QZ_NC_FP16_KV", "0", 1) != 0) throw nc_error{};
        assert(!qz_dev_select() && qz_ncard == 3 && qz_link == QZ_LINK_HOST);
        assert(e.init(path,4096) && e.load_mtp && !e.router_f32);
        for (int c = 0; c < 3; ++c) {
            e.on(c);
            auto &K = e.C[c];
            keys[c] = K.kc; vals[c] = K.vc;
            size_t shadows = 0;
            for (int i = 0; i < e.hp.n_layer_all; ++i) {
                auto &l = K.ly[i];
                if (l.ffn_gate_inp_f16) shadows += 2ull*l.ffn_gate_inp.N*l.ffn_gate_inp.K;
                if (l.w_rtr_lat) shadows += 2ull*l.n_rtr_lat*e.hp.n_embd;
                if (!K.kc_q8[i]) continue;
                assert(!K.kc[i] && !K.vc[i]);
                NC_CHECK(qz_dmalloc(&keys[c][i], e.capacity*512, "audit keys"));
                NC_CHECK(qz_dmalloc(&vals[c][i], e.capacity*512, "audit values"));
            }
            printf("card %d shadows %.2f MiB\n",c,shadows/1048576.);
        }
    }
    void reset(int which) {
        e.reset();
        mode = which;
        e.router_f32 = mode & Router;
        for (int c=0;c<3;++c) {
            auto &K=e.C[c];
            if (bool(mode & Cache) != (std::count(K.kc.begin(),K.kc.end(),nullptr) != int(K.kc.size()))) {
                K.kc.swap(keys[c]); K.vc.swap(vals[c]);
            }
        }
    }
    ~Bench() {
        if (!e.ready) return;
        reset(Cache);
        // The engine owns and frees the installed half buffers at destruction.
    }
    double chunk(const int *t,int n,int p) {
        auto start = Clock::now();
        e.forward_chunk(t,n,p,true);
        return std::chrono::duration<double>(Clock::now()-start).count();
    }
    // Read four positions with the production verification head.
    Vec scores(int first) {
        int width = e.hp.n_vocab, d = e.hp.n_embd;
        Vec result(4*width);
        for (int c=0;c<3;++c) {
            e.on(c);
            auto &K = e.C[c];
            k_nc_hc_read_rmsnorm<<<4,256,0,K.st>>>(K.streams+size_t(first)*3*d,K.hc_head_read,
                K.output_norm,K.cur,d,e.hp.rms_eps,4);
            e.gemm(c,K.cur,K.output,K.logits,4);
        }
        for (int c=0;c<3;++c) {
            e.on(c);
            auto &K = e.C[c];
            NC_CHECK(hipStreamSynchronize(K.st));
            int n = std::min(e.nvl,width-c*e.nvl);
            NC_CHECK(hipMemcpy2D(result.data()+c*e.nvl,width*4,K.logits,e.nvl*4,n*4,4,hipMemcpyDeviceToHost));
        }
        return result;
    }
};

struct Sample {
    Tokens tokens, positions, answers;
};
Tokens digits;
Sample arithmetic() {
    Sample a;
    std::mt19937 gen(1873);
    for (int i=0;i<10;++i) {
        auto x = encode(std::to_string(i));
        assert(x.size() == 1);
        digits.push_back(x.front());
    }
    a.tokens = encode("Write the last digit of each sum.\n");
    while (a.tokens.size() < 514) {
        int u=gen()%900+100, v=gen()%900+100;
        auto prefix = encode(std::to_string(u)+" + "+std::to_string(v)+" -> ");
        a.tokens.insert(a.tokens.end(),prefix.begin(),prefix.end());
        int r = (u+v)%10;
        int p = int(a.tokens.size())-1;
        if (p < 512 && p >= 64) {
            a.positions.push_back(p);
            a.answers.push_back(digits[r]);
        }
        a.tokens.push_back(digits[r]);
        a.tokens.push_back(encode("\n").front());
    }
    return a;
}
Sample document(const char *name,int end) {
    std::ifstream in(name);
    std::string text((std::istreambuf_iterator<char>(in)),{});
    Sample a;
    a.tokens = encode(text.substr(0,16000));
    assert(int(a.tokens.size()) > end);
    for (int i=0;i<512;i+=32) {
        for (int j=0;j<4;++j) {
            int p=end-512+i+28+j;
            a.positions.push_back(p);
            a.answers.push_back(a.tokens[p+1]);
        }
    }
    return a;
}

struct Summary {
    int count=0, match=0, correct=0;
    double nll=0, kl=0;
    void add(const float *x,const float *ref,int n,int truth,bool task) {
        int best=std::max_element(x,x+n)-x, top=std::max_element(ref,ref+n)-ref;
        double z=0, zr=0, shift=0;
        for (int j=0;j<n;++j) {
            double w=std::exp(double(ref[j]-ref[top]));
            z+=std::exp(double(x[j]-x[best]));
            zr+=w;
            shift+=w*(ref[j]-x[j]);
        }
        assert(std::isfinite(z) && std::isfinite(zr));
        double logz=std::log(z)+x[best];
        kl+=shift/zr+logz-std::log(zr)-ref[top];
        nll+=logz-x[truth];
        match+=best==top;
        if (task) best=*std::max_element(digits.begin(),digits.end(),[&](int a,int b){return x[a]<x[b];});
        correct+=best==truth;
        ++count;
    }
};

void compare(Bench &b,const Sample &a,int end,bool task) {
    int v=b.e.hp.n_vocab;
    std::vector<Vec> ref, routed;
    for (int which: {7,0,1,8,2,4}) {
        b.reset(which);
        double t=0;
        for (int i=0;i<end;i+=512) t+=b.chunk(a.tokens.data()+i,512,i);
        Summary s, control;
        Vec block;
        int last=-1;
        for (int i=0;i<int(a.positions.size());++i) {
            int p=a.positions[i]%512;
            if (p/4!=last) {
                block=b.scores(p/4*4);
                last=p/4;
            }
            auto x=block.data()+(p%4)*v;
            if (which==All) ref.emplace_back(x,x+v);
            if (which==Router) routed.emplace_back(x,x+v);
            s.add(x,ref[i].data(),v,a.answers[i],task);
            if (which==SameInput) control.add(x,routed[i].data(),v,a.answers[i],task);
        }
        printf("mode %d n %d nll %.7f KL %.7f match %d correct %d prefill %.3f s\n",
            which,s.count,s.nll/s.count,s.kl/s.count,s.match,s.correct,t);
        if (which==SameInput) printf("split vs packed latent KL %.9f match %d/%d\n",
            control.kl/control.count,control.match,control.count);
    }
}

// Compare the original 512-row FP32 exchange against other chunk shapes
// and wire formats. Each sample scores the same positions in the final 512
// rows, with a fresh history, FP32 router and FP16 target KV throughout.
void compare_prefill(Bench &b,const Sample &a,int end) {
    const int v = b.e.hp.n_vocab;
    std::vector<Vec> ref;
    struct Config { int chunk, bits, overlap, conv; };
    for (auto cfg : {Config{512,32,0,0}, {512,32,0,1}, {1024,32,1,1}, {2048,32,0,1},
                     {2048,32,1,1}, {2048,16,0,1}, {2048,16,1,1}, {2048,8,0,1}, {2048,8,1,1}}) {
        const bool baseline = ref.empty();
        b.reset(Router | Cache);
        assert(!setenv("QZ_NC_TRANSFER_BITS", std::to_string(cfg.bits).c_str(), 1));
        b.e.overlap = cfg.overlap;
        assert(!setenv("QZ_NC_PF_CONV", cfg.conv ? "1" : "0", 1));
        double t=0;
        int start=0;
        for (int i=0; i<end; i+=cfg.chunk) {
            start=i;
            t+=b.chunk(a.tokens.data()+i,std::min(end-i,cfg.chunk),i);
        }
        Summary s;
        Vec block;
        for (int i=0; i<int(a.positions.size()); ++i) {
            const int pos = a.positions[i]-start;
            assert(pos>=0 && pos<end-start);
            if (i%4==0) block=b.scores(pos);
            auto x=block.data()+(i%4)*v;
            if (baseline) ref.emplace_back(x,x+v);
            s.add(x,ref[i].data(),v,a.answers[i],false);
        }
        printf("chunk %d bits %d overlap %d conv %d n %d nll %.7f KL %.7f match %d correct %d prefill %.3f s\n",
            cfg.chunk,cfg.bits,cfg.overlap,cfg.conv,s.count,s.nll/s.count,s.kl/s.count,s.match,s.correct,t);
    }
}

int main(int argc,char **argv) {
    setvbuf(stdout,nullptr,_IOLBF,0);
    if (argc<2 || !(vocab=qz_tok_open(argv[1]))) return 2;
    auto math=arithmetic();
    auto prose=document("docs/architecture.md",512);
    auto code=document("quartz/tokapi.cpp",512);
    auto longer=document("docs/architecture.md",2560);
    printf("corpus ready, %zu arithmetic cases\n",math.answers.size());
    if (argc>2 && std::string(argv[2])=="--prefill") {
        assert(!setenv("QZ_NC_PREFILL","2048",1));
        assert(!setenv("QZ_NC_OVERLAP","0",1));
        Bench pf;
        pf.init(argv[1]);
        puts("prose"); compare_prefill(pf,document("docs/architecture.md",2048),2048);
        puts("code"); compare_prefill(pf,document("quartz/arch/nemochonk/nc_engine.h",2048),2048);
        puts("sparse"); compare_prefill(pf,document("docs/architecture.md",3072),3072);
        return 0;
    }
    if (argc>2) return 0;
    Bench b;
    b.init(argv[1]);
    for (int n: {512,128,32,16}) {
        for (int i=-1;i<6;++i) {
            double t[2];
            for (int j=0;j<2;++j) {
                int which=(i+1+j)%2;
                b.reset(which);
                t[which]=b.chunk(prose.tokens.data(),n,0);
            }
            if (i>=0) printf("speed %d %d %.6f %.6f\n",n,i,t[0],t[1]);
        }
    }
    // Identical state and tokens, testing the 1-row and 4-row decode paths.
    for (int n: {1,4}) {
        Vec saved;
        for (int which=0;which<2;++which) {
            b.reset(which);
            int32_t pred[4];
            b.e.forward_chunk(prose.tokens.data(),n,0,true,nullptr,nullptr,true,n>1?pred:nullptr);
            Vec logits(n*b.e.nvl*3);
            for (int c=0;c<3;++c) {
                b.e.on(c);
                NC_CHECK(hipMemcpy(logits.data()+c*n*b.e.nvl,b.e.C[c].logits,n*b.e.nvl*sizeof(float),hipMemcpyDeviceToHost));
                for (int i=0;i<n;++i)
                    for (int j=std::min(b.e.nvl,b.e.hp.n_vocab-c*b.e.nvl);j<b.e.nvl;++j)
                        logits[(c*n+i)*b.e.nvl+j]=0;
            }
            if (!which) saved=logits;
            else printf("decode rows %d identical %d\n",n,memcmp(logits.data(),saved.data(),saved.size()*4)==0);
        }
    }
    puts("prose"); compare(b,prose,512,false);
    puts("code"); compare(b,code,512,false);
    puts("math"); compare(b,math,512,true);
    puts("longer"); compare(b,longer,2560,false);
    printf("router rows %ld changed %ld replaced %ld order_or_set %ld used %d\n",
        rows,changed,replaced,reordered,b.e.hp.n_expert_used);
}
