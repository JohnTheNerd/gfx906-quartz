// hipcc -O2 --offload-arch=gfx906 tests/tp3_fp16_roundtrip.cpp -o build/test-fp16
// Run on idle cards. No model, Quartz kernels, or peer communication.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <vector>

#define CHECK(call) do { hipError_t err = (call); if (err != hipSuccess) { \
    fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(err)); return 2; } } while (0)

// All values are exact in both formats. Exercise the same packed conversion
// as the projection kernels, then check the input and output on the GPU.
__host__ __device__ float pattern(unsigned i, int round) {
    return (i % 32 == 0 ? 127 : int((3*i+round) % 251)-125) * 0.125f;
}

__global__ void cast4(const float *src, __half *dst) {
    unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    float4 v = ((const float4 *)src)[i];
    ((__half2 *)dst)[2*i] = __floats2half2_rn(v.x,v.y);
    ((__half2 *)dst)[2*i+1] = __floats2half2_rn(v.z,v.w);
}

struct Errors { unsigned count[2], pos[2], delta[2]; };

__global__ void verify(const float *src, const __half *dst, Errors *p, int r) {
    unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    float ref = pattern(i,r);
    for (int j=0; j<2; ++j) {
        auto mask = __float_as_uint(ref) ^ __float_as_uint(j == 0 ? src[i] : __half2float(dst[i]));
        if (mask && atomicAdd(&p->count[j],1u) == 0) {
            p->pos[j] = i;
            p->delta[j] = mask;
        }
    }
}

// Move the inputs independently of the output. The integer copies operate
// on already packed bits. The CPU copy bypasses GPU execution entirely.
template<class Word>
__global__ void copy_words(const Word *src, Word *dst) {
    unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    dst[i] = src[i];
}

static int shifted() {
    constexpr int n = 2048*3072;
    const char *names[] = {"cast", "host", "copy64", "copy32"};
    int cards = 0;
    CHECK(hipGetDeviceCount(&cards));
    bool failed = !cards;
    for (int c=0; c<cards; ++c) {
        CHECK(hipSetDevice(c));
        char bus[32];
        CHECK(hipDeviceGetPCIBusId(bus,sizeof(bus),c));
        hipStream_t s;
        CHECK(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));
        std::vector<float> a(n);
        std::vector<uint16_t> ref(n), got(n), again(n);
        float *xbase;
        __half *ybase;
        uint16_t *zbase;
        CHECK(hipMalloc(&xbase,n*4+65536));
        CHECK(hipMalloc(&ybase,n*4+65536));
        CHECK(hipMalloc(&zbase,n*2+65536));
        unsigned input=0, errors[4]={}, changed[4]={}, masks[4]={};
        printf("HIP %d %s\n",c,bus);
        for (int r=0; r<48; ++r) {
            unsigned src_off = 4096*(1+r%4) + 16*(1+r%3);
            unsigned dst_off = 4096*(5+(r/4)%4) + 32*(1+r%3);
            auto x = xbase + src_off/4;
            auto z = zbase + src_off/2;
            auto y = ybase + dst_off/2;
            int m = r%3 == 0 ? n : r%3 == 1 ? n/4 : 33*3072;
            for (int i=0; i<m; ++i) {
                a[i] = pattern(i,r);
                __half h = __float2half(a[i]);
                memcpy(&ref[i],&h,2);
            }
            CHECK(hipMemcpy(x,a.data(),m*4,hipMemcpyHostToDevice));
            CHECK(hipMemcpy(z,ref.data(),m*2,hipMemcpyHostToDevice));
            CHECK(hipMemcpy(got.data(),z,m*2,hipMemcpyDeviceToHost));
            for (int i=0; i<m; ++i) input += ref[i] != got[i];
            for (int step=0; step<4; ++step) {
                int mode = (step+r)%4;
                CHECK(hipMemsetAsync(y,0,m*2,s));
                CHECK(hipStreamSynchronize(s));
                if (mode==0) cast4<<<m/1024,256,0,s>>>(x,y);
                if (mode==1) CHECK(hipMemcpy(y,ref.data(),m*2,hipMemcpyHostToDevice));
                if (mode==2) copy_words<<<m/1024,256,0,s>>>((const uint2 *)z,(uint2 *)y);
                if (mode==3) copy_words<<<m/512,256,0,s>>>((const unsigned *)z,(unsigned *)y);
                CHECK(hipGetLastError());
                CHECK(hipStreamSynchronize(s));
                CHECK(hipMemcpy(got.data(),y,m*2,hipMemcpyDeviceToHost));
                bool bad = false;
                for (int i=0; i<m; ++i) if (got[i]!=ref[i]) {
                    // Allocation-relative byte offsets, not physical HBM addresses.
                    if (errors[mode]++ < 100)
                        printf("%s round=%d index=%d xor=%04x src=%x dst=%x\n",
                               names[mode],r,i,got[i]^ref[i],src_off+i*(mode==0?4:2),dst_off+i*2);
                    masks[mode] |= got[i]^ref[i];
                    bad = true;
                }
                if (bad) {
                    CHECK(hipMemcpy(again.data(),y,m*2,hipMemcpyDeviceToHost));
                    for (int i=0; i<m; ++i) changed[mode] += again[i]!=got[i];
                }
            }
        }
        printf("packed source errors %u\n",input);
        failed |= input != 0;
        for (int j=0; j<4; ++j) {
            printf("%s wrong %u changed on reread %u mask %04x\n",names[j],errors[j],changed[j],masks[j]);
            failed |= errors[j] != 0;
        }
        CHECK(hipFree(xbase));
        CHECK(hipFree(ybase));
        CHECK(hipFree(zbase));
        CHECK(hipStreamDestroy(s));
    }
    return failed ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc==2 && !strcmp(argv[1],"--shift")) return shifted();
    setbuf(stdout,nullptr);
    constexpr int n = 2048*3072;
    int cards = 0;
    CHECK(hipGetDeviceCount(&cards));
    bool failed = !cards;
    for (int c=0; c<cards; ++c) {
        CHECK(hipSetDevice(c));
        char bus[32];
        CHECK(hipDeviceGetPCIBusId(bus,sizeof(bus),c));
        hipStream_t s;
        CHECK(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));
        std::vector<float> src(n);
        std::vector<__half> dst(n);
        float *x;
        __half *y;
        Errors *d;
        CHECK(hipMalloc(&x,n*sizeof(float)));
        CHECK(hipMalloc(&y,n*sizeof(float))); // same scratch size as TP3
        CHECK(hipMalloc(&d,sizeof(Errors)));
        CHECK(hipMemset(d,0,sizeof(Errors)));
        unsigned errors = 0;
        for (int r=0; r<48; ++r) {
            int m = r%3 == 0 ? n : r%3 == 1 ? n/4 : 33*3072;
            for (int i=0; i<m; ++i) src[i] = pattern(i,r);
            CHECK(hipMemcpy(x,src.data(),m*sizeof(float),hipMemcpyHostToDevice));
            cast4<<<m/1024,256,0,s>>>(x,y);
            verify<<<m/256,256,0,s>>>(x,y,d,r);
            CHECK(hipGetLastError());
            CHECK(hipStreamSynchronize(s));
            CHECK(hipMemcpy(dst.data(),y,m*sizeof(__half),hipMemcpyDeviceToHost));
            for (int i=0; i<m; ++i) if (src[i] != __half2float(dst[i])) {
                if (++errors <= 3) printf("HIP %d round %d index %d src %g dst %g\n",c,r,i,src[i],__half2float(dst[i]));
            }
        }
        Errors out = {};
        CHECK(hipMemcpy(&out,d,sizeof(out),hipMemcpyDeviceToHost));
        printf("HIP %d %s input errors %u at %u xor %x FP16 errors %u at %u xor %x roundtrip %u\n",
               c,bus,out.count[0],out.pos[0],out.delta[0],out.count[1],out.pos[1],out.delta[1],errors);
        failed |= errors || out.count[0] || out.count[1];
        CHECK(hipFree(d));
        CHECK(hipFree(y));
        CHECK(hipFree(x));
        CHECK(hipStreamDestroy(s));
    }
    return failed ? 1 : 0;
}
