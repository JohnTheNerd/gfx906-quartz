// Standalone, synthetic-only trace driver. See docs/nemochonk-profile.md.
// Link the same TP3 objects as libquartz and time the engine's host waits.
#include "capi.h"
#include <hip/hip_runtime.h>
#include <rocprofiler-sdk-roctx/roctx.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>

using timer = std::chrono::steady_clock;
using ns = std::chrono::nanoseconds;

struct metrics {
    long long waits = 0, launches = 0, copies = 0, bytes = 0;
    ns sync{}, copy{};
};
static metrics stats;
static int delay_ns;
static bool active;

extern "C" hipError_t __real_hipStreamSynchronize(hipStream_t);
extern "C" hipError_t __wrap_hipStreamSynchronize(hipStream_t s) {
    if (!active) return __real_hipStreamSynchronize(s);
    const auto start = timer::now();
    const auto rc = __real_hipStreamSynchronize(s);
    stats.sync += timer::now() - start;
    ++stats.waits;
    return rc;
}

extern "C" hipError_t __real_hipMemcpyAsync(void*, const void*, size_t, hipMemcpyKind, hipStream_t);
extern "C" hipError_t __wrap_hipMemcpyAsync(void* dst, const void* src, size_t n, hipMemcpyKind kind, hipStream_t s) {
    if (!active) return __real_hipMemcpyAsync(dst, src, n, kind, s);
    const auto start = timer::now();
    const auto rc = __real_hipMemcpyAsync(dst, src, n, kind, s);
    stats.copy += timer::now() - start;
    ++stats.copies;
    if (kind == hipMemcpyDeviceToHost || kind == hipMemcpyHostToDevice) stats.bytes += n;
    return rc;
}

extern "C" hipError_t __real_hipLaunchKernel(const void*, dim3, dim3, void**, size_t, hipStream_t);
extern "C" hipError_t __wrap_hipLaunchKernel(const void* f, dim3 grid, dim3 block, void** args, size_t shared, hipStream_t s) {
    if (active) {
        ++stats.launches;
        if (delay_ns) {
            const auto until = timer::now() + ns(delay_ns);
            while (timer::now() < until) {}
        }
    }
    return __real_hipLaunchKernel(f, grid, block, args, shared, s);
}

struct run {
    bool first = true;
    bool trace;
    metrics prefill;
    static bool emit(void* ptr, const int32_t*, int) {
        auto& r = *static_cast<run*>(ptr);
        if (r.first) {
            r.prefill = stats;
            stats = {};
            r.first = false;
            if (r.trace) roctxMarkA("decode");
        } else if (r.trace) roctxMarkA("emit");
        return true;
    }
};

static void report(const char* phase, const metrics& v, double ms, int cycles) {
    printf(" %s %.3f ms rounds %d launches %lld waits %lld wait_ms %.3f copies %lld copy_ms %.3f DMA_MiB %.3f\n",
           phase, ms, cycles, v.launches, v.waits, v.sync.count()/1e6, v.copies, v.copy.count()/1e6, v.bytes/1048576.);
}

// qz_generate waits for the single engine thread before returning. Its callbacks
// and all wrapped calls inside one generation run on that thread.
static void measure(qz_ctx* ctx, const char* label, int n, int k, int out, int delay, bool trace) {
    std::vector<int32_t> ids(n, 6100);
    if (k < 0) unsetenv("QZ_NC_MTP");
    else setenv("QZ_NC_MTP", std::to_string(k).c_str(), 1);
    stats = {};
    delay_ns = delay;
    run r{true, trace, {}};
    qz_stats timing{};
    if (trace) {
        roctxProfilerResume(0);
        roctxMarkA(label);
    }
    active = true;
    int rc = qz_generate(ctx, ids.data(), n, out, nullptr, 0, run::emit, &r, &timing);
    active = false;
    if (trace) {
        roctxMarkA("end");
        roctxProfilerPause(0);
    }
    if (rc || timing.n_gen != out || r.first) std::exit(2);
    printf("%s pos %d cached %d depth %d delay_ns %d traced %d generated %d\n",
           label, n, timing.n_cached, k, delay, trace, timing.n_gen);
    report("prefill", r.prefill, timing.prefill_ms, timing.prefill_cycles);
    report("decode", stats, timing.decode_ms, timing.decode_cycles);
    fflush(stdout);
}

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    roctxProfilerPause(0);
    unsetenv("QZ_NC_MTP");
    auto* ctx = qz_create(argv[1], 1048576, 0, 1);
    if (!ctx) return 1;
    measure(ctx, "warmup", 512, 1, 9, 0, false);
    measure(ctx, "dense", 512, 0, 6, 0, true);
    measure(ctx, "sparse_warmup", 4096, 2, 20, 0, false);
    measure(ctx, "sparse", 4608, 2, 10, 0, true);
    measure(ctx, "single", 4609, 0, 6, 0, true);
    measure(ctx, "pair", 4610, 1, 7, 0, true);
    measure(ctx, "quad", 4611, 3, 13, 0, true);
    // Compare adjacent runs with and without added CPU work per direct launch.
    int pos = 4612;
    for (int k : {0, 1, 2, 3, -1})
        for (int delay : {0, 1000, 0})
            measure(ctx, "cpu_test", pos++, k, 49, delay, false);
    qz_destroy(ctx);
}
