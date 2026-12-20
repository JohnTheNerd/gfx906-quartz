// Optional TP3 target sampling. The draft is still greedy. The target draw
// is keyed by absolute position, so a rejected draft consumes no RNG state.
#pragma once
#include "nc_engine.h"
#include "core/sampler.h"
#include <memory>

namespace nc {
struct nc_sampling {
    qz_sampling params;
    std::unique_ptr<qz_sampler> sampler;

    bool init(const qz_sampling_c *spec) {
        if (!spec || !qz_env_on("QZ_NC_SAMPLING")) return true;
        if (!qz_sampling_from_c(spec, params)) return false;
        sampler = std::make_unique<qz_sampler>();
        sampler->ncard = nc_engine::TP;
        sampler->keyed = true;
        sampler->set(&params);
        for (int c = 0; c < nc_engine::TP; ++c)
            sampler->tk[c].resize(QZ_TOPK_NB * QZ_TOPK);
        return true;
    }

    // Immediately after a target forward, before any subsequent draft can
    // overwrite logits. Each vocabulary shard has stride nvl, including
    // padding on the last card. The index scratch is idle after attention.
    int pick(nc_engine &e, int row, int position, int greedy) {
        if (!sampler) return greedy;
        constexpr size_t bytes = QZ_TOPK_NB * QZ_TOPK * sizeof(float2);
        if (size_t(e.M_MAX) * e.hp.n_embd * sizeof(float) < bytes) throw nc_error{};
        for (int c = 0; c < e.TP; ++c) {
            e.on(c);
            auto &k = e.C[c];
            const int off = c * e.nvl;
            const int valid = std::clamp(e.hp.n_vocab - off, 0, e.nvl);
            auto *out = reinterpret_cast<float2 *>(k.idx_tmp);
            qz_topk_rows<<<QZ_TOPK_NB, 256, 0, k.st>>>(k.logits + size_t(row)*e.nvl, valid, off, out);
            NC_CHECK(hipGetLastError());
            NC_CHECK(hipMemcpyAsync(sampler->tk[c].data(), out, bytes, hipMemcpyDeviceToHost, k.st));
        }
        for (int c = 0; c < e.TP; ++c) {
            e.on(c);
            NC_CHECK(hipStreamSynchronize(e.C[c].st));
        }
        sampler->key0 = position;
        return sampler->sample_row(0);
    }
};
} // namespace nc
