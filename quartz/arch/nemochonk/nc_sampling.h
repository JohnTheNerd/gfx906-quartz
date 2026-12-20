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
    void collect(nc_engine &e, int row, int count, int position) {
        if (!sampler) return;
        const size_t bytes = size_t(count) * QZ_TOPK_NB * QZ_TOPK * sizeof(float2);
        if (count < 1 || count > NC_MTP_MAX_T) throw nc_error{};
        if (size_t(e.M_MAX) * e.hp.n_embd * sizeof(float) < bytes) throw nc_error{};
        for (int c = 0; c < e.TP; ++c) {
            e.on(c);
            auto &k = e.C[c];
            const int off = c * e.nvl;
            const int valid = std::clamp(e.hp.n_vocab - off, 0, e.nvl);
            auto *out = reinterpret_cast<float2 *>(k.idx_tmp);
            if (count == 1) {
                qz_topk_rows<<<QZ_TOPK_NB, 256, 0, k.st>>>(k.logits + size_t(row)*e.nvl, valid, off, out);
            } else {
                // The final shard has padding, so stride and valid width can differ.
                qz_topk_tab tab = {};
                for (int i = 0; i < count; ++i) tab.p[i] = k.logits + size_t(row+i)*e.nvl;
                sampler->tk[c].resize(NC_MTP_MAX_T * QZ_TOPK_NB * QZ_TOPK);
                qz_topk_rows_tab<<<dim3(QZ_TOPK_NB,count), 256, 0, k.st>>>(tab, valid, off, out);
            }
            NC_CHECK(hipGetLastError());
            NC_CHECK(hipMemcpyAsync(sampler->tk[c].data(), out, bytes, hipMemcpyDeviceToHost, k.st));
        }
        for (int c = 0; c < e.TP; ++c) {
            e.on(c);
            NC_CHECK(hipStreamSynchronize(e.C[c].st));
        }
        sampler->key0 = position;
    }

    int pick(nc_engine &e, int row, int position, int greedy) {
        collect(e, row, 1, position);
        return sampler ? sampler->sample_row(0) : greedy;
    }
};
} // namespace nc
