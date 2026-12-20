// TP3 page ownership. Only the scheduler thread touches page references.
// /stats reads the published count, never the vectors being mutated.
#pragma once
#include "nc_engine.h"
#include <atomic>
#include <list>
#include <memory>

namespace nc {

class nc_pages {
    static constexpr int P = nc_page_size;
    static constexpr size_t MiB = 1048576;
    struct page {
        int id = -1, active = 0;
        uint64_t counted = 0;
        std::vector<unsigned char> host;
    };
    using ref = std::shared_ptr<page>;
    struct checkpoint {
        std::vector<uint64_t> keys;
        std::vector<ref> blocks;
        std::vector<unsigned char> state;
        int next;
    };
    nc_engine &e;
    std::list<checkpoint> cache; // most recent first
    std::vector<std::weak_ptr<page>> physical;
    int *tables[3] = {};
    size_t state_bytes = 0, page_bytes = 0, budget = 0;
    int cursor = 0;
    uint64_t epoch = 0;
    static size_t available() {
        FILE *f = fopen("/proc/meminfo", "r");
        if (!f) return 0;
        char line[160];
        unsigned long kb = 0;
        while (fgets(line, sizeof(line), f))
            if (sscanf(line, "MemAvailable: %lu", &kb) == 1) break;
        fclose(f);
        return size_t(kb) * 1024;
    }
    // Host pressure includes token buffers, images and unrelated processes.
    // Reduce the optional store first. Never allocate the budget up front.
    size_t host_usage() {
        size_t used = 0;
        ++epoch;
        for (const auto &sn : cache) {
            used += sn.state.size() + sn.keys.size()*sizeof(uint64_t);
            for (const ref &p : sn.blocks) if (p->counted != epoch) {
                p->counted = epoch;
                used += p->host.size();
            }
        }
        return used;
    }
    bool space(size_t bytes) {
        return available() >= 1536*MiB + bytes && host_usage() + bytes <= budget;
    }
    template<class F> void arrays(int c, F copy) {
        auto &k = e.C[c];
        for (int i = 0; i < e.hp.n_layer_all; ++i) {
            if (!k.kc_q8[i]) continue;
            copy(k.ikc[i], 2*e.hp.idx_head_dim);
            copy(k.ikc_q8[i], e.hp.idx_head_dim);
            copy(k.ikc_qs[i], 4);
            copy(k.kc_q8[i], e.hp.head_dim);
            copy(k.kc_qs[i], 4);
            copy(k.vc_q8[i], e.hp.head_dim);
            copy(k.vc_qs[i], 4);
        }
    }
    // Copy every card's actual bytes, including both index representations.
    // Do not assume that the duplicated projections rounded identically.
    void transfer(int from, int to, unsigned char *host) {
        for (int c = 0; c < 3; ++c) {
            e.on(c);
            arrays(c, [&](void *base, int width) {
                size_t n = size_t(P) * width;
                auto *v = static_cast<unsigned char *>(base);
                auto *src = from < 0 ? host : v + n*from;
                auto *dst = to < 0 ? host : v + n*to;
                NC_CHECK(hipMemcpyAsync(dst, src, n, from < 0 ? hipMemcpyHostToDevice :
                                       to < 0 ? hipMemcpyDeviceToHost : hipMemcpyDeviceToDevice, e.C[c].st));
                if (host) host += n;
            });
            NC_CHECK(hipStreamSynchronize(e.C[c].st));
        }
    }
    int free_page() {
        const int count = physical.size();
        for (int j = 0; j < count; ++j) {
            int i = (cursor+j)%count;
            if (physical[i].expired()) {
                cursor = (i+1)%count;
                return i;
            }
        }
        // A checkpoint that only references active or already spilled pages
        // cannot free a GPU slot. Keep it for reuse while RAM permits.
        while (!cache.empty()) {
            if (space(page_bytes)) {
                for (auto it = cache.rbegin(); it != cache.rend(); ++it) {
                    for (const auto &p : it->blocks) {
                        if (p->active || p->id < 0) continue;
                        p->host.resize(page_bytes);
                        int i = p->id;
                        transfer(i, -1, p->host.data());
                        ++spills;
                        p->id = -1;
                        physical[i].reset();
                        return i;
                    }
                }
                throw nc_error{};
            }
            // A spill would exceed the host budget. Evict in LRU order.
            cache.pop_back();
            for (int i = 0; i < count; ++i) if (physical[i].expired()) return i;
        }
        throw nc_error{};
    }
    ref allocate() {
        auto p = std::make_shared<page>();
        p->id = free_page();
        physical[p->id] = p;
        p->active = 1;
        return p;
    }
    void snapshot(nc_sequence &s, unsigned char *buf, bool save) {
        for (int c = 0; c < 3; ++c) {
            e.on(c);
            auto &k = e.C[c];
            auto move = [&](void *gpu, size_t bytes) {
                if (save) NC_CHECK(hipMemcpyAsync(buf, gpu, bytes, hipMemcpyDeviceToHost, k.st));
                else NC_CHECK(hipMemcpyAsync(gpu, buf, bytes, hipMemcpyHostToDevice, k.st));
                buf += bytes;
            };
            move(k.recr_slab + e.state_offset(k, &s), k.recr_slab_bytes);
            if (e.load_mtp) move(e.hidden(k, &s), e.hp.n_embd * sizeof(float));
            NC_CHECK(hipStreamSynchronize(k.st));
        }
    }
public:
    struct session : nc_sequence {
        std::vector<ref> blocks;
        std::vector<uint64_t> keys;
        int next = -1;
        session() = default;
        session(const session &) = delete;
        session &operator=(const session &) = delete;
        ~session() { for (auto &p : blocks) --p->active; }
    };
    std::atomic<int> resident{0};
    std::atomic<uint64_t> active{0}, shared{0}, checkpoints{0}, host{0}, spills{0}, reloads{0};
    size_t host_limit() const { return budget; }
    explicit nc_pages(nc_engine &engine) : e(engine) {}
    ~nc_pages() {
        for (int c = 0; c < 3; ++c) if (tables[c]) {
            (void)hipSetDevice(e.C[c].dev);
            (void)qz_dfree(tables[c]);
        }
    }
    static int pages(int n) { return (n+P-1)/P; }
    void init() {
        physical.resize(pages(e.capacity));
        budget = size_t(std::clamp(qz_env_int("QZ_NC_CACHE_MIB", 4096), 0, 4096))*MiB;
        for (int c = 0; c < 3; ++c) {
            e.on(c);
            NC_CHECK(qz_dmalloc(&tables[c], physical.size()*e.max_streams*sizeof(int), "nc pages"));
            state_bytes += e.C[c].recr_slab_bytes + (e.load_mtp ? e.hp.n_embd*4 : 0);
            arrays(c, [&](void *, int width) { page_bytes += P*width; });
        }
    }
    void publish() {
        int n = 0, running = 0, common = 0;
        for (auto &w : physical) if (auto p = w.lock()) {
            ++n;
            running += p->active > 0;
            common += p->active > 1;
        }
        active = running;
        shared = common;
        checkpoints = cache.size();
        host = host_usage();
        resident.store(std::min(e.capacity, n*P), std::memory_order_relaxed);
    }
    void clear() { cache.clear(); publish(); }
    void trim() {
        if (available() < 1536*MiB) clear();
    }
    void grow(session &s, int n) {
        const int want = pages(n);
        if (want > int(physical.size())) throw nc_error{};
        if (want <= int(s.blocks.size()) && !s.spans.empty()) return;
        while (int(s.blocks.size()) < want) s.blocks.push_back(allocate());
        s.spans.clear();
        std::vector<int> ids;
        for (auto &p : s.blocks) {
            const int base = p->id*P;
            if (!s.spans.empty() && s.spans.back().base+s.spans.back().rows == base) s.spans.back().rows += P;
            else s.spans.push_back({int(ids.size())*P, base, P});
            ids.push_back(p->id);
        }
        for (int c = 0; c < 3; ++c) {
            e.on(c);
            s.map[c] = tables[c] + s.slot*physical.size();
            NC_CHECK(hipMemcpy(s.map[c], ids.data(), ids.size()*sizeof(int), hipMemcpyHostToDevice));
        }
        publish();
    }
    // Two cold requests can share a prefix before either completes. All
    // writes are on the same per-card stream. Keep the shifted MTP boundary
    // private even if the last token lands at the very end of a page.
    void fork_prefix(const session &src, session &dst) {
        const int count = pages(src.pos);
        if (count < 1 || count > int(dst.blocks.size()) || dst.pos) throw nc_error{};
        for (int i = 0; i < count-1; ++i) {
            --dst.blocks[i]->active;
            dst.blocks[i] = src.blocks[i];
            ++dst.blocks[i]->active;
        }
        transfer(src.blocks[count-1]->id, dst.blocks[count-1]->id, nullptr);
        for (int c = 0; c < 3; ++c) {
            e.on(c);
            auto &k = e.C[c];
            NC_CHECK(hipMemcpyAsync(k.recr_slab + e.state_offset(k, &dst),
                                    k.recr_slab + e.state_offset(k, &src), k.recr_slab_bytes,
                                    hipMemcpyDeviceToDevice, k.st));
            if (e.load_mtp)
                NC_CHECK(hipMemcpyAsync(e.hidden(k, &dst), e.hidden(k, &src),
                                        e.hp.n_embd*sizeof(float), hipMemcpyDeviceToDevice, k.st));
        }
        dst.pos = src.pos;
        dst.next = src.next;
        dst.spans.clear();
        grow(dst, dst.pos);
    }
    void start(session &s, int reserve, bool allow_exact = true) {
        auto best = cache.end();
        for (auto it = cache.begin(); it != cache.end(); ++it) {
            // A checkpoint holds the greedy next token, not a distribution.
            if (!allow_exact && it->keys.size() == s.keys.size()) continue;
            if (it->keys.size() > s.keys.size() || (best != cache.end() && it->keys.size() <= best->keys.size())) continue;
            if (std::equal(it->keys.begin(), it->keys.end(), s.keys.begin())) best = it;
        }
        if (best == cache.end()) {
            for (int c = 0; c < 3; ++c) {
                e.on(c);
                auto &k = e.C[c];
                NC_CHECK(hipMemsetAsync(k.recr_slab + e.state_offset(k, &s), 0, k.recr_slab_bytes, k.st));
            }
        } else {
            s.pos = best->keys.size();
            s.next = best->next;
            snapshot(s, best->state.data(), false);
            s.blocks = best->blocks;
            cache.splice(cache.begin(), cache, best);
            for (auto &p : s.blocks) ++p->active;
            for (auto &p : s.blocks) if (p->id < 0) {
                p->id = free_page();
                physical[p->id] = p;
                transfer(-1, p->id, p->host.data());
                ++reloads;
                std::vector<unsigned char>().swap(p->host);
            }
            // Shifted MTP writes row pos-1 even for a page-aligned prefix.
            // Share the earlier immutable pages. Detach the last page if a
            // sibling uses it or a deeper checkpoint depends on its suffix.
            auto &tail = s.blocks.back();
            bool fork = tail->active > 1;
            for (auto &sn : cache)
                if (sn.keys.size() > size_t(s.pos) && sn.blocks[s.blocks.size()-1] == tail) fork = true;
            if (fork && tail->active == 1) {
                // At full capacity reclaim the stale suffix in place.
                int pinned = 0;
                for (auto &w : physical) if (auto p = w.lock()) pinned += p->active > 0;
                if (pinned == int(physical.size())) {
                    cache.remove_if([&](const checkpoint &sn) {
                        return sn.keys.size() > size_t(s.pos) && sn.blocks[s.blocks.size()-1] == tail;
                    });
                    fork = false;
                }
            }
            if (fork) {
                auto copy = allocate();
                transfer(tail->id, copy->id, nullptr);
                --tail->active;
                tail = std::move(copy);
            }
        }
        grow(s, reserve);
    }
    void save(session &s) {
        if (s.pos <= 0 || s.next < 0 || !budget) return;
        const size_t bytes = state_bytes + s.pos*sizeof(uint64_t);
        if (bytes > budget) return;
        cache.remove_if([&](const checkpoint &sn) {
            return sn.keys.size() == size_t(s.pos) && std::equal(sn.keys.begin(), sn.keys.end(), s.keys.begin());
        });
        while (!cache.empty() && (cache.size() >= 24 || !space(bytes))) cache.pop_back();
        if (!space(bytes)) return;
        checkpoint sn;
        sn.next = s.next;
        sn.keys.assign(s.keys.begin(), s.keys.begin()+s.pos);
        sn.blocks.assign(s.blocks.begin(), s.blocks.begin()+pages(s.pos));
        sn.state.resize(state_bytes);
        snapshot(s, sn.state.data(), true);
        cache.push_front(std::move(sn));
        publish();
    }
};
} // namespace nc
