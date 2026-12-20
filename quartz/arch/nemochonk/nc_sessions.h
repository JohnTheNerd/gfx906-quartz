// TP3 continuous scheduler. The engine thread owns both the execution
// slots and the cache. Only admission and completion take the queue lock.
#pragma once
#include "core/batch.h"
#include "nc_pages.h"
#include "nc_sampling.h"
#include <array>

namespace nc {
struct nc_sessions {
    using clock = std::chrono::steady_clock;
    static constexpr int limit = nc_engine::max_streams;
    struct stream : qz_bstream {
        nc_pages::session state;
        nc_sampling sampling;
        std::vector<int32_t> images;
        clock::time_point entered = clock::now(), first;
        int depth = 1;
        int follow = 0, fork_at = 0;
        bool ready = false;
    };
    nc_engine &e;
    nc_pages store;
    std::array<std::unique_ptr<stream>, limit> live;
    const int width = std::clamp(qz_env_int("QZ_NC_BATCH", limit), 1, limit);
    int image_slot = -1;
    unsigned turn = 0;
    bool draining = false;
    std::atomic<uint64_t> prefills{0}, rounds{0}, rows_batched{0}, peak{0}, preemptions{0};
    void stats(qz_session_stats &out) const {
        out = {uint64_t(width), nc_page_size, store.active, store.shared, store.checkpoints,
               store.host, store.host_limit(), prefills, rounds, rows_batched, peak,
               preemptions, store.spills, store.reloads};
    }

    explicit nc_sessions(nc_engine &engine) : e(engine), store(e) {}
    static double elapsed(clock::time_point start) {
        return std::chrono::duration<double, std::milli>(clock::now()-start).count();
    }
    int free_rows() const {
        return (nc_pages::pages(e.capacity) - int(store.active.load())) * nc_page_size;
    }
    bool valid(const qz_req &r) const {
        return r.n_prompt > 0 && size_t(r.n_prompt) == r.prompt.size() && r.max_new >= 0 &&
               r.n_prompt <= e.capacity && r.max_new <= e.capacity-r.n_prompt &&
               r.n_images >= 0 && size_t(r.n_images) == r.images.size();
    }
    int reservation(const qz_req &r) const {
        // The API's omitted output limit can span the whole remaining window.
        // Reserve the input and an initial decode allowance, grow on demand.
        return r.n_prompt + std::min(r.max_new, 512);
    }
    template<class C> void enter(C &ctx, qz_req &r) {
        int i = 0;
        while (i < width && live[i]) ++i;
        if (i == width) throw nc_error{};
        live[i] = std::make_unique<stream>();
        auto &s = *live[i];
        s.r = &r;
        s.state.slot = i;
        r.st = {};
        r.st.n_prompt = r.n_prompt;
        if (!valid(r) || !s.sampling.init(r.greedy ? nullptr : &r.smp)) {
            s.stop = -1; s.end = true; return;
        }
        if (r.abort) { s.stop = 2; s.end = true; return; }
        auto &a = s.state;
        a.keys.reserve(r.n_prompt);
        for (int32_t t : r.prompt) a.keys.push_back(uint32_t(t));
        if (r.n_images) {
            if (!ctx.vis || !ctx.image_rows(r.prompt.data(), r.n_prompt, r.images.data(), r.n_images,
                                            s.images, a.keys)) {
                s.stop = -1; s.end = true; return;
            }
            image_slot = i;
        }
        store.trim();
        store.start(a, reservation(r), !s.sampling.sampler);
        r.st.n_cached = a.pos;
        // A cold follower waits only through complete matching prefill
        // chunks, or through its leader's exact prompt. Compare image keys
        // as well as text. Never chain followers or wait on a later request.
        if (a.pos == 0) for (const auto &leader : live) {
            if (!leader || leader.get() == &s || leader->end || leader->ready || leader->follow) continue;
            const auto &source = leader->state;
            int common = 0;
            // A sampled follower must compute its own final logits.
            const int n = std::min(r.n_prompt - int(bool(s.sampling.sampler)), leader->r->n_prompt);
            while (common < n && a.keys[common] == source.keys[common]) ++common;
            if (common <= source.pos) continue;
            const int fork = common == leader->r->n_prompt ? common :
                source.pos + (common-source.pos)/nc_page_size*nc_page_size;
            if (fork > source.pos && fork > s.fork_at) {
                s.follow = leader->r->id;
                s.fork_at = fork;
            }
        }
    }
    template<class C> void prefill(C &ctx, stream &s) {
        auto &r = *s.r;
        auto &a = s.state;
        int m = std::min(e.chunk_rows, r.n_prompt-a.pos);
        // A larger chunk must still stop at an agreed cold fork. Keep
        // one-page turns for responsive scheduling alongside active decode.
        for (const auto &f : live) {
            if (!f || f.get() == &s) continue;
            if (f->ready) m = std::min(m, nc_page_size);
            if (f->follow == r.id && f->fork_at > a.pos) m = std::min(m, f->fork_at - a.pos);
        }
        // Keep the first page for short prompt replays. Long solo prompts
        // can use the full chunk before their first optional snapshot.
        const int first = r.n_prompt < 2*nc_page_size ? nc_page_size : e.chunk_rows;
        for (int boundary : {first, 8192, 65536})
            if (a.pos < boundary) m = std::min(m, boundary-a.pos);
        if (m > 0) {
            const bool last = a.pos+m == r.n_prompt;
            // Keep a small number of branch points in addition to the
            // exact prompt and decode checkpoints. Each snapshot costs 30 MiB.
            bool mark = last || a.pos+m == nc_page_size || a.pos+m == first ||
                        a.pos+m == 8192 || a.pos+m == 65536;
            for (const auto &f : live)
                if (f && f->follow == r.id && f->fork_at == a.pos+m) mark = true;
            e.seq = &a;
            // A yielded stream has already emitted its final anchor. Use
            // the same attention reduction as uninterrupted decode for it.
            const bool resume = r.slice > 0 && last && m == 1 && a.pos == r.st.n_cached;
            a.next = e.forward_chunk(r.prompt.data()+a.pos, m, a.pos, mark,
                r.n_images ? ctx.img_dev : nullptr, r.n_images ? s.images.data()+a.pos : nullptr, resume);
            a.pos += m;
            ++r.st.prefill_cycles;
            prefills += m;
            if (mark) {
                store.save(a);
                for (auto &f : live) if (f && f->follow == r.id && f->fork_at == a.pos) {
                    if (store.fork_prefix(a, f->state)) f->r->st.n_cached = a.pos;
                    f->follow = 0;
                }
            }
        }
        if (a.pos == r.n_prompt) {
            if (image_slot == a.slot) image_slot = -1;
            s.ready = true;
            r.st.prefill_ms = elapsed(s.entered);
            s.first = clock::now();
            if (r.max_new == 0) { s.end = true; return; }
            ++r.st.decode_tok;
            // Keep state.next greedy for checkpoints and forks. The actual
            // emitted token is the stream's next decode input.
            s.anchor = s.sampling.pick(e, 0, a.pos, a.next);
            qz_bemit(s, &s.anchor, 1);
        }
    }
    // The solo path keeps adaptive native MTP. A multi-sequence round
    // verifies one anchor per independent history in a shared target pass.
    void round(stream **streams, int n) {
        int32_t in[limit], out[limit];
        nc_sequence *rows[limit];
        for (int j = 0; j < n; ++j) {
            stream &s = *streams[j];
            rows[j] = &s.state;
            in[j] = s.anchor;
            ++s.r->st.decode_cycles;
        }
        e.seq = rows[0];
        if (n == 1) {
            auto &s = *streams[0];
            auto &a = s.state;
            auto &r = *s.r;
            const int cfg = qz_env_int("QZ_NC_MTP", -1);
            int remaining = r.max_new - int(s.gen.size());
            int k = std::min({cfg < 0 ? s.depth : std::min(cfg,3), remaining-1, e.capacity-a.pos-2});
            if (k >= 1 && e.has_mtp() && r.n_prompt >= 2) {
                r.st.dspine = 1;
                int32_t draft[4] = {s.anchor}, pred[4];
                for (int d = 0; d < k; ++d) draft[d+1] = e.run_mtp_draft(draft[d], a.pos-1+d);
                e.run_verify(draft, k+1, a.pos, pred);
                // Collect once, but only draw for accepted positions. sample_row
                // adds the row index to the first position for keyed sampling.
                if (e.batch_sample) s.sampling.collect(e, 0, k+1, a.pos+1);
                int take = 0;
                do {
                    a.next = pred[take];
                    if (s.sampling.sampler)
                        pred[take] = e.batch_sample ? s.sampling.sampler->sample_row(take)
                                                    : s.sampling.pick(e, take, a.pos+take+1, a.next);
                    ++take;
                } while (take <= k && pred[take-1] == draft[take] &&
                         std::find(r.stop.begin(), r.stop.end(), pred[take-1]) == r.stop.end());
                e.mtp_commit(take-1, k+1, a.pos, a.pos+take);
                for (int j = 0; j < take; ++j) a.keys.push_back(uint32_t(draft[j]));
                a.pos += take;
                s.anchor = pred[take-1];
                r.st.decode_tok += take;
                s.depth = std::clamp(s.depth + (take == k+1 ? 1 : -1), 1, a.pos >= 8192 ? 2 : 3);
                qz_bemit(s, pred, take);
                return;
            }
            out[0] = e.forward_chunk(in, 1, rows[0]->pos, true, nullptr, nullptr, true);
        } else {
            e.forward_chunk(in, n, 0, true, nullptr, nullptr, true, out, false, rows);
            ++rounds;
            rows_batched += n;
            if (uint64_t(n) > peak) peak = n;
        }
        for (int j = 0; j < n; ++j) {
            auto &s = *streams[j];
            auto &a = s.state;
            a.keys.push_back(uint32_t(in[j]));
            ++a.pos;
            a.next = out[j];
            s.anchor = s.sampling.pick(e, j, a.pos, a.next);
            ++s.r->st.decode_tok;
            qz_bemit(s, &s.anchor, 1);
        }
    }
    void finish(qz_sched &sched, int i, int why) {
        auto &s = *live[i];
        qz_req *r = s.r;
        if (s.ready && s.state.pos > r->n_prompt && why != 2 && why != -1) store.save(s.state);
        if (s.ready) r->st.decode_ms = elapsed(s.first);
        else r->st.prefill_ms = elapsed(s.entered);
        r->st.n_gen = int(s.gen.size());
        r->st.stop = why;
        r->rc = why == -1 ? -1 : 0;
        if (image_slot == i) image_slot = -1;
        for (auto &f : live) if (f && f->follow == r->id) f->follow = 0;
        e.seq = nullptr;
        live[i].reset();
        store.publish();
        sched.batch_left(r);
    }
    template<class C> void run(C &ctx, qz_req &first) {
        auto &sched = ctx.sched;
        e.packed_verify = qz_env_int("QZ_NC_PACKED",1) != 0;
        e.packed_group = qz_env_int("QZ_NC_PACKED_GDP",1) != 0;
        draining = false;
        try {
            enter(ctx, first);
            for (;;) {
                for (int i = 0; i < width; ++i) if (auto &s = live[i]) {
                    if (s->r->abort || ctx.aborted) finish(sched,i,2);
                    else if (s->end) finish(sched,i,s->stop);
                }
                if (std::none_of(live.begin(), live.end(), [](auto &s){ return bool(s); })) break;
                sched.run_fns();
                while (!draining && !ctx.aborted && std::find(live.begin(),live.end(),nullptr) != live.end()) {
                    const int room = free_rows();
                    auto joined = sched.take_joiners(1, [&](const qz_req &r) {
                        return !valid(r) || (reservation(r) <= room && (!r.n_images || image_slot < 0));
                    });
                    if (joined.empty()) break;
                    enter(ctx,*joined.front());
                }
                // At most one chunk per turn so established streams keep
                // making progress while long prompts enter the batch.
                for (int j = 0; j < width; ++j) {
                    const int i = turn++ % width;
                    if (live[i] && !live[i]->follow && !live[i]->ready && !live[i]->end) {
                        prefill(ctx, *live[i]);
                        break;
                    }
                }
                for (int i = 0; i < width; ++i)
                    if (live[i] && live[i]->end) finish(sched,i,live[i]->stop);
                stream *group[limit];
                int n = 0;
                for (int i = 0; i < width; ++i) if (auto &s = live[i]) {
                    if (s->ready && !s->end && !s->r->abort && !ctx.aborted) group[n++] = s.get();
                }
                if (!n) continue;
                bool retry = false;
                for (int j = 0; j < n; ++j) {
                    auto &s = *group[j];
                    auto &a = s.state;
                    const int need = std::min(e.capacity, a.pos + (n == 1 && e.load_mtp ? 4 : 1));
                    if (nc_pages::pages(need) <= int(a.blocks.size())) continue;
                    if (free_rows() >= nc_page_size) { store.grow(a, need); continue; }
                    // All physical pages are committed. Yield the newest
                    // stream, preserving emitted tokens in the scheduler.
                    // Drain the rest before resuming to avoid a yield loop.
                    int victim = -1;
                    for (int i = 0; i < width; ++i)
                        if (live[i] && !live[i]->end && (victim < 0 || live[i]->entered > live[victim]->entered)) victim = i;
                    ++preemptions;
                    draining = true;
                    if (victim >= 0) finish(sched,victim,5);
                    retry = true;
                    break;
                }
                if (!retry) round(group,n);
            }
        } catch (...) {
            fprintf(stderr,"nemochonk: batch failed, invalidating session cache\n");
            for (int i = 0; i < width; ++i) if (live[i]) finish(sched,i,-1);
            store.clear();
        }
    }
};
} // namespace nc
