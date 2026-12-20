// g++ -O2 -std=c++17 -Iquartz tests/nemochonk_sessions.cpp -Lbuild/tp3 -lquartz -o build/test-sessions
// Only synthetic inputs. Never log prompt or generated tokens.
#include "capi.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

static qz_ctx *ctx;
static qz_session_stats metrics() {
    qz_session_stats s{};
    assert(qz_session_stats_get(ctx,&s)==0 && s.page_tokens==512 && s.max_streams==5);
    assert(s.host_bytes<=s.host_budget_bytes && s.shared_pages<=s.active_pages);
    return s;
}
using tokens = std::vector<int32_t>;
static tokens synthetic(int n,int seed) {
    tokens t(n);
    for (int i=0;i<n;++i) t[i]=6000+((i*47+seed*137)%3079);
    return t;
}
struct job {
    tokens out;
    int id = 0, peak = 0, queued = 0;
    uint64_t shared = 0;
    bool refuse = false;
    qz_stats stats{};
    static bool emit(void *ptr,const int32_t *p,int n) {
        auto &j=*static_cast<job *>(ptr);
        int running=0, waiting=0;
        qz_sched_stats(ctx,&waiting,&running);
        j.queued=std::max(j.queued,waiting);
        j.shared=std::max(j.shared,metrics().shared_pages);
        j.peak=std::max(j.peak,running);
        j.out.insert(j.out.end(),p,p+n);
        return !j.refuse;
    }
    void start(const tokens &t,int n,int image=-1,const qz_sampling_c *sampling=nullptr) {
        qz_req_c r{};
        r.smp=sampling;
        r.prompt=t.data(); r.n_prompt=t.size(); r.max_new=n;
        if (image>=0) { r.images=&image; r.n_images=1; }
        r.cb=emit; r.user=this;
        id=qz_submit(ctx,&r);
        assert(id>0);
    }
    void wait(int reason=0) {
        int rc=qz_wait(ctx,id,&stats);
        printf("job %d rows %d cached %d out %d peak %d stop %d prefill %.0f ms decode %.0f ms\n",
            id,stats.n_prompt,stats.n_cached,stats.n_gen,peak,stats.stop,stats.prefill_ms,stats.decode_ms);
        assert(rc==0 && stats.stop==reason && stats.n_gen==int(out.size()));
    }
};

static void sampled_replay() {
    const auto prompt=synthetic(777,227);
    qz_sampling_c spec{2.0f,64,1.0f,0,0,123,4,{2,3,4,7}};
    job greedy, first, second, repeat, restored;
    greedy.start(prompt,16); greedy.wait();
    first.start(prompt,16,-1,&spec); first.wait();
    spec.seed=456;
    second.start(prompt,16,-1,&spec); second.wait();
    spec.seed=123;
    repeat.start(prompt,16,-1,&spec); repeat.wait();
    // Restore a partial checkpoint and redraw the first token for every
    // sampled request. The exact checkpoint must still work for greedy.
    for (auto *j : {&first,&second,&repeat}) assert(j->stats.n_cached==512);
    assert(first.out==repeat.out && first.out!=second.out);
    restored.start(prompt,16); restored.wait();
    assert(restored.stats.n_cached==int(prompt.size()) && restored.out==greedy.out);
    puts("sampled replay passed");
}

static void five(int n,int count,bool check) {
    std::array<job,5> batch;
    for (int i=0;i<5;++i) batch[i].start(synthetic(n,23+i),count);
    int peak=0;
    for (auto &j:batch) {
        j.wait();
        assert(j.out.size()==size_t(count));
        peak=std::max(peak,j.peak);
    }
    auto stats=metrics();
    assert(peak==5 && stats.peak_batch==5 && stats.batch_rounds>0);
    printf("batch rounds %lu, shared target rows %lu, computed prefill %lu\n",
           stats.batch_rounds,stats.batch_tokens,stats.prefill_tokens);
    if (check) for (int i=0;i<5;++i) {
        job solo;
        solo.start(synthetic(n,23+i),count); solo.wait();
        assert(solo.stats.n_cached==n && solo.out==batch[i].out);
    }
    puts("five streams passed");
}
static void vision() {
    // Minimal 56 x 56, 24-bit uncompressed BMP, with a grid of image tokens.
    constexpr int side=56;
    std::vector<unsigned char> data(54+side*side*3);
    auto put=[&](int offset,int n) {
        for (int i=0;i<4;++i) data[offset+i]=(n>>(8*i))&255;
    };
    data[0]='B'; data[1]='M'; put(2,data.size()); put(10,54); put(14,40);
    put(18,side); put(22,side); data[26]=1; data[28]=24;
    for (size_t i=54;i<data.size();i+=3) data[i+2]=255;
    int w=0,h=0;
    int image=qz_image_add(ctx,data.data(),data.size(),&w,&h);
    assert(image>=0 && w>0 && h>0);
    tokens prompt=synthetic(73,81);
    prompt.insert(prompt.begin()+3,13);
    prompt.insert(prompt.begin()+3,w*h+h-1,10);
    job a,b,replay;
    a.start(prompt,24,image);
    b.start(synthetic(91,84),26);
    a.wait(); b.wait();
    replay.start(prompt,24,image);
    replay.wait();
    assert(replay.stats.n_cached==int(prompt.size()) && a.out==replay.out);
    std::fill(data.begin()+54,data.end(),140);
    int different=qz_image_add(ctx,data.data(),data.size(),&w,&h);
    assert(different>=0 && different!=image);
    job c;
    c.start(prompt,3,different); c.wait();
    assert(c.stats.n_cached==0);
}

static void shared_cold() {
    tokens parent=synthetic(2090,130);
    tokens child=parent;
    child.resize(1536);
    auto tail=synthetic(621,41);
    child.insert(child.end(),tail.begin(),tail.end());
    job leader, follower, replay;
    leader.start(parent,25);
    follower.start(child,25);
    leader.wait(); follower.wait();
    assert(follower.stats.n_cached==1536);
    assert(std::max(leader.shared,follower.shared)>=2);
    replay.start(child,25); replay.wait();
    assert(replay.stats.n_cached==int(child.size()) && replay.out==follower.out);

    // Cancel a new leader while a sibling is waiting for its shared state.
    auto common=synthetic(2209,131);
    job stop, keep;
    stop.start(common,24); keep.start(common,24);
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    qz_abort_id(ctx,stop.id);
    stop.wait(2); keep.wait();
    assert(keep.out.size()==24);
}

static void pressure() {
    // The two initial reservations use every page. Their outputs then
    // grow past the initial allowance. The newer one resumes after the first.
    job a,b;
    auto t=synthetic(7680,800);
    a.start(synthetic(7680,700),526);
    b.start(t,531);
    a.wait(); b.wait();
    assert(a.out.size()==526 && b.out.size()==531 && metrics().preemptions>0);
    job replay;
    replay.start(t,531); replay.wait();
    printf("resume agreement %ld of 531, cached %d\n",
           std::mismatch(b.out.begin(),b.out.end(),replay.out.begin()).first-b.out.begin(), replay.stats.n_cached);
    assert(replay.stats.n_cached==int(t.size()));
    assert(replay.out==b.out);
    // Evict the prompt checkpoints to independently recompute the history.
    for (int i=0;i<25;++i) {
        job evict;
        evict.start(synthetic(8,900+i),1);
        evict.wait();
    }
    // With mixed precision, a solo cold run would assign FP16 to pages
    // originally held in Q8. Repeat the same pressure after eviction so the
    // comparison tests restore correctness with identical cache precision.
    job concurrent, cold;
    const char *pool = std::getenv("QZ_NC_FP16_KV");
    const bool mixed = pool && std::atoi(pool)>0 && std::atoi(pool)<16384;
    if (mixed) concurrent.start(synthetic(7680,700),526);
    cold.start(t,531);
    if (mixed) concurrent.wait();
    cold.wait();
    printf("cold resume agreement %ld of 531\n",
           std::mismatch(b.out.begin(),b.out.end(),cold.out.begin()).first-b.out.begin());
    assert(cold.stats.n_cached==0 && cold.out==b.out);
}

static void admission() {
    // A single request may claim the whole production window, including
    // its final partial page. Abort after allocation, before lengthy prefill.
    job whole, next;
    whole.start(synthetic(1048575,772),1);
    next.start(synthetic(177,4),8);
    int waiting=0,running=0;
    for (int i=0;i<2000;++i) {
        qz_sched_stats(ctx,&waiting,&running);
        if (waiting==1 && running==1 && metrics().active_pages==2048) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    assert(waiting==1 && running==1 && metrics().active_pages==2048);
    qz_abort_id(ctx,whole.id); whole.wait(2); next.wait();
    assert(next.out.size()==8);
}

int main(int argc,char **argv) {
    setvbuf(stdout,nullptr,_IOLBF,0);
    assert(argc>=3);
    int cap=atoi(argv[2]);
    ctx=qz_create(argv[1],cap,0,1);
    assert(ctx && qz_max_ctx(ctx)==cap);
    if (argc>=4) assert(qz_vision_attach(ctx,argv[3])==0);
    if (getenv("QZ_TEST_LARGE")) {
        assert(cap==1048576);
        five(150000,24,true);
    } else {
        assert(cap>=16384);
        five(2161,32,true);
        shared_cold();
        if (getenv("QZ_NC_SAMPLING") && atoi(getenv("QZ_NC_SAMPLING"))) sampled_replay();
        if (argc>=4) vision();
        auto a=synthetic(1073,51);
        job original;
        original.start(a,20);
        original.wait();
        job branches[3];
        for (int i=0;i<3;++i) {
            auto t=a;
            auto tail=synthetic(1100+i*33,70+i);
            t.insert(t.end(),tail.begin(),tail.end());
            branches[i].start(t,20);
        }
        for (auto &j:branches) {
            j.wait();
            assert(j.stats.n_cached>=int(a.size()));
        }
        job repeat;
        repeat.start(a,20); repeat.wait();
        assert(repeat.stats.n_cached==int(a.size()) && repeat.out==original.out);
        job cancel,other,refused;
        refused.refuse=true;
        cancel.start(synthetic(1711,1),128);
        other.start(synthetic(63,2),32);
        refused.start(synthetic(66,3),32);
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        qz_abort_id(ctx,cancel.id);
        cancel.wait(2); other.wait(); refused.wait(3);
        assert(other.out.size()==32 && refused.out.size()==1);
        if (cap==16384) {
            job big, queued;
            big.start(synthetic(cap-16,9),16);
            queued.start(synthetic(1200,10),12);
            big.wait(); queued.wait();
            assert(big.peak==1 && big.queued==1 && queued.peak==1);
            job back;
            back.start(synthetic(cap-16,9),16); back.wait();
            assert(back.stats.n_cached==cap-16 && back.out==big.out);
            assert(metrics().spill_pages && metrics().reload_pages);
            pressure();
        } else if (cap==1048576) admission();
    }
    auto final=metrics();
    assert(!final.active_pages);
    printf("parked %lu checkpoints, host %lu MiB, spill %lu, reload %lu, preemptions %lu\n",
           final.checkpoints,final.host_bytes>>20,final.spill_pages,final.reload_pages,final.preemptions);
    int resident=0,total=0;
    assert(qz_kv_stats(ctx,&resident,&total)==0 && resident<=total && total==cap);
    printf("resident %d capacity %d\n",resident,total);
    qz_destroy(ctx);
    puts("PASS");
}
