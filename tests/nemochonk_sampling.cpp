// Host-only checks. Build with hipcc -O1 -std=c++17 --offload-arch=gfx906 -DQZ_NC=3
// -Iquartz -Ithird_party -Ithird_party/llama-unicode tests/nemochonk_sampling.cpp -lrocblas
#include "arch.h"
#include "arch/nemochonk/nc_sampling.h"
#include <cassert>
#include <set>

int main() {
    qz_sampling_c spec{1.f, 3, 1.f, 0.f, 0, 123, 4, {2,3,4,7}};
    unsetenv("QZ_NC_SAMPLING");
    nc::nc_sampling off, greedy, active, bad;
    assert(off.init(&spec) && !off.sampler);
    setenv("QZ_NC_SAMPLING", "1", 1);
    assert(greedy.init(nullptr) && !greedy.sampler);
    assert(active.init(&spec));
    spec.top_k = 65;
    assert(!bad.init(&spec));

    auto &s = *active.sampler;
    assert(s.ncard == 3 && s.keyed);
    // Simulate one equally likely candidate on each card, with padded slots.
    for (int i = 0; i < s.ncard; ++i) {
        int pad = -1, id = 10+i;
        for (auto &t : s.tk[i]) memcpy(&t.y, &pad, 4);
        auto &first = s.tk[i][0];
        first.x = 1.f;
        memcpy(&first.y, &id, 4);
    }
    std::set<int> seen;
    for (int i = 0; i < 256; ++i) {
        s.key0 = 1024+i;
        int x = s.sample_row(0);
        assert(s.sample_row(0) == x);
        seen.insert(x);
    }
    assert((seen == std::set<int>{10,11,12}));
    active.params.top_k = 1;
    assert(s.sample_row(0) == 10);
    active.params.top_k = 3;
    s.tk[2][0].x = 5.f;
    for (int i = 0; i < 2; ++i) {
        active.params.top_p = i ? 1.f : .5f;
        active.params.min_p = i ? .5f : 0.f;
        for (int k = 0; k < 100; ++k) {
            s.key0 = k;
            assert(s.sample_row(0) == 12);
        }
    }
    puts("PASS TP3 host sampling, three shards, seed stability, top-k/p, min-p and greedy fallback");
}
