// g++ -O2 -std=c++17 -Iquartz tests/pixtral_tp3.cpp -Lbuild/tp3 -lquartz -Wl,-rpath,"$PWD/build/tp3" -o build/test_pixtral
// QZ_TP=3 QZ_LINK=host build/test_pixtral /path/to/mmproj.gguf
#include "vision/pixtral.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

int main(int argc, char **argv) {
    using namespace pixtral;
    if (argc != 2) return 2;
    std::unique_ptr<qz_vision, decltype(&qz_vision_free)> v(qz_vision_load(argv[1]), qz_vision_free);
    if (!v || qz_vision_n_embd(v.get()) != 3072) return 1;
    std::vector<float> first;
    for (int size : {224, 1540, 224}) {
        const int width = size == 224 ? 336 : size;
        std::vector<unsigned char> rgb((size_t) width * size * 3);
        for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = (i * 31 + i / 73) % 251;
        int x = 0, y = 0;
        int n = qz_vision_encode_rgb(v.get(), rgb.data(), width, size, &x, &y);
        if (x != width / 28 || y != size / 28 || n != x*y + y - 1) return 1;
        std::vector<float> rows((size_t)n * 3072);
        if (qz_vision_copy_rows(v.get(), rows.data()) != n) return 1;
        if (!std::all_of(rows.begin(), rows.end(), [](float f) { return std::isfinite(f); })) return 1;
        if (std::equal(rows.begin(), rows.begin() + 3072, rows.begin() + 3072)) return 1;
        if (first.empty()) first = rows;
        else if (size == 224 && rows != first) return 1;
        printf("Pixtral %dx%d, %d rows, %.1f ms\n", width, size, n, qz_vision_last_ms(v.get()));
    }
    return 0;
}
