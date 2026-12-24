// Pieces of the attention of one token with a long text, one core: 128 positions, 128 dimensions, 8 queries of two digits.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <pthread/qos.h>
#include "kernels.hpp"
#include "math.hpp"
using namespace zd;
int main(int c, char** v) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const int bits = c > 1 ? atoi(v[1]) : 4;
    Stream s;
    for (int g = 0; g < 16; g++) {
        s.bits[g] = uint8_t(bits);
        s.at[g] = uint16_t(g * bits * 16);
    }
    s.bytes = 16 * bits * 16;
    alignas(128) static uint8_t rec[4][2][8 * 16 * 16 + 64];
    for (auto& a : rec) for (auto& b : a) for (auto& x : b) x = uint8_t(rand());
    alignas(128) static int8_t open[4 * 32 * 128], q[16 * 128], digit[16 * 128];
    for (auto& x : q) x = int8_t(rand());
    for (auto& x : digit) x = int8_t(rand() & 127);
    alignas(128) static int32_t acc[16 * 128], y[16 * 128];
    static float ks[128], score[8 * 128];
    for (auto& x : ks) x = 1e-3f;
    const auto time = [](const char* name, auto&& f) {
        double best = 1e9;
        for (int k = 0; k < 40; k++) {
            const auto t = std::chrono::steady_clock::now();
            for (int i = 0; i < 2000; i++) f();
            best = std::min(best, std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t).count() / 2000);
        }
        printf("%-28s %7.0f ns\n", name, best);
    };
    constexpr int R = 32, hd = 128;
    time("unpack keys", [&] {
        for (int i = 0; i < 4; i++) for (int k = 0; k < 2; k++) cache_read(s, rec[i][k], open + i * R * hd + k * R * 64, {8 * 4 * R, 4 * R, 16});
    });
    time("16 rows times keys", [&] { neon_scores(q, 16, hd, hd, open, R * hd, 4, acc, 128); });
    time("scores and largest", [&] {
        for (int h = 0; h < 8; h++) { volatile float x = joined(acc + h * 128, acc + (h + 8) * 128, ks, score + h * 128, 128, 128); (void)x; }
    });
    time("powers", [&] {
        for (int h = 0; h < 8; h++) { for (int i = 0; i < 128; i++) score[h * 128 + i] = -1.f * float(i); volatile float x = powers(score + h * 128, ks, 128, 0.f, .1f); (void)x; }
    });
    time("unpack values", [&] {
        for (int i = 0; i < 4; i++) for (int k = 0; k < 2; k++) cache_read(s, rec[i][k], open + i * R * R + k * 2 * 4 * R * R, {4 * R * R, 16, 4 * R});
    });
    time("digits", [&] { for (int h = 0; h < 8; h++) whole(score + h * 128, ks, 128, 128, 100.f, digit + h * 128, digit + (h + 8) * 128); });
    for (auto& x : digit) x = int8_t(rand() & 127);
    if (const Isa* u = sme_isa()) {
        alignas(128) static uint8_t px[32 * 64 + 256];
        alignas(128) static int32_t bacc[8 * 128], by[16 * 128];
        const auto turn = [&](const int8_t* x) {
            for (int g = 0; g < 32; g++) for (int r = 0; r < 16; r++) std::memcpy(px + g * 64 + r * 4, x + (r / 2 + (r % 2) * 8) * 128 + g * 4, 4);
        };
        turn(q);
        for (auto& x : open) x = int8_t(rand());
        time("matrix unit: keys", [&] { u->keys(px, 32, open, 4, bacc, 128); });
        neon_scores(q, 16, hd, hd, open, R * hd, 4, acc, 128);
        int bad = 0;
        for (int h = 0; h < 8; h++) for (int i = 0; i < 128; i++) bad += bacc[h * 128 + i] != 128 * acc[h * 128 + i] + acc[(h + 8) * 128 + i];
        turn(digit);
        time("matrix unit: values", [&] { u->values(px, 32, open, 4 * R * R, 4, by); });
        std::memset(by, 0, sizeof by);
        u->values(px, 32, open, 4 * R * R, 4, by);
        neon_scores(digit, 16, 128, 128, open, 4 * R * R, 4, y, hd);
        for (int h = 0; h < 8; h++) for (int d = 0; d < 128; d++) bad += by[2 * h * 128 + d] != y[h * 128 + d] || by[(2 * h + 1) * 128 + d] != y[(h + 8) * 128 + d];
        printf("wrong: %d\n", bad);
        time("turning 16 rows", [&] { turn(digit); });
    }
    time("16 rows times values", [&] { neon_scores(digit, 16, 128, 128, open, 4 * R * R, 4, y, hd); });
}
