// How many products per second: tilebench PATTERN...  One letter for every thread: s matrix unit, n NEON, m NEON with 8 inputs at a time
#include "kernels.hpp"
#include <arm_neon.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <pthread/qos.h>
#include <thread>
#include <vector>
using namespace zd;
constexpr int ROWS = 256;

// [k/4][32][4] to [k/8][16][2][8]
static void pairup(const uint8_t* from, size_t k, uint8_t* to) {
    for (size_t g = 0; g < k / 8; g++, from += 256, to += 256)
        for (int c = 0; c < 8; c++) {
            const uint32x4_t a = vld1q_u32((const uint32_t*)(from + 16 * c)), b = vld1q_u32((const uint32_t*)(from + 128 + 16 * c));
            vst1q_u32((uint32_t*)(to + 32 * c), vzip1q_u32(a, b));
            vst1q_u32((uint32_t*)(to + 32 * c + 16), vzip2q_u32(a, b));
        }
}

__attribute__((target("i8mm"))) static void wide(const uint8_t* xp, int rows, size_t k, const int8_t* w, int32_t* acc) {
    const size_t n = k / 8;
    for (int r = 0; r < rows; r += 32, xp += 32 * k)
        for (int i = 0; i < 32; i += 4)
            for (int c = 0; c < 32; c += 16) {
                int32x4_t a[8] = {}, b[8] = {};
                const uint8_t* x = xp + 4 * i;
                const int8_t* q = w + 8 * c;
                for (size_t g = 0; g < n; g++, x += 256, q += 256) {
                    const uint32x4_t e = vld1q_u32((const uint32_t*)x), f = vld1q_u32((const uint32_t*)(x + 128));
                    const uint8x16_t u = vreinterpretq_u8_u32(vzip1q_u32(e, f)), v = vreinterpretq_u8_u32(vzip2q_u32(e, f));
#pragma clang loop unroll(full)
                    for (int j = 0; j < 8; j++) {
                        const int8x16_t t = vld1q_s8(q + 16 * j);
                        a[j] = vusmmlaq_s32(a[j], u, t);
                        b[j] = vusmmlaq_s32(b[j], v, t);
                    }
                }
                for (int j = 0; j < 4; j++) {
                    const auto put = [&](int row, int32x4_t s, int32x4_t t) {
                        vst1q_s64((int64_t*)(acc + (r + i + row) * 32 + c + 4 * j), vzip1q_s64(vreinterpretq_s64_s32(s), vreinterpretq_s64_s32(t)));
                        vst1q_s64((int64_t*)(acc + (r + i + row + 1) * 32 + c + 4 * j), vzip2q_s64(vreinterpretq_s64_s32(s), vreinterpretq_s64_s32(t)));
                    };
                    put(0, a[2 * j], a[2 * j + 1]);
                    put(2, b[2 * j], b[2 * j + 1]);
                }
            }
}

int main(int c, char** v) {
    const size_t k = 2048;
    for (int a = 1; a < c; a++) {
        const int T = int(strlen(v[a]));
        std::vector<std::thread> th;
        std::vector<double> done((size_t)T);
        std::atomic<int> ready{0};
        std::atomic<bool> go{false}, stop{false};
        for (int t = 0; t < T; t++)
            th.emplace_back([&, t] {
                pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                std::vector<uint8_t> x(ROWS * k + 64), y(ROWS * k);
                std::vector<int8_t> w(32 * k * 4), z(32 * k * 4);
                std::vector<int32_t> acc(ROWS * 32), want(ROWS * 32);
                uint32_t s = 1 + uint32_t(t);
                for (auto& i : x) i = uint8_t((s = s * 1664525 + 1013904223) >> 24);
                for (auto& i : w) i = int8_t(int((s = s * 1664525 + 1013904223) >> 24) - 128);
                for (auto& i : w) if (i == -128) i = -127;
                for (int p = 0; p < 4; p++) pairup((const uint8_t*)w.data() + p * 32 * k, k, (uint8_t*)z.data() + p * 32 * k);
                sme_isa()->tiles(x.data(), ROWS, k, w.data(), 1, want.data());
                wide(x.data(), ROWS, k, z.data(), acc.data());
                if (memcmp(acc.data(), want.data(), acc.size() * 4)) printf("wrong\n");
                ready++;
                while (!go) std::this_thread::yield();
                double n = 0;
                int p = 0;
                while (!stop) {
                    for (int i = 0; i < 4; i++, p = (p + 1) % 4) {
                        if (v[a][t] == 's') sme_isa()->tiles(x.data(), ROWS, k, w.data() + size_t(p) * 32 * k, 1, acc.data());
                        else if (v[a][t] == 'n') neon_isa()->tiles(x.data(), ROWS, k, w.data() + size_t(p) * 32 * k, 1, acc.data());
                        else wide(x.data(), ROWS, k, z.data() + size_t(p) * 32 * k, acc.data());
                        n += double(ROWS) * double(k) * 32;
                    }
                }
                done[(size_t)t] = n;
            });
        while (ready < T) std::this_thread::yield();
        const auto t0 = std::chrono::steady_clock::now();
        go = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(700));
        stop = true;
        for (auto& t : th) t.join();
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double all = 0;
        printf("%-10s", v[a]);
        for (double d : done) all += d;
        printf(" %5.2f T/s |", all / sec / 1e12);
        for (double d : done) printf(" %.2f", d / sec / 1e12);
        printf("\n");
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }
}
