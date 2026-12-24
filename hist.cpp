// The same random operations with a model without a limit and one with conversations inside of a limit:
// hist FILE STEPS SEED LIMIT.. (0: the smallest one, others: so many KB more)
#include "zerodram.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <chrono>
#include <random>
#include <thread>
#include <vector>
static void ok(int s) { if (s) { printf("error: %s\n", zd_error()); exit(1); } }
int main(int c, char** v) {
    const int steps = atoi(v[2]), seed = atoi(v[3]), room = 400;
    const int more = getenv("FLAGS") ? atoi(getenv("FLAGS")) : 0;
    // PRESS=1: the system seems to need memory at random times.
    std::atomic<bool> stop{false};
    std::thread others([&] {
        std::mt19937 g(7);
        while (getenv("PRESS") && !stop) {
            zd_press(g() % 4 ? 0 : 1 << 30, g() % 2 ? 1100 : 40000000);
            std::this_thread::sleep_for(std::chrono::microseconds(300));
        }
    });
    struct End { std::atomic<bool>& stop; std::thread& t; ~End() { stop = true; t.join(); } } end{stop, others};
    zd_model* a = zd_open(v[1], 3, more, 0);
    int64_t info[13];
    zd_info(a, info);
    const size_t dim = size_t(info[1]);
    for (int q = 4; q < c; q++) {
        zd_model* m = zd_open(v[1], 2, ZD_DISK | more, 1);
        int64_t st[12];
        zd_stats(m, st);
        zd_close(m);
        m = zd_open(v[1], 2 + q % 3, ZD_DISK | more, st[7] + atoll(v[q]) * 1024);
        std::mt19937 rng(unsigned(seed * 100 + q));
        const auto draw = [&](int n) { return int(rng() % unsigned(n)); };
        struct Pair { zd_session *x, *y; };
        std::vector<Pair> all{{zd_session_open(a, room), zd_session_open(m, room)}};
        std::vector<float> f(dim), g(dim);
        long filed = 0, inside = 0, passes = 0;
        const auto same = [&](const float* p, const float* r) {
            if (memcmp(p, r, dim * 4)) { printf("different\n"); exit(1); }
        };
        for (int s = 0; s < steps; s++) {
            const size_t at = size_t(draw(int(all.size())));
            Pair& p = all[at];
            const int n = zd_length(p.x), what = draw(100);
            std::vector<int64_t> ids(size_t(1 + draw(90)));
            for (auto& i : ids) i = draw(int(info[5]));
            const int32_t stop = 1;
            if (what < 40) {
                const int k = std::min(int(ids.size()), room - n);
                if (k <= 0) continue;
                ok(zd_append(p.x, ids.data(), k, 0, f.data(), nullptr));
                ok(zd_append(p.y, ids.data(), k, 0, g.data(), nullptr));
                same(f.data(), g.data());
            } else if (what < 60) {
                std::vector<zd_lane> x, y;
                std::vector<float> h(2 * dim * 200);
                for (size_t i = 0; i < all.size() && i < 4; i++)
                    for (int k = 0, e = 1 + draw(40); k < e && zd_length(all[i].x) + e <= room; k++) {
                        const size_t j = x.size();
                        const int64_t t = draw(int(info[5]));
                        x.push_back({all[i].x, t, h.data() + 2 * j * dim});
                        y.push_back({all[i].y, t, h.data() + (2 * j + 1) * dim});
                    }
                if (x.empty()) continue;
                ok(zd_run(x.data(), int(x.size())));
                ok(zd_run(y.data(), int(y.size())));
                for (size_t j = 0; j < x.size(); j++) same(h.data() + 2 * j * dim, h.data() + (2 * j + 1) * dim);
            } else if (what < 80) {
                const int k = draw(n + 1);
                ok(zd_truncate(p.x, k));
                ok(zd_truncate(p.y, k));
            } else if (what < 88 && all.size() < 6) {
                all.push_back({zd_fork(p.x), zd_fork(p.y)});
                if (!all.back().x || !all.back().y) ok(1);
            } else if (what < 94 && all.size() > 1) {
                zd_session_close(p.x);
                zd_session_close(p.y);
                all.erase(all.begin() + long(at));
                continue;
            } else if (n < room - 90)
                if (!zd_append(p.y, ids.data(), int(ids.size()), 0, g.data(), &stop)) { printf("not cancelled\n"); exit(1); }
            passes++;
            for (auto& o : all) (zd_filed(o.y) ? filed : inside)++;
        }
        for (auto& o : all) { zd_session_close(o.x); zd_session_close(o.y); }
        zd_stats(m, st);
        printf("%s + %s KB: fine, sessions with something in the file %ld, without %ld, experts %lld, read %lld\n", v[1] + (strlen(v[1]) > 30 ? strlen(v[1]) - 30 : 0), v[q],
               filed, inside, (long long)st[8], (long long)st[9]);
        zd_close(m);
    }
    zd_close(a);
}
