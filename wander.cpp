// Random histories of some conversations with one text: they grow, are cut and copied. Every state must be the one that
// a single long pass gives. For the checkers of memory and threads: wander FILE SEED STEPS [threads] [flags] [memory]
#include "zerodram.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

int main(int c, char** v) {
    const int steps = atoi(v[3]), threads = c > 4 ? atoi(v[4]) : 3, flags = c > 5 ? atoi(v[5]) : 0;
    long long memory = c > 6 ? atoll(v[6]) : 0;
    if (memory == 1) {
        zd_model* m = zd_open(v[1], threads, flags, 1);
        int64_t st[12];
        if (!m || zd_stats(m, st)) return printf("%s\n", zd_error()), 1;
        zd_close(m);
    }
    zd_model* m = zd_open(v[1], threads, flags, memory);
    if (!m) return printf("%s\n", zd_error()), 1;
    int64_t info[13];
    zd_info(m, info);
    const int dim = int(info[1]), vocab = int(info[5]), most = 400;
    std::mt19937_64 rng(uint64_t(atoi(v[2])));
    const auto pick = [&](int n) { return int(rng() % uint64_t(n)); };
    std::vector<int64_t> ids(most);
    for (auto& i : ids) i = pick(vocab);
    std::vector<float> want(size_t(most * dim)), got(size_t(most * dim));
    const auto run = [&](zd_session* s, int from, int count, float* o) {
        std::vector<zd_lane> lane;
        for (int i = 0; i < count; i++) lane.push_back({s, ids[size_t(from + i)], o + size_t(i * dim)});
        return zd_run(lane.data(), count);
    };
    std::vector<zd_session*> open{zd_session_open(m, most)};
    for (int i = 0; i < most; i += 50)
        if (run(open[0], i, 50, &want[size_t(i * dim)])) return printf("%s\n", zd_error()), 1;
    int bad = 0, checked = 0;
    const bool talk = getenv("TALK");
    const auto compare = [&](int from, int count, const float* o) {
        checked += count;
        for (int i = 0; i < count; i++) {
            const bool wrong = std::memcmp(o + i * dim, &want[size_t((from + i) * dim)], size_t(dim) * 4) != 0;
            bad += wrong;
            if (talk) printf("      state %d %s\n", from + i, wrong ? "WRONG" : "right");
        }
    };
    for (int k = 0; k < steps; k++) {
        const int i = pick(int(open.size())), what = pick(100);
        zd_session* s = open[size_t(i)];
        const int n = zd_length(s), left = most - n;
        if (what < 25 && left) {
            const int count = std::min(left, 1 + pick(150));
            if (talk) printf("%d: session %d (%d) + %d tokens\n", k, i, n, count);
            if (zd_append(s, &ids[size_t(n)], count, 0, got.data(), nullptr)) return printf("%s\n", zd_error()), 1;
            compare(n + count - 1, 1, got.data());
        } else if (what < 60) {
            std::vector<zd_lane> lane;
            std::vector<int> at;
            for (zd_session* t : open) {
                const int from = zd_length(t), count = std::min(most - from, 1 + pick(pick(2) ? 2 : 8));
                if (from + 8 >= most || pick(4) == 0) continue;
                for (int j = 0; j < count; j++) {
                    lane.push_back({t, ids[size_t(from + j)], &got[lane.size() * size_t(dim)]});
                    at.push_back(from + j);
                }
            }
            if (lane.empty()) continue;
            if (talk) {
                printf("%d: a pass of", k);
                for (size_t j = 0; j < open.size(); j++) printf(" session %d: %ld,", int(j), std::count_if(lane.begin(), lane.end(), [&](const zd_lane& l) { return l.session == open[j]; }));
                printf("\n");
            }
            if (zd_run(lane.data(), int(lane.size()))) return printf("%s\n", zd_error()), 1;
            for (size_t j = 0; j < at.size(); j++) compare(at[j], 1, &got[j * size_t(dim)]);
        } else if (what < 78) {
            const int to = pick(2) ? pick(n + 1) : std::max(0, n - pick(9));
            if (talk) printf("%d: session %d (%d) cut to %d\n", k, i, n, to);
            if (zd_truncate(s, to)) return printf("%s\n", zd_error()), 1;
        } else if (what < 90 && open.size() < 4) {
            if (talk) printf("%d: session %d (%d) copied to %d\n", k, i, n, int(open.size()));
            open.push_back(zd_fork(s));
            if (!open.back()) return printf("%s\n", zd_error()), 1;
        } else if (open.size() > 1) {
            if (talk) printf("%d: session %d closed\n", k, i);
            zd_session_close(s);
            open.erase(open.begin() + i);
        }
    }
    for (zd_session* s : open) zd_session_close(s);
    zd_close(m);
    printf("%s seed %s: %d states, %d wrong\n", v[1] + std::max<long>(0, long(strlen(v[1])) - 12), v[2], checked, bad);
    return bad != 0;
}
