// Digest of the states and scores of some appends: bits FILE [threads] [flags] [memory] [gpu] [gpu memory]
#include "zerodram.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>
int main(int c, char** v) {
    const int threads = c > 2 ? atoi(v[2]) : 4, flags = c > 3 ? atoi(v[3]) : 0;
    const long long memory = c > 4 ? atoll(v[4]) : 0;
    const int gpu = c > 5 ? atoi(v[5]) : -1;
    const auto t0 = std::chrono::steady_clock::now();
    zd_model* m = zd_open_gpu(v[1], threads, flags, memory, gpu, c > 6 ? atoll(v[6]) : 0);
    if (!m) { printf("%s\n", zd_error()); return 1; }
    const double opening = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    int64_t info[13];
    zd_info(m, info);
    const int dim = int(info[1]), vocab = int(info[5]);
    std::vector<float> x(dim);
    uint64_t h = 1469598103934665603ull, s = 7;
    const auto add = [&](const void* p, size_t n) { for (size_t i = 0; i < n; i++) h = (h ^ ((const uint8_t*)p)[i]) * 1099511628211ull; };
    double ms = 0;
    int tokens = 0;
    for (int round = 0; round < 2; round++) {
        zd_session* t = zd_session_open(m, int(info[6] < 700 ? info[6] : 700));
        for (int n : {1, 3, 40, 1, 2, 70, 1, 90, 7, 1, 1}) {
            std::vector<int64_t> ids(n);
            for (auto& i : ids) { s = s * 6364136223846793005ull + 1442695040888963407ull; i = int64_t((s >> 33) % uint64_t(vocab)); }
            const auto a = std::chrono::steady_clock::now();
            if (zd_append(t, ids.data(), n, 0, x.data(), nullptr)) { printf("%s\n", zd_error()); return 1; }
            ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
            tokens += n;
            add(x.data(), dim * 4);
            uint32_t best[4]; float score[4];
            if (zd_select(m, x.data(), 1, 4, 1, best, score)) { printf("%s\n", zd_error()); return 1; }
            add(best, 16);
            add(score, 16);
        }
        zd_session_close(t);
    }
    int64_t st[12];
    zd_stats(m, st);
    printf("%016llx %s: %d tokens in %.0f ms, %s, open %.0f ms, gpu %.0f MB, experts copied %lld\n", (unsigned long long)h, v[1], tokens, ms,
           zd_tier(m), opening, double(st[10]) / 1e6, (long long)st[11]);
    zd_close(m);
}
