// states FILE...: checksums of the states and scores of random tokens, computed in many ways.
#include "zerodram.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
static uint64_t hash(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    for (size_t i = 0; i < n; i++) h = (h ^ static_cast<const unsigned char*>(p)[i]) * 1099511628211ull;
    return h;
}
#define NEED(x) if (!(x)) { std::printf("%s: %s\n", #x, zd_error()); return 1; }
int main(int n, char** a) {
    for (int f = 1; f < n; f++) {
        uint64_t first[4] = {};
        int ways = 0;
        for (int flags : {0, 1, 2})
            for (int threads : {1, 3})
                for (int64_t memory : {0, 1})
                    for (int split : {150, 1, 7, 33}) {
                        if (split == 1 && (threads == 1 || flags)) continue;
                        zd_model* m = zd_open(a[f], threads, flags, memory);
                        NEED(m);
                        int64_t info[13];
                        zd_info(m, info);
                        const int dim = 0;
                        (void)dim;
                        int D = 0, V = 0;
                        for (int i = 0; i < 13; i++) (void)info[i];
                        D = int(info[1]), V = int(info[0]);
                        static bool told;
                        if (!told) {
                            told = true;
                            std::printf("%s; info:", zd_tier(m));
                            for (auto x : info) std::printf(" %lld", (long long)x);
                            std::printf("\n");
                        }
                        D = std::atoi(std::getenv("DIM") ? std::getenv("DIM") : "192");
                        V = 1024;
                        std::vector<int64_t> ids(150);
                        uint32_t x = 7;
                        for (auto& t : ids) t = (x = x * 1664525 + 1013904223) >> 16 & (V - 1);
                        std::vector<float> h(150 * size_t(D)), s(3 * size_t(V));
                        zd_session* t = zd_session_open(m, 200);
                        NEED(t);
                        for (int i = 0; i < 150; i += split) NEED(!zd_append(t, &ids[size_t(i)], split < 150 - i ? split : 150 - i, 0, &h[size_t(i) * size_t(D)], nullptr));
                        NEED(!zd_scores(m, &h[147 * size_t(D)], 3, s.data()));
                        const uint64_t v = hash(s.data(), s.size() * 4, hash(h.data(), h.size() * 4));
                        uint64_t& w = first[split == 150 ? 0 : split == 1 ? 1 : split == 7 ? 2 : 3];
                        if (!w) w = v;
                        ways++;
                        if (v != w) std::printf("OTHER: flags %d threads %d memory %lld split %d: %016llx\n", flags, threads, (long long)memory, split, (unsigned long long)v);
                        zd_session_close(t);
                        zd_close(m);
                    }
        std::printf("%d ways %016llx %016llx %016llx %016llx\n", ways, (unsigned long long)first[0], (unsigned long long)first[1], (unsigned long long)first[2], (unsigned long long)first[3]);
    }
}
