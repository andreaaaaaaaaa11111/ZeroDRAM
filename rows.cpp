// rows MODEL THREADS FLAGS MEMORY TEXT.i32 PROMPT ROUNDS [AGAIN]: the time of passes with 1, 2, 3, 4, 6, 8, 12, 16 tokens of one conversation.
// AGAIN: every pass so many times, and the fastest counts: all experts are in memory then. Not for kinds 3 and 4.
#include "zerodram.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
int main(int c, char** v) {
    if (c < 8) return 2;
    zd_model* m = zd_open(v[1], atoi(v[2]), atoi(v[3]), size_t(atof(v[4])));
    if (!m) return printf("%s\n", zd_error()), 1;
    int64_t o[13]; zd_info(m, o);
    std::ifstream f(v[5], std::ios::binary); std::vector<int32_t> t(16384); f.read((char*)t.data(), 65536);
    std::vector<int64_t> ids(t.begin(), t.end());
    const int prompt = atoi(v[6]), rounds = atoi(v[7]), again = c > 8 ? atoi(v[8]) : 1;
    const std::vector<int> sizes{1, 2, 3, 4, 6, 8, 12, 16};
    zd_session* s = zd_session_open(m, 16000);
    std::vector<float> h(size_t(o[1]) * 2048);
    int at = 0;
    for (int n; at < prompt; at += n) { n = std::min(512, prompt - at); if (zd_append(s, &ids[at], n, 0, h.data(), nullptr)) return printf("%s\n", zd_error()), 1; }
    std::vector<std::vector<double>> ms(sizes.size());
    for (int r = 0; r < rounds; r++) for (size_t k = 0; k < sizes.size(); k++) {
        const size_t i = r & 1 ? sizes.size() - 1 - k : k;
        const int n = sizes[i];
        if (at + n > 16000) break;
        double best = 1e9;
        for (int k = 0; k < again; k++) {
            if (k && zd_truncate(s, at)) return printf("%s\n", zd_error()), 1;
            const auto a = std::chrono::steady_clock::now();
            if (zd_append(s, &ids[at], n, 0, h.data(), nullptr)) return printf("%s\n", zd_error()), 1;
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
        }
        ms[i].push_back(best);
        at += n;
    }
    for (size_t i = 0; i < sizes.size(); i++) if (!ms[i].empty()) {
        std::sort(ms[i].begin(), ms[i].end());
        const double x = ms[i][ms[i].size() / 2];
        printf("%2d tokens: %7.2f ms a pass, %6.2f a token\n", sizes[i], x, x / sizes[i]);
    }
    zd_session_close(s); zd_close(m);
}
