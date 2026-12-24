// step MODEL THREADS FLAGS MEMORY TEXT.i32 PROMPT STEPS: one token at a time after a long text, with the tokens of a real text.
// Prints the time of the prompt, the median and the fastest pass, and a digest of all results.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include "zerodram.h"
int main(int c, char** v) {
    if (c < 8) return 2;
    const auto now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    std::ifstream f(v[5], std::ios::binary);
    std::vector<char> raw((std::istreambuf_iterator<char>(f)), {});
    const int32_t* t = reinterpret_cast<const int32_t*>(raw.data());
    const int prompt = atoi(v[6]), steps = atoi(v[7]);
    if (raw.size() / 4 < size_t(prompt + steps)) return fprintf(stderr, "the text is too short\n"), 2;
    zd_model* m = zd_open(v[1], atoi(v[2]), atoi(v[3]), atoll(v[4]));
    if (!m) return fprintf(stderr, "%s\n", zd_error()), 1;
    int64_t info[13];
    zd_info(m, info);
    const std::vector<int64_t> ids(t, t + prompt + steps);
    zd_session* s = zd_session_open(m, prompt + steps);
    std::vector<float> h(static_cast<size_t>(info[1]));
    uint64_t d = 1469598103934665603u;
    const auto eat = [&] {
        for (float x : h) {
            uint32_t b;
            __builtin_memcpy(&b, &x, 4);
            d = (d ^ b) * 1099511628211u;
        }
    };
    double a = now();
    if (!s || zd_append(s, ids.data(), prompt, 0, h.data(), nullptr)) return fprintf(stderr, "%s\n", zd_error()), 1;
    eat();
    printf("prompt %.3f ms per token\n", (now() - a) / prompt);
    fflush(stdout);
    // More arguments: settings NAME=VALUE,NAME=VALUE for builds that ask the environment. All are measured in turns.
    const int kinds = c - 8, rounds = 3;
    std::vector<std::vector<double>> times(size_t(std::max(1, kinds)));
    for (int round = 0; round < (kinds > 0 ? rounds : 1); round++)
        for (int q = 0; q < std::max(1, kinds); q++) {
            if (kinds > 0) {
                std::string all = v[8 + q];
                for (size_t at = 0; at < all.size();) {
                    const size_t e = std::min(all.find(',', at), all.size()), m = all.find('=', at);
                    setenv(all.substr(at, m - at).c_str(), all.substr(m + 1, e - m - 1).c_str(), 1);
                    at = e + 1;
                }
                zd_truncate(s, prompt);
                d = 1469598103934665603u;
            }
            for (int k = 0; k < steps; k++) {
                a = now();
                if (zd_append(s, ids.data() + prompt + k, 1, 0, h.data(), nullptr)) return fprintf(stderr, "%s\n", zd_error()), 1;
                if (kinds > 0 ? round && k > 4 : k > steps / 3) times[size_t(q)].push_back(now() - a);
                eat();
            }
            if (kinds > 0 && round < rounds - 1) continue;
            auto& late = times[size_t(q)];
            std::sort(late.begin(), late.end());
            printf("%s a pass: median %.2f, best tenth %.2f, worst tenth %.2f ms, digest %016llx\n", kinds > 0 ? v[8 + q] : "", late[late.size() / 2],
                   late[late.size() / 10], late[late.size() * 9 / 10], static_cast<unsigned long long>(d));
        }
}
