// Time of a prompt and of single tokens: speed FILE [threads] [flags] [memory] [prompt] [tokens] [together]
#include "zerodram.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int c, char** v) {
    const auto arg = [&](int i, long long d) { return c > i ? atoll(v[i]) : d; };
    const auto now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    zd_model* m = zd_open(v[1], int(arg(2, 4)), int(arg(3, 0)), arg(4, 0));
    if (!m) return printf("%s\n", zd_error()), 1;
    int64_t info[13];
    zd_info(m, info);
    const int vocab = int(info[5]), prompt = int(arg(5, 600)), count = int(arg(6, 100)), together = int(arg(7, 1));
    uint64_t r = 5;
    std::vector<int64_t> ids(size_t(prompt + count * together));
    for (auto& i : ids) i = int64_t(((r = r * 6364136223846793005ull + 1442695040888963407ull) >> 33) % uint64_t(vocab));
    std::vector<float> h(size_t(info[1] * together));
    for (int round = 0; round < 2; round++) {
        zd_session* s = zd_session_open(m, prompt + count * together);
        double t = now();
        if (zd_append(s, ids.data(), prompt, 0, h.data(), nullptr)) return printf("%s\n", zd_error()), 1;
        const double first = (now() - t) / prompt;
        std::vector<double> each;
        for (int i = 0; i < count; i++) {
            std::vector<zd_lane> lane;
            for (int j = 0; j < together; j++) lane.push_back({s, ids[size_t(prompt + i * together + j)], &h[size_t(j * info[1])]});
            t = now();
            if (zd_run(lane.data(), together)) return printf("%s\n", zd_error()), 1;
            each.push_back(now() - t);
        }
        std::sort(each.begin(), each.end());
        printf("prompt %.3f ms per token, a pass with %d: median %.3f, fastest %.3f ms\n", first, together, each[each.size() / 2], each[0]);
        zd_session_close(s);
    }
    zd_close(m);
}
