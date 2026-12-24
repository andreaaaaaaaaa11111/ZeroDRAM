// Reads long texts: how long a prompt of so many tokens takes, and a digest of what comes out.
// usage: long MODEL THREADS FLAGS MEMORY TEXT.i32 COUNT [ROUNDS]
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "zerodram.h"

int main(int c, char** v) {
    if (c < 7) return printf("usage: long MODEL THREADS FLAGS MEMORY TEXT.i32 COUNT [ROUNDS]\n"), 2;
    zd_model* m = zd_open(v[1], atoi(v[2]), atoi(v[3]), atoll(v[4]));
    if (!m) return printf("%s\n", zd_error()), 1;
    int64_t info[13];
    zd_info(m, info);
    std::vector<int32_t> raw(size_t(atoi(v[6])));
    FILE* f = fopen(v[5], "rb");
    if (!f || fread(raw.data(), 4, raw.size(), f) != raw.size()) return printf("cannot read %s\n", v[5]), 1;
    fclose(f);
    const std::vector<int64_t> ids(raw.begin(), raw.end());
    std::vector<float> h(static_cast<size_t>(info[1]));
    for (int i = 0; i < (c > 7 ? atoi(v[7]) : 1); i++) {
        zd_session* s = zd_session_open(m, int64_t(ids.size()));
        const auto t = std::chrono::steady_clock::now();
        if (zd_append(s, ids.data(), int64_t(ids.size()), 0, h.data(), nullptr)) return printf("%s\n", zd_error()), 1;
        const double d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        uint64_t sum = 14695981039346656037ull;
        for (size_t k = 0; k < h.size() * 4; k++) sum = (sum ^ reinterpret_cast<uint8_t*>(h.data())[k]) * 1099511628211ull;
        printf("%zu tokens in %.2f s, %.3f ms per token, %.0f per second, digest %016llx\n", ids.size(), d / 1e3, d / double(ids.size()),
               1e3 * double(ids.size()) / d, (unsigned long long)sum);
        fflush(stdout);
        zd_session_close(s);
    }
    zd_close(m);
}
