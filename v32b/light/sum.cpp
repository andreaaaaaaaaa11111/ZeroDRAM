// Checksums of lighter experts, to compare CPUs: sum LIBRARY
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <dlfcn.h>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
int main(int, char** v) {
    using F = int64_t (*)(int64_t, int64_t, int, float, float, const void*, int64_t, void*, int64_t);
    void* l = dlopen(v[1], RTLD_NOW);
    if (!l) return printf("%s\n", dlerror()), 1;
    const F f = F(dlsym(l, "zd_lighten"));
    struct { const char* name; int d, h, sized; } all[] = {{"../tight/v4.expert", 4096, 2048, 1}, {"../tight/deep.expert", 128, 64, 1}, {"../tight/hybrid.expert", 128, 64, 0}, {"q0.expert", 2048, 512, 0}, {"q1.expert", 2048, 512, 0}, {"q2.expert", 2048, 512, 0}};
    uint64_t sum = 14695981039346656037ull;
    double t = 0, n = 0;
    for (auto& a : all) {
        std::ifstream in(a.name, std::ios::binary);
        std::vector<char> b((std::istreambuf_iterator<char>(in)), {}), o(b.size() + (1 << 20));
        for (float step : {1.f, 1.25f, 1.5f, 1.75f, 2.f, 2.5f, 3.f, 4.f, 6.f, 8.f}) {
            const clock_t c = clock();
            const int64_t k = f(a.d, a.h, a.sized, step, .5f, b.data(), int64_t(b.size()), o.data(), int64_t(o.size()));
            t += double(clock() - c) / CLOCKS_PER_SEC, n += 3. * a.d * a.h;
            for (int64_t i = 0; i < k; i++) sum = (sum ^ uint8_t(o[size_t(i)])) * 1099511628211ull;
            if (step == 2.5f) printf("%s %lld -> %lld\n", a.name, (long long)b.size(), (long long)k);
        }
    }
    printf("%016llx, %.0f million weights per second\n", (unsigned long long)sum, n / t / 1e6);
}
