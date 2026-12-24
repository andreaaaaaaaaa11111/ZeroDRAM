// eat GB SECONDS: a program that needs memory. It fills it with random numbers and touches it again and again.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <unistd.h>
static int level() { int x = 0; size_t n = sizeof x; sysctlbyname("kern.memorystatus_vm_pressure_level", &x, &n, nullptr, 0); return x; }
int main(int, char** v) {
    const size_t n = size_t(atof(v[1]) * 1e9) / 8;
    uint64_t* p = (uint64_t*)mmap(nullptr, n * 8, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    const auto t = std::chrono::steady_clock::now();
    const auto s = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); };
    uint64_t x = 88172645463325252ull;
    for (size_t i = 0; i < n; i++) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; p[i] = x; }
    printf("filled after %.1f s, level %d\n", s(), level());
    double last = s();
    while (s() < atof(v[2])) {
        for (size_t i = 0; i < n; i += 2048) p[i]++;
        const double now = s();
        printf("%.1f s: touched all in %.2f s, level %d\n", now, now - last, level());
        fflush(stdout);
        last = now;
        usleep(700000);
    }
}
