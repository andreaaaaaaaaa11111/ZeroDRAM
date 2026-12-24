// cached FILE PIECES: loads pieces of 1.2 MB at random places in several ways, and measures what everything costs.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <random>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); }
int main(int c, char** v) {
    const int raw = open(v[1], O_RDONLY), fd = open(v[1], O_RDONLY);
    fcntl(raw, F_NOCACHE, 1);
    struct stat st; fstat(fd, &st);
    const size_t size = 16384 * 73, n = size_t(atoi(v[2]));
    uint8_t* p = (uint8_t*)mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
    std::vector<size_t> at; std::mt19937_64 g(std::random_device{}());
    for (size_t i = 0; i < n * 8; i++) at.push_back(g() % (size_t(st.st_size) / 16384 - 100) * 16384);
    uint8_t* room = (uint8_t*)mmap(nullptr, size * 8, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    memset(room, 1, size * 8);
    std::vector<char> in(100);
    const auto resident = [&](size_t o) { mincore(p + o, size, in.data()); int k = 0; for (size_t i = 0; i < size / 16384; i++) k += in[i] & 1; return k; };
    const auto drop = [&](size_t o) { return msync(p + o, size, MS_INVALIDATE); };
    volatile uint8_t sink = 0;
    const auto touch = [&](size_t o) { for (size_t i = 0; i < size; i += 16384) sink = sink + p[o + i]; };
    size_t k = 0;
    const auto run = [&](const char* name, int threads, std::function<void(size_t, int)> load, bool look) {
        std::vector<size_t> mine(at.begin() + long(k), at.begin() + long(k + n)); k += n;
        for (size_t o : mine) drop(o);
        int before = 0; for (size_t o : mine) before += resident(o);
        auto t = Clock::now();
        std::vector<std::thread> w;
        for (int j = 0; j < threads; j++) w.emplace_back([&, j] { for (size_t i = size_t(j); i < n; i += size_t(threads)) load(mine[i], j); });
        for (auto& x : w) x.join();
        const double load_ms = ms(t);
        int after = 0; t = Clock::now(); for (size_t o : mine) after += resident(o); const double core = ms(t);
        double first = 0, second = 0, gone = 0; int left = 0;
        if (look) {
            t = Clock::now(); for (size_t o : mine) touch(o); first = ms(t);
            t = Clock::now(); for (size_t o : mine) touch(o); second = ms(t);
            t = Clock::now(); for (size_t o : mine) drop(o); gone = ms(t);
            for (size_t o : mine) left += resident(o);
        }
        printf("%-34s %.2f GB/s | resident before %d, after %d of %zu pages | each: mincore %.1f us, first touch %.1f us, again %.1f us, drop %.1f us, left %d\n", name, double(n * size) / 1e6 / load_ms, before, after, n * size / 16384,
               core * 1e3 / double(n), first * 1e3 / double(n), second * 1e3 / double(n), gone * 1e3 / double(n), left);
    };
    run("F_RDADVISE of an uncached descriptor", 2, [&](size_t o, int) { radvisory a{off_t(o), int(size)}; fcntl(raw, F_RDADVISE, &a); touch(o); }, true);
    {
        for (size_t i = 0; i < n; i++) { radvisory a{off_t(at[i]), int(size)}; fcntl(raw, F_RDADVISE, &a); touch(at[i]); }
        auto t = Clock::now(); int k1 = 0;
        for (size_t i = 0; i < n; i++) { mincore(p + at[i], 16384, in.data()); k1 += in[0] & 1; }
        printf("mincore of one page %.2f us, there %d of %zu\n", ms(t) * 1e3 / double(n), k1, n);
        t = Clock::now();
        for (size_t i = 0; i < n; i++) { char three[3]; mincore(p + at[i] + 36 * 16384, 3 * 16384, three); }
        printf("mincore of three pages %.2f us\n", ms(t) * 1e3 / double(n));
        std::vector<std::thread> w; t = Clock::now();
        for (int j = 0; j < 4; j++) w.emplace_back([&, j] { for (size_t i = size_t(j); i < n; i += 4) drop(at[i]); });
        for (auto& x : w) x.join();
        printf("drop with 4 threads %.2f us each\n", ms(t) * 1e3 / double(n));
    }
}
