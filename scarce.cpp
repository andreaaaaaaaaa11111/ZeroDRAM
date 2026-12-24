// scarce FILE PIECES [HOLD_GB]: ways to bring pieces of 1.2 MB into the page cache while other programs read files too.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <random>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <thread>
#include <unistd.h>
#include <vector>
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); }
static double freed() { unsigned x = 0; size_t n = sizeof x; sysctlbyname("vm.page_free_count", &x, &n, nullptr, 0); return x * 16384. / 1e9; }
int main(int c, char** v) {
    const int raw = open(v[1], O_RDONLY), fd = open(v[1], O_RDONLY);
    fcntl(raw, F_NOCACHE, 1);
    struct stat st; fstat(fd, &st);
    const size_t P = 16384, size = P * 73, n = size_t(atoi(v[2]));
    uint8_t* p = (uint8_t*)mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
    uint8_t* room = (uint8_t*)mmap(nullptr, size * 8, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    memset(room, 1, size * 8);
    std::mt19937_64 g(std::random_device{}());
    volatile uint8_t sink = 0;
    const auto touch = [&](size_t o) { for (size_t i = 0; i < size; i += P) sink = sink + p[o + i]; };
    const auto count = [&](size_t o) { char in[80]; mincore(p + o, size, in); int k = 0; for (size_t i = 0; i < size / P; i++) k += in[i] & 1; return k; };
    const auto advise = [&](size_t o) { radvisory a{off_t(o), int(size)}; fcntl(raw, F_RDADVISE, &a); };
    // The first HOLD_GB of the file stay in use, like the experts in memory.
    const size_t hold = c > 3 ? size_t(atof(v[3]) * 1e9) / P * P : 0;
    const auto run = [&](const char* name, std::function<int(size_t, int)> load) {
        std::vector<size_t> mine;
        for (size_t i = 0; i < n; i++) mine.push_back((hold / P + g() % ((size_t(st.st_size) - hold) / P - 100)) * P);
        for (size_t o : mine) msync(p + o, size, MS_INVALIDATE);
        std::vector<int> there(2);
        const double before = freed();
        auto t = Clock::now();
        std::vector<std::thread> w;
        for (int j = 0; j < 2; j++) w.emplace_back([&, j] { for (size_t i = size_t(j); i < n; i += 2) there[size_t(j)] += load(mine[i], j); });
        for (auto& x : w) x.join();
        const double all = ms(t);
        int left = 0; for (size_t o : mine) left += count(o);
        printf("%-26s %.2f GB/s | pages on their way after the request %4.1f %% | still there at the end %5.1f %% | free %.2f GB\n", name, double(n * size) / 1e6 / all,
               100. * (there[0] + there[1]) / double(n * size / P), 100. * left / double(n * size / P), before);
        fflush(stdout);
    };
    std::atomic<bool> stop{false};
    std::atomic<int> lost{0}, looks{0};
    std::thread keeper([&] {
        uint8_t s = 0;
        for (size_t i = 0; i < hold; i += size) advise(i);
        if (c > 4 && hold) {
            const auto t = Clock::now();
            if (mlock(p, hold)) perror("mlock");
            printf("held for good after %.0f ms\n", ms(t));
        }
        while (!stop && hold) {
            int k = 0;
            std::vector<char> in(hold / P);
            mincore(p, hold, in.data());
            for (char x : in) k += !(x & 1);
            lost = k;
            for (size_t i = 0; i < hold; i += P) s = uint8_t(s + p[i]);
            looks++;
            usleep(100000);
        }
        sink = s;
    });
    while (hold && looks < 3) usleep(50000);
    if (hold) printf("holding %.1f GB, of which %.3f were gone at the last look\n", double(hold) / 1e9, lost * P / 1e9);
    for (int round = 0; round < 2; round++) {
        run("uncached into own memory", [&](size_t o, int j) { return pread(raw, room + size_t(j) * size, size, off_t(o)) > 0 ? 0 : 0; });
        run("advice, touch", [&](size_t o, int) { advise(o); const int k = count(o); touch(o); return k; });
        run("willneed, touch", [&](size_t o, int) { madvise(p + o, size, MADV_WILLNEED); const int k = count(o); touch(o); return k; });
        run("read through the cache", [&](size_t o, int j) { if (pread(fd, room + size_t(j) * size, size, off_t(o)) < 0) abort(); const int k = count(o); touch(o); return k; });
        run("advice, mlock", [&](size_t o, int) { advise(o); const int k = count(o); if (mlock(p + o, size)) perror("mlock"); return k; });
        munlock(p + hold, size_t(st.st_size) - hold);
        run("advice, else read", [&](size_t o, int j) { advise(o); const int k = count(o); if (k < 73 && pread(fd, room + size_t(j) * size, size, off_t(o)) < 0) abort(); touch(o); return k; });
        if (hold) printf("gone at the last look: %.3f GB\n", lost * P / 1e9);
        std::vector<size_t> some;
        for (int i = 0; i < 100; i++) some.push_back((hold / P + g() % ((size_t(st.st_size) - hold) / P - 100)) * P);
        for (size_t o : some) advise(o);
        for (size_t o : some) touch(o);
        double lock = 0, unlock = 0, drop = 0, look = 0;
        auto t = Clock::now(); for (size_t o : some) count(o); look = ms(t);
        t = Clock::now(); for (size_t o : some) mlock(p + o, size); lock = ms(t);
        t = Clock::now(); for (size_t o : some) munlock(p + o, size); unlock = ms(t);
        t = Clock::now(); for (size_t o : some) msync(p + o, size, MS_INVALIDATE); drop = ms(t);
        printf("a piece: mincore %.1f us, mlock of pages in memory %.1f, munlock %.1f, msync %.1f\n", look * 10, lock * 10, unlock * 10, drop * 10);
    }
    stop = true;
    keeper.join();
}
