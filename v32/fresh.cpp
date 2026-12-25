// fresh NEW.part OLD.part   Both are clones of a download. Speed of the experts that only NEW has, and of those that both have, by the time of their arrival as far as OLD tells.
#include "../../big/hy/src/model.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <random>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
using namespace zd; using Clock = std::chrono::steady_clock;
struct Task { off_t from; size_t bytes; };
static double run(int fd, const std::vector<Task>& t, int readers) {
    std::atomic<size_t> next{0}; std::vector<std::thread> crew; size_t bytes = 0; for (auto& x : t) bytes += x.bytes; const auto w = Clock::now();
    for (int i = 0; i < readers; i++) crew.emplace_back([&] { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0); auto* p = (uint8_t*)mmap(nullptr, 32 << 20, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0); memset(p, 1, 32 << 20);
        for (size_t k; (k = next++) < t.size();) if (pread(fd, p, t[k].bytes, t[k].from) != ssize_t(t[k].bytes)) puts("wrong"); munmap(p, 32 << 20); });
    for (auto& c : crew) c.join(); return double(bytes) / 1e9 / std::chrono::duration<double>(Clock::now() - w).count();
}
int main(int, char** a) {
    const int fd = open(a[1], O_RDONLY), old = open(a[2], O_RDONLY); fcntl(fd, F_NOCACHE, 1); fcntl(old, F_NOCACHE, 1); Header h; pread(fd, &h, sizeof h, 0);
    std::vector<ExpertFile> all(size_t(h.layers * (h.experts + 1))); pread(fd, all.data(), all.size() * 16, h.expert);
    std::mt19937 g(unsigned(time(nullptr))); std::shuffle(all.begin(), all.end(), g); std::vector<Task> fresh, aged;
    for (const ExpertFile& x : all) { const auto has = [&](int f) { uint64_t v[2]; return pread(f, v, 16, x.at() + x.bytes / 2 / 16 * 16) == 16 && (v[0] | v[1]); };
        const off_t from = x.at() / 16384 * 16384, to = (x.at() + off_t(x.bytes) + 16383) / 16384 * 16384;
        if (has(old)) { if (aged.size() < 150) aged.push_back({from, size_t(to - from)}); } else if (has(fd) && fresh.size() < 150) fresh.push_back({from, size_t(to - from)}); }
    printf("%zu fresh, %zu older\n", fresh.size(), aged.size());
    for (int i = 0; i < 2; i++) { const double x = run(fd, fresh, 2), y = run(fd, aged, 2); printf("fresh %.2f GB/s, older %.2f GB/s\n", x, y); fflush(stdout); }
}
