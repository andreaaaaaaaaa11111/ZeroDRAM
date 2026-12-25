// How fast does the SSD give experts, by the number of readers and the size of their requests? io FILE.part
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
int main(int, char** a) {
    const int fd = open(a[1], O_RDONLY); fcntl(fd, F_NOCACHE, 1); fcntl(fd, F_RDAHEAD, 0); Header h; pread(fd, &h, sizeof h, 0);
    std::vector<ExpertFile> all(size_t(h.layers * (h.experts + 1))), here; pread(fd, all.data(), all.size() * 16, h.expert);
    for (const ExpertFile& x : all) { uint64_t v[2]; if (pread(fd, v, 16, x.at() + x.bytes / 2 / 16 * 16) == 16 && (v[0] | v[1])) here.push_back(x); }
    std::mt19937 g(5); std::shuffle(here.begin(), here.end(), g); printf("%zu experts\n", here.size()); size_t at = 0;
    for (int turn = 0; turn < 2; turn++)
        for (auto [readers, part] : {std::pair<int, size_t>{1, 0}, {2, 0}, {3, 0}, {4, 0}, {6, 0}, {2, 4 << 20}, {4, 4 << 20}, {6, 2 << 20}, {8, 2 << 20}, {8, 1 << 20}}) {
            // Tasks: whole experts, or parts of them.
            struct Task { size_t from, bytes; }; std::vector<Task> t; size_t bytes = 0;
            for (int i = 0; i < 100; i++) { const ExpertFile& x = here[at++ % here.size()]; for (size_t k = 0; k < x.bytes; k += part ? part : x.bytes) t.push_back({size_t(x.at()) + k, std::min(part ? part : size_t(x.bytes), size_t(x.bytes) - k)}); bytes += x.bytes; }
            std::atomic<size_t> next{0}; std::vector<std::thread> crew; std::vector<uint8_t*> room; for (int i = 0; i < readers; i++) { room.push_back((uint8_t*)mmap(nullptr, 32 << 20, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0)); memset(room.back(), 1, 32 << 20); }
            const auto w = Clock::now();
            for (int i = 0; i < readers; i++) crew.emplace_back([&, i] { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0); for (size_t k; (k = next++) < t.size();) { const size_t from = t[k].from / 16384 * 16384, to = (t[k].from + t[k].bytes + 16383) / 16384 * 16384; if (pread(fd, room[size_t(i)], to - from, off_t(from)) < 0) puts("wrong"); } });
            for (auto& c : crew) c.join();
            const double s = std::chrono::duration<double>(Clock::now() - w).count();
            printf("%d readers, %4zu KB: %.2f GB/s, %.2f ms per expert\n", readers, part >> 10, bytes / s / 1e9, 1e3 * s / 100); fflush(stdout);
            for (auto r : room) munmap(r, 32 << 20);
        }
}
