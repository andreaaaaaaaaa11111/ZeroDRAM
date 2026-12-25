// frag FILE.part COUNT COPY   How many pieces on the disk has an expert, and how fast are COUNT random ones read, from FILE and from a copy in one piece?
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
int main(int n, char** a) {
    const int fd = open(a[1], O_RDONLY); Header h; pread(fd, &h, sizeof h, 0); const int count = atoi(a[2]);
    std::vector<ExpertFile> all(size_t(h.layers * (h.experts + 1))), here; pread(fd, all.data(), all.size() * 16, h.expert);
    std::mt19937 g(unsigned(time(nullptr))); std::shuffle(all.begin(), all.end(), g);
    double pieces = 0, longest = 0; std::vector<Task> t;
    for (const ExpertFile& x : all) {
        uint64_t v[2]; if (int(t.size()) == count) break; if (pread(fd, v, 16, x.at() + x.bytes / 2 / 16 * 16) != 16 || !(v[0] | v[1])) continue;
        const off_t from = x.at() / 16384 * 16384, to = (x.at() + off_t(x.bytes) + 16383) / 16384 * 16384; off_t most = 0, last = -1;
        for (off_t p = from; p < to;) { log2phys q{}; q.l2p_contigbytes = to - p; q.l2p_devoffset = p; if (fcntl(fd, F_LOG2PHYS_EXT, &q) || q.l2p_contigbytes <= 0) { perror("log2phys"); return 1; } if (q.l2p_devoffset != last) pieces++; most = std::max(most, off_t(q.l2p_contigbytes)); last = q.l2p_devoffset + q.l2p_contigbytes; p += q.l2p_contigbytes; }
        longest += double(most); t.push_back({from, size_t(to - from)});
    }
    printf("%zu experts of %.1f MB: %.1f pieces each, the longest one %.2f MB\n", t.size(), double(t[0].bytes) / 1e6, pieces / double(t.size()), longest / double(t.size()) / 1e6); if (n < 4) return 0;
    const int out = open(a[3], O_RDWR | O_CREAT | O_TRUNC, 0644); fcntl(out, F_NOCACHE, 1); std::vector<Task> u; off_t at = 0; std::vector<uint8_t> b(32 << 20); fcntl(fd, F_NOCACHE, 1);
    size_t need = 0; for (auto& x : t) need += x.bytes; fstore_t f{F_ALLOCATECONTIG | F_ALLOCATEALL, F_PEOFPOSMODE, 0, off_t(need), 0}; printf("one piece reserved: %s\n", fcntl(out, F_PREALLOCATE, &f) ? "no" : "yes"); ftruncate(out, off_t(need));
    for (auto& x : t) { pread(fd, b.data(), x.bytes, x.from); pwrite(out, b.data(), x.bytes, at); u.push_back({at, x.bytes}); at += off_t(x.bytes); }
    fsync(out); fcntl(out, F_NOCACHE, 1); pieces = 0; for (auto& x : u) { off_t last = -1; for (off_t p = x.from; p < x.from + off_t(x.bytes);) { log2phys q{}; q.l2p_contigbytes = x.from + off_t(x.bytes) - p; q.l2p_devoffset = p; if (fcntl(out, F_LOG2PHYS_EXT, &q)) break; if (q.l2p_devoffset != last) pieces++; last = q.l2p_devoffset + q.l2p_contigbytes; p += q.l2p_contigbytes; } }
    std::shuffle(u.begin(), u.end(), g); printf("the copy: %.1f pieces each\n", pieces / double(u.size())); msync(nullptr, 0, 0); std::this_thread::sleep_for(std::chrono::seconds(2));
    for (int i = 0; i < 2; i++) for (int r : {1, 2, 4}) { const double x = run(fd, t, r), y = run(out, u, r); printf("%d readers: file %.2f GB/s, copy in one piece %.2f GB/s\n", r, x, y); fflush(stdout); }
    close(out); if (!getenv("KEEP")) unlink(a[3]);
}
