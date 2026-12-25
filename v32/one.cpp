// Reads FILE from byte FROM in pieces of 10 MB in a random order: one FILE FROM_GB SIZE_GB READERS
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>
int main(int, char** a) {
    const int fd = open(a[1], O_RDONLY); fcntl(fd, F_NOCACHE, 1); const size_t from = size_t(atof(a[2]) * 1e9) / 16384 * 16384, all = size_t(atof(a[3]) * 1e9), step = 640 * 16384; const int readers = atoi(a[4]);
    std::vector<size_t> t; for (size_t i = 0; i + step <= all; i += step) t.push_back(from + i);
    std::mt19937 g(unsigned(time(nullptr))); std::shuffle(t.begin(), t.end(), g); if (t.size() > 250) t.resize(250);
    std::atomic<size_t> next{0}; std::vector<std::thread> crew; const auto w = std::chrono::steady_clock::now();
    for (int i = 0; i < readers; i++) crew.emplace_back([&] { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0); auto* p = (uint8_t*)mmap(nullptr, step, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0); memset(p, 1, step); for (size_t k; (k = next++) < t.size();) if (pread(fd, p, step, off_t(t[k])) != ssize_t(step)) puts("wrong"); });
    for (auto& c : crew) c.join();
    printf("%d readers: %.2f GB/s\n", readers, double(t.size() * step) / 1e9 / std::chrono::duration<double>(std::chrono::steady_clock::now() - w).count());
}
