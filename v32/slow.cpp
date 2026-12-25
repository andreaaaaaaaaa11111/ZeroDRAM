// slow OUT PIECE_KB NOCACHE MB RATE_MB_S: writes parts of 10 MB, four at the same time as a download does, in pieces of PIECE_KB, not faster than RATE
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <random>
#include <thread>
#include <unistd.h>
#include <vector>
int main(int, char** a) {
    const int fd = open(a[1], O_RDWR | O_CREAT | O_TRUNC, 0644); const size_t piece = size_t(atoi(a[2])) << 10, part = 10 << 20, all = size_t(atoi(a[4])) << 20; const double rate = atof(a[5]) * 1e6;
    if (atoi(a[3])) fcntl(fd, F_NOCACHE, 1);
    ftruncate(fd, off_t(all)); std::vector<size_t> order; for (size_t i = 0; i < all / part; i++) order.push_back(i);
    std::mt19937 g(3); std::shuffle(order.begin(), order.end(), g); std::vector<char> b(part); for (auto& c : b) c = char(g());
    const auto t0 = std::chrono::steady_clock::now(); size_t done = 0;
    for (size_t k = 0; k < order.size(); k += 4) for (size_t at = 0; at < part; at += piece) for (size_t j = k; j < std::min(k + 4, order.size()); j++) {
        pwrite(fd, b.data() + at, std::min(piece, part - at), off_t(order[j] * part + at)); done += piece;
        const double wait = double(done) / rate - std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); if (wait > .002) std::this_thread::sleep_for(std::chrono::duration<double>(wait));
    }
    fsync(fd);
}
