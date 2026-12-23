// The HTTP server, and what the program says about its memory.
#pragma once
#include "scheduler.hpp"

namespace zd {
struct Site {
    std::string host = "127.0.0.1", key, name;
    int port = 8080, connections = 64;
    Options defaults;
};

// Returns after stop. Throws if the address is not free.
void serve(zd_model*, Scheduler&, const Site&, const std::atomic<bool>& stop);
std::string report(zd_model*, Scheduler&); // JSON: memory and work so far
// Memory of this process in bytes without the pages of files, now and at most so far. -1: unknown. Linux gives the second
// number only together with these pages, so it is unknown while a weight file is used in place.
int64_t footprint();
int64_t footprint_peak(const zd_model*);
} // namespace zd
