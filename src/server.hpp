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
int64_t footprint(bool peak = false);      // memory of this process in bytes, without the pages of files. -1: unknown
} // namespace zd
