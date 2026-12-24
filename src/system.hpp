// What the system says about memory.
#pragma once
#include <cstdint>

namespace zd {
// Memory of this process in bytes, and the most until now. On Linux the second one also counts pages of files. -1: unknown.
int64_t footprint();
int64_t footprint_peak();
// How much the system has taken away from this process because it needs memory: pages that it has packed or moved to the
// disk. On a Mac the sum of all times, elsewhere what is there now.
int64_t displaced();
// Is there nearly no memory left that a program could get? On a Mac: does the system want some back?
bool exhausted();
// Free memory on a Mac, without the last eighth of what the computer has: nobody misses it. Elsewhere 0.
int64_t unused();
} // namespace zd
