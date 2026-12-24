// level SECONDS: the word of the system about its memory, whenever it changes, and once per second.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sys/sysctl.h>
#include <unistd.h>
template <class T = unsigned> static T get(const char* s) { T x = 0; size_t n = sizeof x; sysctlbyname(s, &x, &n, nullptr, 0); return x; }
int main(int, char** v) {
    const auto t = std::chrono::steady_clock::now();
    int old = -1; double last = -1;
    for (;;) {
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        if (s > atof(v[1])) return 0;
        const int l = get<int>("kern.memorystatus_vm_pressure_level");
        if (l != old || s - last > 1) {
            printf("%6.2f s level %d, free %.2f, files %.2f, wired %.2f, packed programs %.2f in %.2f GB, percent free %d\n", s, l, get("vm.page_free_count") * 16384. / 1e9, get("vm.page_pageable_external_count") * 16384. / 1e9,
                   get("vm.page_wire_count") * 16384. / 1e9, double(get<unsigned long long>("vm.compressor_bytes_used")) / 1e9, double(get<unsigned long long>("vm.compressor_compressed_bytes")) / 1e9, get<int>("kern.memorystatus_level"));
            old = l; last = s;
        }
        usleep(20000);
    }
}
