// walk MODEL THREADS FLAGS MEMORY TEXT.i32 PROMPT WARM STEPS [AGAIN]: single tokens of a text, one after the other, so that experts
// have to be read. The first WARM ones do not count. Prints the time of a token, and what the disk had to give for it.
#include "zerodram.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static int64_t number(const char* name) { uint64_t v = 0; size_t n = sizeof v; return sysctlbyname(name, &v, &n, nullptr, 0) ? -1 : int64_t(v); }
// With TELL: every so many seconds the state of the memory.
static void tell(const char* what = "") {
    static const char* e = getenv("TELL");
    static const double born = now(), step = e ? atof(e) : 0;
    static double last = 0;
    if (!e || (!*what && now() - last < step)) return;
    last = now();
    task_vm_info_data_t t{}; mach_msg_type_number_t k = TASK_VM_INFO_COUNT;
    task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&t), &k);
    const double page = 16384 / 1e9;
    printf("   %5.1f s %s: process %.2f GB, of it packed %.2f, packed so far %.2f; free %.2f, files %.2f (kept %.2f)\n", now() - born, what, double(t.phys_footprint) / 1e9, double(t.compressed) / 1e9, double(t.compressed_lifetime) / 1e9,
        double(number("vm.page_free_count") + number("vm.page_speculative_count")) * page, double(number("vm.page_pageable_external_count")) * page, double(number("vm.vm_page_filecache_min")) * page);
}
int main(int c, char** v) {
    if (getenv("COLD")) { // nothing of the file is in the cache of the system
        const int f = open(v[1], O_RDONLY); struct stat st; fstat(f, &st);
        void* p = mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_SHARED, f, 0);
        if (msync(p, size_t(st.st_size), MS_INVALIDATE)) perror("msync");
        munmap(p, size_t(st.st_size)); close(f);
    }
    tell("start");
    if (c < 9) return 2;
    zd_model* m = zd_open(v[1], atoi(v[2]), atoi(v[3]), size_t(atof(v[4])));
    if (!m) return printf("%s\n", zd_error()), 1;
    if (getenv("PREFER") && zd_prefer(m, float(atof(getenv("PREFER"))))) return printf("%s\n", zd_error()), 1;
    int64_t o[13], a[12], b[12]; zd_info(m, o);
    std::ifstream f(v[5], std::ios::binary); std::vector<int32_t> t(16384); f.read((char*)t.data(), 65536);
    std::vector<int64_t> ids(t.begin(), t.end());
    const int prompt = atoi(v[6]), warm = atoi(v[7]), steps = atoi(v[8]);
    zd_session* s = zd_session_open(m, prompt + warm + steps + 8);
    std::vector<float> h; h.resize(size_t(o[1]));
    const auto clock = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double begin = clock();
    if (zd_append(s, ids.data(), prompt, 0, h.data(), nullptr)) return printf("%s\n", zd_error()), 1;
    printf("%6.0f ms for the prompt,", clock() - begin), begin = clock(), tell("prompt");
    for (int i = 0; i < warm; i++)
        if (zd_append(s, &ids[size_t(prompt + i)], 1, 0, h.data(), nullptr)) return printf("%s\n", zd_error()), 1;
    printf(" then %.2f ms a token for the first %d\n", (clock() - begin) / warm, warm);
    // The second time all experts are there, if they all have room: what is left is the time of the processor.
    for (int again = 0; again < (c > 9 ? atoi(v[9]) : 1); again++) {
        zd_session* x = zd_fork(s);
        if (!x) return printf("%s\n", zd_error()), 1;
        std::vector<double> ms;
        zd_stats(m, a);
        for (int i = 0; i < steps; i++) {
            const auto t = std::chrono::steady_clock::now();
            if (zd_append(x, &ids[size_t(prompt + warm + i)], 1, 0, h.data(), nullptr)) return printf("%s\n", zd_error()), 1;
            tell();
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
        }
        zd_stats(m, b);
        const double n = double(steps), sum = std::accumulate(ms.begin(), ms.end(), 0.);
        std::sort(ms.begin(), ms.end());
        printf("%6.2f ms a token (half of them below %.2f, 90%% below %.2f) | experts %.1f, read %.1f\n", sum / n, ms[ms.size() / 2], ms[ms.size() * 9 / 10],
               double(b[8] - a[8]) / n, double(b[9] - a[9]) / n);
        zd_session_close(x);
    }
    tell("end");
    zd_session_close(s); zd_close(m);
}
