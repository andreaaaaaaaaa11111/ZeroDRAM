// talk MODEL THREADS FLAGS MEMORY [KEEP [STEPS [QUESTIONS]]]: eight conversations about different things, one after the other, like a server
// that stays open: a prompt, then the most likely tokens one by one. The last KEEP conversations stay open. Prints for every answer the
// time of a token, the experts read for it and what the conversations take. PREFER=x as with zd_prefer.
#include "zerodram.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <libproc.h>
static double read_bytes() { rusage_info_v4 r{}; proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t*>(&r)); return double(r.ri_diskio_bytesread); }
#else
static double read_bytes() { long long n = 0; char line[256]; FILE* f = fopen("/proc/self/io", "r"); while (f && fgets(line, 256, f)) sscanf(line, "read_bytes: %lld", &n); if (f) fclose(f); return double(n); }
#endif
static const char* QUESTION[] = {"How does a bicycle stay upright?", "Write a short story about a lighthouse keeper.", "What is the capital of France and why is it famous?",
    "Write a Python function that checks if a number is prime.", "Give me three tips to sleep better.", "Scrivi una breve lettera di ringraziamento.",
    "Explain what inflation is to a child.", "List the planets of the solar system with one fact each."};
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static int bad() { return printf("%s\n", zd_error()), 1; }
int main(int c, char** v) {
    if (c < 5) return 2;
    { // nothing of the file is in the cache of the system
        const int f = open(v[1], O_RDONLY); struct stat st; fstat(f, &st);
        void* p = mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_SHARED, f, 0);
        msync(p, size_t(st.st_size), MS_INVALIDATE); munmap(p, size_t(st.st_size)); close(f);
    }
    zd_model* m = zd_open(v[1], atoi(v[2]), atoi(v[3]), int64_t(atof(v[4])));
    if (!m) return bad();
    if (getenv("PREFER") && zd_prefer(m, float(atof(getenv("PREFER"))))) return bad();
    const size_t keep = c > 5 ? size_t(atoi(v[5])) : 8;
    const int steps = c > 6 ? atoi(v[6]) : 150, questions = c > 7 ? atoi(v[7]) : 8;
    int64_t info[13], a[12], b[12]; zd_info(m, info);
    std::vector<float> h(static_cast<size_t>(info[1])), score(1);
    zd_stats(m, a);
    printf("smallest limit %.2f GB, weights in memory %.2f GB\n", double(a[7]) / 1e9, double(a[5]) / 1e9);
    usleep(3000000); // the buffer fills up
    std::deque<zd_session*> open;
    double all = 0, reads = 0, bytes = 0; int tokens = 0; uint64_t sum = 0;
    for (int q = 0; q < questions; q++) {
        std::vector<int64_t> ids(4096);
        const char *role = "user", *text = QUESTION[q % 8];
        const int64_t n = zd_chat(m, &role, &text, 1, ids.data(), int64_t(ids.size()));
        if (n <= 0) return bad();
        while (open.size() >= keep) zd_session_close(open.front()), open.pop_front();
        zd_session* s = zd_session_open(m, int(n) + steps + 8);
        if (!s) return bad();
        open.push_back(s);
        double t = now();
        while (zd_append(s, ids.data(), int(n), 0, h.data(), nullptr)) {
            if (open.size() < 2 || !strstr(zd_error(), "room")) return bad();
            zd_session_close(open.front()), open.pop_front(); // like the server
        }
        const double first = now() - t;
        zd_stats(m, a);
        const double had = read_bytes();
        t = now();
        for (int i = 0; i < steps; i++) {
            uint32_t next = 0;
            if (zd_select(m, h.data(), 1, 1, 1, &next, score.data())) return bad();
            sum = (sum ^ next) * 0x100000001b3ull;
            const int64_t id = next;
            while (zd_append(s, &id, 1, 0, h.data(), nullptr)) {
                if (open.size() < 2 || !strstr(zd_error(), "room")) return bad();
                zd_session_close(open.front()), open.pop_front();
            }
        }
        const double ms = now() - t, got = read_bytes() - had;
        zd_stats(m, b);
        int64_t talk = 0;
        for (auto* x : open) talk += zd_size(x) - zd_filed(x);
        printf("%d: first %4.0f ms, then %6.2f ms = %5.1f a second, read %5.1f of %.0f, %4.0f MB; %zu conversations have %4.0f MB\n", q + 1, first, ms / steps, 1000 * steps / ms, double(b[9] - a[9]) / steps,
               double(b[8] - a[8]) / steps, got / steps / 1e6, open.size(), double(talk) / 1e6);
        fflush(stdout);
        all += ms, reads += double(b[9] - a[9]), bytes += got, tokens += steps;
    }
    printf("all: %.2f ms = %.1f a second, read %.1f, %.0f MB, tokens %016llx\n", all / tokens, 1000 * tokens / all, reads / tokens, bytes / tokens / 1e6, (unsigned long long)sum);
    for (auto* x : open) zd_session_close(x);
    zd_close(m);
}
