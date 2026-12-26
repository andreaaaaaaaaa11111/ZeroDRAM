// long MODEL THREADS MEMORY_MB TEXT.i32 SECONDS EVERY: one token after the other for so many seconds; a line of numbers now and then.
#include "zerodram.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <libproc.h>
#include <unistd.h>
#include <vector>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double joules() { rusage_info_v6 v{}; proc_pid_rusage(getpid(), RUSAGE_INFO_V6, (rusage_info_t*)&v); return double(v.ri_energy_nj) * 1e-9; }
int main(int, char** v) {
    zd_model* m = zd_open(v[1], atoi(v[2]), 0, atoll(v[3]) * 1000000);
    if (!m) return puts(zd_error()), 1;
    int64_t o[13]; zd_info(m, o); std::vector<float> h; h.resize(size_t(o[1]));
    std::vector<int32_t> t(4608); FILE* f = fopen(v[4], "rb"); t.resize(fread(t.data(), 4, t.size(), f)); fclose(f);
    zd_power(atoi(getenv("POWER") ? getenv("POWER") : "0"));
    const double most = atof(v[5]), every = atof(v[6]);
    zd_session* s = zd_session_open(m, 4600);
    std::vector<int64_t> ids(t.begin(), t.end());
    if (zd_append(s, ids.data(), 256, 0, h.data(), nullptr)) return puts(zd_error()), 1;
    int at = 256, n = 0, low = 0, all = 0; const double t0 = now(), j0 = joules(); double t1 = t0, j1 = j0;
    while (now() - t0 < most) {
        if (at == 4590) { zd_truncate(s, 256); at = 256; }
        uint32_t id; float score;
        if (zd_append(s, &ids[size_t(at++)], 1, 0, h.data(), nullptr) || zd_select(m, h.data(), 1, 1, 1, &id, &score)) return puts(zd_error()), 1;
        n++; all++; low += zd_power(-1);
        if (const double t2 = now(); t2 - t1 >= every) {
            const double j2 = joules(); printf("%5.0f s %5.1f tok/s %5.1f W %4.0f mJ low %3.0f %%  ", t2 - t0, n / (t2 - t1), (j2 - j1) / (t2 - t1), (j2 - j1) / n * 1e3, 100. * low / n); fflush(stdout);
            system("$S/temp"); fflush(stdout); t1 = now(); j1 = joules(); n = low = 0;
        }
    }
    const double t2 = now(), j2 = joules(); printf("all: %.1f tok/s %.1f W %.0f mJ\n", all / (t2 - t0), (j2 - j0) / (t2 - t0), (j2 - j0) / all * 1e3);
    zd_session_close(s); zd_close(m);
}
