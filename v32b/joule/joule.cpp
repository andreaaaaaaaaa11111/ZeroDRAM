// joule MODEL THREADS FLAGS MEMORY_MB TEXT.i32 PROMPT STEPS [NOTE]: single tokens of a text after a prompt: time, energy of the processor
// (as macOS counts it for the process), instructions and reads per token.
#include "zerodram.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <libproc.h>
#include <mach/mach_time.h>
#include <mach/mach.h>
#include <mach/task_policy.h>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>
#include <algorithm>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static rusage_info_v6 use() { rusage_info_v6 r{}; proc_pid_rusage(getpid(), RUSAGE_INFO_V6, reinterpret_cast<rusage_info_t*>(&r)); return r; }
int main(int c, char** v) {
    if (c < 8) return 2;
    if (getenv("TIER")) { // latency and throughput tier of the task
        int l = 0, t = 0; sscanf(getenv("TIER"), "%d,%d", &l, &t);
        task_qos_policy q{task_latency_qos_t(l), task_throughput_qos_t(t)};
        q.task_latency_qos_tier = l ? (0xFF << 16) | l : 0; q.task_throughput_qos_tier = t ? (0xFE << 16) | t : 0;
        const kern_return_t e = task_policy_set(mach_task_self(), getenv("OVER") ? TASK_OVERRIDE_QOS_POLICY : TASK_BASE_QOS_POLICY, task_policy_t(&q), TASK_QOS_POLICY_COUNT);
        if (e) printf("task_policy_set: %d\n", e);
    }
    zd_model* m = zd_open(v[1], atoi(v[2]), atoi(v[3]), int64_t(atof(v[4]) * 1e6));
    if (!m) return printf("%s\n", zd_error()), 1;
    if (getenv("PREFER") && zd_prefer(m, float(atof(getenv("PREFER"))))) return printf("%s\n", zd_error()), 1;
    int64_t o[13], a[12], b[12]; zd_info(m, o);
    std::ifstream f(v[5], std::ios::binary | std::ios::ate); std::vector<int32_t> t(size_t(f.tellg()) / 4); f.seekg(0); f.read((char*)t.data(), long(t.size() * 4));
    std::vector<int64_t> ids(t.begin(), t.end());
    const int prompt = atoi(v[6]), steps = atoi(v[7]);
    if (size_t(prompt + steps) > ids.size()) return printf("the text is too short\n"), 1;
    zd_session* s = zd_session_open(m, prompt + steps + 8);
    std::vector<float> h; h.resize(size_t(o[1])); std::vector<double> ms;
    auto r0 = use(); double t0 = now();
    if (zd_append(s, ids.data(), prompt, 0, h.data(), nullptr)) return printf("%s\n", zd_error()), 1;
    if (getenv("POWER")) zd_power(atoi(getenv("POWER")));
    if (getenv("AGAIN")) { // the same tokens before: their experts are in memory now
        uint32_t id; float score;
        for (int i = 0; i < steps; i++) if (zd_append(s, &ids[size_t(prompt + i)], 1, 0, h.data(), nullptr) || zd_select(m, h.data(), 1, 1, 1, &id, &score)) return printf("%s\n", zd_error()), 1;
        if (zd_truncate(s, prompt)) return printf("%s\n", zd_error()), 1;
    }
    auto r1 = use(); double t1 = now(); zd_stats(m, a);
    uint32_t id; float score;
    for (int i = 0; i < steps; i++) {
        const double w = now();
        if (zd_append(s, &ids[size_t(prompt + i)], 1, 0, h.data(), nullptr) || zd_select(m, h.data(), 1, 1, 1, &id, &score)) return printf("%s\n", zd_error()), 1;
        ms.push_back(1000 * (now() - w));
        if (static const int part = getenv("PART") ? atoi(getenv("PART")) : 0; part && (i + 1) % part == 0) {
            static auto r = r1; static double q = t1; const auto n = use(); const double u = now();
            printf(" [%.0f ms %.1f W]", 1000 * (u - q) / part, double(n.ri_energy_nj - r.ri_energy_nj) / 1e9 / (u - q)); r = n; q = u; fflush(stdout);
            if (i + 1 == steps) puts("");
        }
    }
    auto r2 = use(); double t2 = now(); zd_stats(m, b); std::sort(ms.begin(), ms.end());
    const double J = double(r2.ri_energy_nj - r1.ri_energy_nj) / 1e9, P = double(r2.ri_penergy_nj - r1.ri_penergy_nj) / 1e9;
    if (getenv("QOS")) {
        mach_timebase_info_data_t tb; mach_timebase_info(&tb); const double k = double(tb.numer) / tb.denom / 1e9;
        const auto d = [&](uint64_t a, uint64_t b) { return double(b - a) * k; };
        printf("   seconds of the processor by class: default %.2f background %.2f utility %.2f legacy %.2f initiated %.2f interactive %.2f\n", d(r1.ri_cpu_time_qos_default, r2.ri_cpu_time_qos_default), d(r1.ri_cpu_time_qos_background, r2.ri_cpu_time_qos_background),
            d(r1.ri_cpu_time_qos_utility, r2.ri_cpu_time_qos_utility), d(r1.ri_cpu_time_qos_legacy, r2.ri_cpu_time_qos_legacy), d(r1.ri_cpu_time_qos_user_initiated, r2.ri_cpu_time_qos_user_initiated), d(r1.ri_cpu_time_qos_user_interactive, r2.ri_cpu_time_qos_user_interactive));
    }
    printf("%-22s prompt %5.0f ms %5.1f J | %6.2f ms (median %6.2f, %5.1f tok/s) %6.1f mJ, %5.2f W (P %3.0f %%), %5.1f M instr, %5.1f M cycles, %.1f reads %.0f MB\n", c > 8 ? v[8] : "", 1000 * (t1 - t0), double(r1.ri_energy_nj - r0.ri_energy_nj) / 1e9,
        1000 * (t2 - t1) / steps, ms[ms.size() / 2], steps / (t2 - t1), 1000 * J / steps, J / (t2 - t1), 100 * P / J, double(r2.ri_instructions - r1.ri_instructions) / 1e6 / steps, double(r2.ri_cycles - r1.ri_cycles) / 1e6 / steps, double(b[9] - a[9]) / steps, double(zd_moved(m)) * 0 + double(r2.ri_diskio_bytesread - r1.ri_diskio_bytesread) / 1e6 / steps);
}
