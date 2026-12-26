#include "power.hpp"
#include "../include/zerodram.h"
#include <algorithm>
#include <chrono>
#include <mutex>
#if defined(__APPLE__) && defined(__aarch64__)
#include <libproc.h>
#include <notify.h>
#include <pthread/qos.h>
#include <unistd.h>
#define ZD_CLASSES
#endif

namespace zd {
std::atomic<int> Power::wish{ZD_FULL};
std::atomic<bool> Power::lower{false};
static std::atomic<double> feigned{0};

#ifdef ZD_CLASSES
static constexpr bool CLASSES = true;
static constexpr qos_class_t FAST = QOS_CLASS_USER_INTERACTIVE, SLOW = QOS_CLASS_UTILITY;

void Power::enter(bool low) { pthread_set_qos_class_self_np(low ? SLOW : FAST, 0); }

Power::Guest::Guest() {
    judge();
    if (!low()) return;
    qos_class_t own = QOS_CLASS_UNSPECIFIED;
    int step = 0;
    if (pthread_get_qos_class_np(pthread_self(), &own, &step) || own == SLOW || own == QOS_CLASS_BACKGROUND) return;
    before = own == QOS_CLASS_UNSPECIFIED ? int(QOS_CLASS_DEFAULT) : int(own);
    pthread_set_qos_class_self_np(SLOW, 0);
}

Power::Guest::~Guest() {
    if (before) pthread_set_qos_class_self_np(qos_class_t(before), 0);
}

double Power::joules() {
#ifdef RUSAGE_INFO_V6
    rusage_info_v6 now{};
    if (!proc_pid_rusage(getpid(), RUSAGE_INFO_V6, reinterpret_cast<rusage_info_t*>(&now))) return double(now.ri_energy_nj) * 1e-9 + feigned;
#endif
    return feigned;
}

// Does the system say that it is hot, or that it must save energy?
static bool told() {
    static const auto ask = [](const char* name) {
        int token = 0;
        return notify_register_check(name, &token) == NOTIFY_STATUS_OK ? token : -1;
    };
    static const int hot = ask("com.apple.system.thermalpressurelevel"), save = ask("com.apple.system.lowpowermode");
    for (const int token : {hot, save})
        if (uint64_t v = 0; token >= 0 && notify_get_state(token, &v) == NOTIFY_STATUS_OK && v) return true;
    return false;
}
#else
static constexpr bool CLASSES = false; // the threads stay as they are
void Power::enter(bool) {}
Power::Guest::Guest() { judge(); }
Power::Guest::~Guest() {}
double Power::joules() { return feigned; }
static bool told() { return false; }
#endif

// Joules that the case can take in, what must be left of them before the fast cores come back, and the watts that it gives
// away all the time without getting warm.
static constexpr double ROOM = 200, REST = 100, AWAY = 4;

void Power::judge() {
    using Clock = std::chrono::steady_clock;
    static std::mutex lock;
    static Clock::time_point last;
    static double used = 0, heat = 0;
    static bool begun = false, full = false;
    if (mode() != ZD_AUTO) return;
    const std::unique_lock<std::mutex> g(lock, std::try_to_lock);
    if (!g) return;
    const auto now = Clock::now();
    const double past = std::chrono::duration<double>(now - last).count();
    if (begun && past < .2) return;
    const double all = joules();
    if (begun) heat = std::clamp(heat + all - used - AWAY * past, 0., ROOM);
    begun = true;
    used = all;
    last = now;
    full = heat >= (full ? REST : ROOM);
    const bool to = full || told();
    if (mode() == ZD_AUTO) lower.store(CLASSES && to, std::memory_order_relaxed);
}

bool Power::works() { return CLASSES; }

void Power::set(int mode) {
    wish.store(mode, std::memory_order_relaxed);
    if (mode != ZD_AUTO) lower.store(CLASSES && mode == ZD_COOL, std::memory_order_relaxed);
}

void Power::warm(double joules) { feigned = feigned + joules; }
} // namespace zd

int zd_power(int mode) {
    if (mode >= ZD_FULL && mode <= ZD_COOL) zd::Power::set(mode);
    return zd::Power::low();
}

void zd_warm(double joules) { zd::Power::warm(joules); }
