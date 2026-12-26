#include "power.hpp"
#include "../include/zerodram.h"
#include "heat.hpp"
#include <chrono>
#include <cmath>
#include <mutex>
#include <system_error>
#include <thread>
#if defined(__APPLE__) && defined(__aarch64__)
#include <libproc.h>
#include <notify.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#include <unistd.h>
#define ZD_CLASSES
#endif

namespace zd {
std::atomic<int> Power::wish{ZD_FULL}, Power::step{Power::TOP};
thread_local Power::Guest* Power::guest = nullptr;
static std::atomic<double> feigned{0};
static std::atomic<float> shown{0}; // for tests, see power.hpp

#ifdef ZD_CLASSES
static constexpr bool CLASSES = true;
static constexpr qos_class_t CLASS[] = {QOS_CLASS_BACKGROUND, QOS_CLASS_UTILITY, QOS_CLASS_DEFAULT, QOS_CLASS_USER_INTERACTIVE};

void Power::enter(int place) { pthread_set_qos_class_self_np(CLASS[place], 0); }

Power::Guest::Guest() {
    if (!mode()) return;
    qos_class_t c = QOS_CLASS_UNSPECIFIED;
    int more = 0;
    // A caller that is content with less than the usual class keeps it.
    if (pthread_get_qos_class_np(pthread_self(), &c, &more) || c == CLASS[LOW] || c == CLASS[SLOW]) return;
    own = now = c == QOS_CLASS_UNSPECIFIED ? int(QOS_CLASS_DEFAULT) : int(c);
    guest = this;
    steer();
    follow();
}

void Power::Guest::follow() {
    const int p = place(0), to = p == FAST ? own : int(CLASS[p]);
    if (to != now) pthread_set_qos_class_self_np(qos_class_t(now = to), 0);
}

Power::Guest::~Guest() {
    if (now != own) pthread_set_qos_class_self_np(qos_class_t(own), 0);
    if (guest == this) guest = nullptr;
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

// Computers with more fast cores have a larger case, and a fan.
static double cores() {
    static const int n = [] {
        int v = 0;
        size_t size = sizeof(v);
        return sysctlbyname("hw.perflevel0.physicalcpu", &v, &size, nullptr, 0) || v < 1 ? 4 : v;
    }();
    return n;
}
#else
static constexpr bool CLASSES = false; // the threads stay as they are
void Power::enter(int) {}
Power::Guest::Guest() {}
void Power::Guest::follow() {}
Power::Guest::~Guest() {}
double Power::joules() { return feigned; }
static bool told() { return false; }
static double cores() { return 4; }
#endif

// What the sensors have said last, and how often. A thread of its own asks them, because the answer takes a while.
static std::atomic<float> measured{0};
static std::atomic<int> answers{0};
static void ask() {
    static std::atomic<bool> asking{false};
    if (asking.exchange(true)) return;
    try {
        std::thread([] {
            Power::follow();
            measured.store(hottest(), std::memory_order_relaxed);
            answers.fetch_add(1, std::memory_order_release);
            asking.store(false);
        }).detach();
    } catch (const std::system_error&) { asking.store(false); }
}

// Watts are those of every fast core, measured on a MacBook Air.
static constexpr double EVERY = .1;        // seconds from one look to the next
static constexpr double GAIN = .6;         // steps per second for one watt too much or too little
static constexpr double AWAY = 1.4;        // watts that a case gives away without getting warm
static constexpr double WARM = 58, COOL = 52; // degrees of the hottest place in the chip for ZD_AUTO and ZD_COOL
static constexpr double SLOPE = .3;        // watts more for every degree less
static constexpr double DRIFT = .003;      // and so many more every second, as long as it is cooler
static constexpr double LEAST = .7, MOST = 9;
static constexpr double ROOM = 40, SOON = 15; // without sensors: joules that a case can take in, and seconds in which this may be used up

void Power::steer() {
    if (!CLASSES) return;
    using Clock = std::chrono::steady_clock;
    static std::mutex lock;
    static std::atomic<Clock::time_point> last{Clock::time_point{}};
    static std::atomic<int> before{ZD_FULL};
    static Clock::time_point asked{};
    static double used = 0, heat = 0, level = TOP, phase = 0, away = AWAY, warmth = 0;
    static int heard = 0;
    static bool rested = true; // nothing is known since the last pause
    const auto now = Clock::now();
    const int m = mode();
    const auto since = [&](Clock::time_point t) { return std::chrono::duration<double>(now - t).count(); };
    if (since(last.load(std::memory_order_relaxed)) < EVERY && m == before.load(std::memory_order_relaxed)) return;
    const std::unique_lock<std::mutex> g(lock, std::try_to_lock);
    if (!g) return;
    const double past = since(last.load(std::memory_order_relaxed)), all = joules() / cores();
    const bool gentle = m == ZD_COOL || told(), other = m != before.load(std::memory_order_relaxed);
    if (past >= 1) {
        rested = true;
        heard = answers.load(std::memory_order_relaxed); // an answer from before the pause says nothing
    }
    if (since(asked) >= 1 || past >= 1) {
        asked = now;
        ask();
    }
    const int n = answers.load(std::memory_order_acquire);
    const float feign = shown.load(std::memory_order_relaxed), t = feign ? std::max(feign, 0.f) : measured.load(std::memory_order_relaxed);
    const bool news = n != heard;
    heard = n;
    if (news && t > 0) warmth = rested || !warmth ? t : warmth + .3 * (t - warmth);
    if (other) {
        level = m == ZD_COOL ? BEGIN : TOP;
        away = AWAY;
        heat = 0;
    } else if (!all) { // the energy is unknown. In a lower class the system decides
        level = gentle ? TOP - 1 : TOP;
    } else {
        const double watts = (all - used) / past, top = gentle ? TOP - 1 : TOP;
        double may, free; // free: so much of the room for heat is left
        if (t > 0) {
            const double left = (gentle ? COOL : WARM) - warmth;
            if (past < 1 && (left < 0 || level < top)) away = std::clamp(away + DRIFT * left * past, LEAST, MOST);
            may = std::clamp(away + SLOPE * left, gentle ? LEAST / 2 : LEAST, MOST);
            free = left / 10;
        } else {
            const double room = gentle ? 0 : ROOM;
            heat = std::clamp(heat + (watts - AWAY) * past, 0., ROOM);
            may = AWAY + std::max(room - heat, 0.) / SOON;
            free = (room - heat) / ROOM;
        }
        // After a pause there is nothing to learn from the power.
        if (past < 1) level = std::clamp(level + GAIN * (may - watts) * past, 0., top);
        if (rested && (news || t <= 0) && !gentle && free > .5) level = TOP;
    }
    if (news || t <= 0) rested = false;
    before.store(m, std::memory_order_relaxed);
    used = all;
    last.store(now, std::memory_order_relaxed);
    phase = std::fmod(phase + .618, 1);
    const int to = std::min(int(level + phase), int(TOP));
    if (mode() == m) step.store(to, std::memory_order_relaxed);
    if (guest) guest->follow();
}

bool Power::works() { return CLASSES; }

void Power::set(int mode) {
    wish.store(mode, std::memory_order_relaxed);
    if (mode == ZD_FULL) step.store(TOP, std::memory_order_relaxed);
    else if (CLASSES && mode == ZD_COOL) step.store(BEGIN, std::memory_order_relaxed);
}

void Power::warm(double joules, float degrees) {
    feigned = feigned + joules;
    shown = degrees;
}
} // namespace zd

int zd_power(int mode) {
    if (mode >= ZD_FULL && mode <= ZD_COOL) zd::Power::set(mode);
    return zd::Power::low();
}

void zd_warm(double joules, float degrees) { zd::Power::warm(joules, degrees); }
