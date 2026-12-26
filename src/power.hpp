// How much power the engine draws.
//
// Somebody waits for the answer, so the threads of the engine ask the system for the fast cores. On a Mac with an Apple chip
// these draw about 15 watts together, and a notebook without a fan is hot after a minute or two. The slow cores of such a chip
// need less than half of the energy for the same work. So there are steps between full power and the slow cores alone: how many
// of the threads may use fast cores. The results are the same, and the step can change at any time.
//
// The system lets nobody choose the clock of a core, and the same step draws 3 watts or 14, by what the system thinks of the
// computer at that time. So the engine looks ten times a second at the energy that it has used, and goes to another step until
// the power is the right one. Between two steps it changes back and forth. It never pauses.
//
// The right one is what keeps the chip at a temperature, a lower one for ZD_COOL than for ZD_AUTO. Once a second the engine
// asks the sensors of the chip. While it is cooler than that, more power is allowed, all of it at the beginning of ZD_AUTO. So a
// short answer comes at full speed, a long one gets slower little by little, and in a cool room, or in a case with a fan, everything is
// faster. If the sensors tell nothing there is an account of the heat: what this process draws goes in, what a case gives
// away goes out, and as long as there is room more power is allowed.
#pragma once
#include <algorithm>
#include <atomic>

namespace zd {
class Power {
public:
    static constexpr int READER = -1; // a thread that reads from the disk or does something small

    static void set(int mode); // ZD_FULL, ZD_AUTO or ZD_COOL, for the whole process
    static int mode() { return wish.load(std::memory_order_relaxed); }
    static bool works(); // on this computer. Elsewhere nothing changes
    // Are there threads in a lower class now?
    static bool low() { return step.load(std::memory_order_relaxed) < TOP; }

    // A thread of the engine begins to work: the number of one that works on a pass, from 1 on.
    static void follow(int id = READER) {
        static thread_local int now = -1;
        if (const int to = place(id); to != now) enter(now = to);
    }

    // The thread of a caller works, too, during a pass. It has the number 0.
    class Guest {
    public:
        Guest();
        ~Guest();
        Guest(const Guest&) = delete;
        Guest& operator=(const Guest&) = delete;

    private:
        friend class Power;
        void follow();
        [[maybe_unused]] int own = 0, now = 0; // its class before, and now. 0: it stays as it is
    };

    // In the middle of a pass: is it time for another step?
    static void look() {
        if (mode()) steer();
    }

    // The energy that this process has used, in joules. 0: unknown.
    static double joules();
    // For tests: as if the process had used more, and the chip had this temperature. 0: what the sensors say. Less: as if
    // there were none.
    static void warm(double joules, float degrees);

private:
    // Classes of a thread, and the steps: in the first ones the caller has the class SLOW, LOW and USUAL, then more and more
    // of the others leave SLOW, in the last one all are FAST.
    enum Place { SLOW, LOW, USUAL, FAST };
    static constexpr int TOP = 6, BEGIN = 2, HELP[TOP] = {0, 0, 0, 1, 3, 1 << 20}; // ZD_COOL begins at BEGIN

    static int place(int id) {
        const int s = step.load(std::memory_order_relaxed);
        return s == TOP ? FAST : id == READER ? LOW : !id ? std::min(s, int(USUAL)) : id <= HELP[s] ? LOW : SLOW;
    }

    static std::atomic<int> wish, step;
    static thread_local Guest* guest;
    static void steer();
    static void enter(int place);
};
} // namespace zd
