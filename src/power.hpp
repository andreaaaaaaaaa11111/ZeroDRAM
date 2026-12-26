// How much power the engine draws.
//
// Somebody waits for the answer, so the threads of the engine ask the system for the fast cores. On a Mac with an Apple chip
// these draw about 15 watts together, and a notebook without a fan is hot after a minute or two. In a lower class the system
// uses the slow cores or a lower clock: a token takes longer, but costs between a third and two thirds of the energy. The
// results are the same, and the engine can change between two passes.
//
// ZD_AUTO: full power as long as the computer stays cool. A notebook takes in some heat before one feels it. So there is an
// account of it: what this process draws goes in, what the case gives away goes out. When it is full, the threads go to the
// lower class until a part of the heat is gone. A short answer comes at full speed, a long one goes on more slowly. They also
// go there when the system reports heat, or when the user has told it to save energy.
#pragma once
#include <atomic>

namespace zd {
class Power {
public:
    static void set(int mode); // ZD_FULL, ZD_AUTO or ZD_COOL, for the whole process
    static int mode() { return wish.load(std::memory_order_relaxed); }
    static bool works(); // on this computer. Elsewhere nothing changes
    // Are the threads in the lower class now?
    static bool low() { return lower.load(std::memory_order_relaxed); }

    // A thread of the engine begins to work.
    static void follow() {
        static thread_local int now = -1;
        if (const int to = lower.load(std::memory_order_relaxed); to != now) enter(now = to);
    }

    // The thread of a caller works, too, during a pass.
    class Guest {
    public:
        Guest();
        ~Guest();
        Guest(const Guest&) = delete;
        Guest& operator=(const Guest&) = delete;

    private:
        [[maybe_unused]] int before = 0; // its own class. 0: it has not changed
    };

    // The energy that this process has used, in joules. 0: unknown.
    static double joules();
    static void warm(double joules); // for tests: as if the process had used more

private:
    static std::atomic<int> wish;
    static std::atomic<bool> lower;
    static void judge();
    static void enter(bool low);
};
} // namespace zd
