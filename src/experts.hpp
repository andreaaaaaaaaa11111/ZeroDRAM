// The experts of a large model. A token needs only a few of them in every layer, so they stay in the file, and a buffer
// of limited size holds those that are used most. The buffer consists of frames with room for any expert, but only the
// pages that an expert needs take memory: nothing has to move, and a frame that gets a larger expert keeps its pages.
// While there is room and no pass waits for the disk, the experts come that are used most in all kinds of texts. If the
// system runs out of memory, the buffer gives a part back.
//
// On a Mac the experts are not copied: the buffer decides which parts of the mapped file are in memory. To the system these
// are pages of a file, which it can drop. It keeps a third of its memory for those, more than for its programs, and the pages
// of a program would be packed, although experts do not get smaller.
//
// The experts of files with storage 1 are packed. They always get copies: who reads one unpacks its first parts while the
// others are on their way. An expert that counts little for a token can do without the last bits of its weights, if it is not
// in memory (zd_rough): then a third less is read. They follow when it counts more for another token.
//
// The memory of a GPU can hold experts besides the buffer. Those that are used most over a longer time move there and are
// computed there, and the buffer has room for others.
#pragma once
#include "feed.hpp"
#include "gpu.hpp"
#include "habits.hpp"
#include "model.hpp"
#include "source.hpp"
#include "tight.hpp"
#include "uses.hpp"
#include <chrono>
#include <deque>
#include <functional>

namespace zd {
// CRC-32C.
uint32_t checksum(const uint8_t* p, size_t n);

class Store {
public:
    // layer: experts of a layer. size: bytes of the buffer. 0: all experts may be in memory. mapped: offset 0 of the file, if
    // it is mapped. Else the buffer has copies. least, views, rows: bytes of it that must stay, and those that only
    // these may borrow. test: is this expert with so many bytes undamaged? origin: of a file that is not complete, else null.
    // Then there must be a buffer with copies. packed: the shape of packed experts, else null. They need a buffer, too.
    // own: what this computer has used so far, else null.
    Store(int fd, const uint8_t* mapped, const ExpertFile* files, int count, int layer, size_t size, size_t least,
          size_t views, size_t rows, std::function<bool(int, const uint8_t*, size_t)> test, std::shared_ptr<Source> origin,
          const Tight::Form* packed, std::unique_ptr<Habits> own);
    ~Store();
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;

    // The pass takes these experts of a layer, in this order. rows: how many rows need each of them, may be null. rough: which
    // ones are good enough without their last bits, if these are not in memory. May be null: none.
    void plan(const int* expert, const int* rows, int count, const uint8_t* rough = nullptr);
    // The pass will probably take these in later layers. Replaces what was foreseen before and is not on its way. rough: 2 is
    // added for those that are not sure enough to be read. If they are in memory, they stay there.
    void foresee(const int* expert, int count, const uint8_t* rough = nullptr);
    // Is it better to foresee, or are all experts in memory anyway?
    bool scarce() const { return buffer.n && here.load(std::memory_order_relaxed) < int(entry.size()); }
    // Are its weights in memory? A hint, it may change.
    bool ready(int e) const { return !buffer.n || entry[size_t(e)].state.load(std::memory_order_relaxed) == IN; }
    // The same if it is on its way, or on the GPU.
    bool near(int e) const { return !buffer.n || entry[size_t(e)].state.load(std::memory_order_relaxed) >= COMING; }
    // Is it on the GPU? This does not change between plan() and release(), which says that the pass has its results.
    bool far(int e) const { return entry[size_t(e)].state.load(std::memory_order_relaxed) == FAR; }
    void release(int e);
    // From now on experts move to this GPU.
    void share(Aide&);
    int64_t lifted() const { return lifts.load(std::memory_order_relaxed); } // so many so far
    // A pass does without this expert, see zd_prefer. It may come when there is nothing else to read.
    void want(int e);
    // In a pass with many rows those that are needed by so few of them are not worth a read.
    void spare(float rows);
    // Waits for an expert. Its weights stay where they are until every caller has dropped it.
    // more: other rows of the pass take it, too, and this is not the first time.
    const uint8_t* take(int e, bool more = false);
    // more: the pass still needs it.
    void drop(int e, bool more = false);
    // Fails with the reason if one could not be read.
    void sure(bool good) const;
    // A pass begins: what is left of an interrupted one is void. tokens: its rows. more: others of a long text follow it.
    void clear(int tokens, bool more = false);
    // It has come to its end, or not.
    void rest();

    // So many experts can be in use at the same time.
    int fit() const { return most.load(std::memory_order_relaxed); }

    // Largest size of the buffer now, and what the system has got back.
    size_t bytes() const {
        std::lock_guard<std::mutex> g(lock);
        return all * size_t(PAGE);
    }
    size_t returned() const {
        std::lock_guard<std::mutex> g(lock);
        return away * size_t(PAGE);
    }

    // Pages of the file that the buffer keeps in memory. The system does not count them for the process. mostly(): all memory of
    // the process with these pages, the largest sum so far, or 0 if there are none.
    size_t outside() const {
        std::lock_guard<std::mutex> g(lock);
        return base && buffer.n ? used * size_t(PAGE) : view ? READERS * widest : 0;
    }
    int64_t mostly() {
        std::lock_guard<std::mutex> g(lock);
        weigh();
        return peak;
    }

    // For every expert whether it is in memory (128) and how many passes have used it, modulo 128. With this order of
    // the experts in the file, [layers][experts].
    void map(uint8_t* out) const;

    // Who borrows memory: conversations, the views of temporary files, and the rows of a long pass. Everybody leaves the
    // parts of those that follow here, so the rows always get theirs.
    enum Who { TALKS, VIEWS, ROWS };
    // Memory in place of the experts that are used least: how many bytes there can be, and taking some of them, which
    // must not happen during a pass. False: there are not so many. Then the way back.
    size_t spare(Who = TALKS) const;
    bool lend(size_t bytes, Who = TALKS);
    void give(size_t bytes, Who = TALKS);

    // Experts that were taken, those that were read from the file, the bytes of these, and those that somebody had to
    // wait for.
    std::atomic<int64_t> uses{0}, reads{0}, moved{0}, waits{0};

    // One read at a time nearly reaches the full speed of a disk, as experts are large. More would only delay the one that
    // is needed first.
    static constexpr int READERS = 2;
    // The smallest useful buffer. packed: bytes of the largest packed expert, or 0.
    static size_t least(size_t largest, int inUse, size_t packed) {
        return (size_t(inUse + READERS) * pages(largest) + READERS * pages(packed)) * size_t(PAGE);
    }

private:
    enum State : uint8_t { OUT, QUEUED, COMING, IN, FAR };

    struct Entry {
        std::atomic<State> state{OUT};
        std::atomic<bool> good{false}; // its checksum was right
        bool fine = false;  // and that of the last bits
        bool rough = false; // it is in memory without them
        bool full = false;  // they are wanted
        uint32_t seen = 0;  // the last use, in milliseconds
        bool hope = false;  // foreseen, and its layer has not come yet
        bool held = false;  // the system cannot take its pages, if the file is mapped
        uint8_t count = 0;  // of the passes that used it
        uint16_t pins = 0, wishes = 0;
        uint32_t turn = 0;  // its place in the plan
        uint32_t size = 0;  // pages
        int frame = -1;
    };

    static bool idle_wish(const Entry& e) { return !e.wishes && !e.hope && !e.pins; } // nobody needs it now

    struct Frame {
        int expert = -1;
        uint32_t pages = 0; // that take memory
    };

    // So much of `all` stays when they borrow.
    size_t stays(Who w) const {
        size_t n = floor;
        for (int i = w + 1; i <= ROWS; i++) n += part[i] > lent[i] ? part[i] - lent[i] : 0;
        return n;
    }

    static size_t pages(size_t bytes) { return (bytes + size_t(SPARE) + size_t(PAGE) - 1) / size_t(PAGE); }

    uint8_t* place(int f) const { return buffer.p + size_t(f) * width * size_t(PAGE); }
    // Whole pages with the weights of an expert in the file.
    size_t extent(int id) const { return (files[id].bytes + size_t(PAGE) - 1) / size_t(PAGE) * size_t(PAGE); }
    // Where the weights of an expert that has a frame are.
    const uint8_t* where(int id) const { return base ? base + files[id].at() : place(entry[size_t(id)].frame); }

    // Whom a new expert may replace: nobody, those whose turn comes later, those that the pass does not need, or everybody
    // who is not in use.
    enum Claim { NOBODY, LATER, IDLE, ANYBODY };

    void weigh();
    void empty(int f);
    void leave(std::unique_lock<std::mutex>&);
    void ask(int id);
    bool firm(int id);
    void loose(int id);
    void loosen(std::unique_lock<std::mutex>&);
    void order(int id, bool rough, bool full);
    bool bring(int id, bool hold);
    struct Desk;
    bool expand(int id, bool test, Desk&);
    bool vain(int id) const;
    bool likely(int id) const;
    int distance(int id) const;
    float worth(int id) const;
    int worst();
    void evict(int id);
    bool reserve(int id, Claim);
    bool next(int& id, bool& extra);
    bool ahead(int& id);
    void read(Desk&);
    float value(int id) const;
    void lift();

    const std::shared_ptr<Source> source;
    int file;
    const uint8_t *base, *view; // the mapped file, if the frames are its pages, or if packed experts are read from there
    const ExpertFile* files;
    std::unique_ptr<const Tight::Form> form; // of packed experts
    size_t widest = 0;                       // bytes of whole pages for the largest one of them
    const int layer;
    std::vector<Entry> entry;
    std::function<bool(int, const uint8_t*, size_t)> check;
    Uses use;
    const std::unique_ptr<Habits> habits;
    Map buffer;
    std::vector<Frame> frame;
    std::vector<int> idle; // frames without an expert
    std::vector<int> gone; // experts whose pages must leave the memory, if the file is mapped
    std::vector<std::pair<float, int>> next_worst; // what the last search for the worst expert has found besides
    size_t width = 0, all = 0, used = 0; // pages of a frame, of the buffer, and those that take memory
    size_t floor = 0, top = 0;           // of `all`, never lent. The largest `used`
    int64_t peak = 0;                    // see mostly()
    size_t held = 0, may = size_t(-1);   // pages that the system cannot take, and how many there may be
    size_t part[3]{}, lent[3]{};         // pages that only these borrow, and what they have now
    size_t away = 0;                     // pages that the system has got back
    using Clock = std::chrono::steady_clock;
    static Clock::time_point now();
    size_t pressure(Clock::time_point);
    void breathe();
    Clock::time_point look{}, calm{};    // the next time to look at the system, the last time that it needed memory
    Clock::time_point ended = now();     // of the last pass
    std::chrono::seconds patience{QUIET};
    bool grown = false, busy = false;    // since then; a pass is running
    int64_t seen = -1;                   // displaced() at the time `since`
    size_t before = 0;                   // and `used`
    Clock::time_point since{};
    static constexpr float FIRST = 4; // tokens: the usual uses count so much at the start
    static constexpr int QUIET = 10;
    static constexpr std::chrono::minutes PAUSE{5};
    static constexpr uint32_t RECENT = 250; // ms: the system does not take pages that were used just now
    static constexpr size_t STRIDE = 1 << 20; // so much of a packed expert is read at once
    static constexpr std::chrono::milliseconds STEP{100};
    std::atomic<int> most{1 << 20}, here{0}; // here: experts in the buffer
    uint32_t turns = 0;
    std::deque<int> first, later; // what must be read, and what may be useful
    std::vector<int> wanted;      // after these, the last one first
    std::vector<int> hopes;
    // A pass with many rows needs most experts, one layer after the other. So the readers go ahead of it, a few layers.
    static constexpr int CROWD = 64, AHEAD = 2;
    int crowd = 0;           // its rows. 0: it has only a few
    float bar = 0;           // the part of them that must need an expert, see spare()
    bool again = false;      // the next pass is like this one
    int front = -1;          // its layer, and
    int seer = -1;           // the one that the readers look at, counted on over the end of a pass
    std::vector<int> soon;   // what that layer needs, the last one first
    std::vector<float> rate; // how many rows of such a pass take an expert, for every row of it
    std::vector<int> usual; // all experts, those with the most uses for their size first
    size_t filled = 0;      // so many of them have been looked at. All: there is no more room
    bool filling = false;   // one reader takes care of them or of `wanted`, so another one is free for the pass
    mutable std::mutex lock;
    std::condition_variable work, done;
    std::atomic<bool> stop{false};
    uint64_t passes = 0; // that have begun
    bool failed = false;
    std::string trouble; // the reason if it is the network: the next pass may try again
    std::vector<std::unique_ptr<Desk>> desk;
    std::vector<std::thread> reader;
    // For the GPU.
    Aide* aide = nullptr;
    Uses steady;               // like `use`, with a longer memory
    std::vector<float> normal; // the share of the tokens of any text that take an expert
    int moves = 0;             // so many experts may be exchanged now, a few for every pass
    bool cramped = false;      // it has no more room
    std::string lame;          // why it does not work any more
    std::atomic<int64_t> lifts{0};
    std::condition_variable news;
    std::thread mover;
};
} // namespace zd
