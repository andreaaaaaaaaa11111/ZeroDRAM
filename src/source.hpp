// A weight file that is not, or not completely, on this computer. What is missing comes from the network: first what every
// pass needs, then the experts, those first that are used most, and before everything else what a pass waits for. So a model
// works long before its file is complete, and with a limit for the disk the file never has to be: the experts that are used
// least make room for others. Until it is complete it is FILE.part, which ends with a map of what is there.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace zd {
class Source {
public:
    struct Now {
        int64_t bytes = 0, done = 0;  // of the file, and those of them that are here
        int64_t limit = 0;            // the most that may be here. 0: the whole file
        int64_t start = 0, begun = 0; // what every pass needs, and what is here of it. start 0: this is not known yet
        bool loading = false, checking = false, whole = false;
        bool dry = false;  // nothing arrives at the moment. It tries again and again
        double speed = 0;  // bytes per second
        std::string error; // why it has stopped

        // Can the model be opened?
        bool ready() const { return whole || (start && begun == start); }
    };

    static constexpr int64_t UNIT = 16384; // of the map. Every expert has units of its own
    static constexpr int WORKERS = 4;      // connections

    // FILE.part for `path`, new or with what has arrived before. A limit of 0: the disk gets the whole file.
    static std::shared_ptr<Source> make(const std::string& path, const std::string& url, int64_t bytes, const std::string& sha,
                                        int64_t limit);
    // A complete file becomes such a part with a limit: the experts that are used least leave the disk, and come back from the
    // network when they are needed. Nobody may have it open.
    static std::shared_ptr<Source> shrink(const std::string& path, const std::string& url, int64_t bytes, const std::string& sha,
                                          int64_t limit);
    // Finishes this if the computer has stopped in the middle of it.
    static void recover(const std::string& path, int64_t bytes);
    // The same for a file that has begun to arrive, or null.
    static std::shared_ptr<Source> of(const std::string& path);
    // What is there of such a file. False: nothing.
    static bool look(const std::string& path, Now& out);
    // Its file is about to be deleted.
    static void discard(const std::string& path);
    ~Source();
    Source(const Source&) = delete;
    Source& operator=(const Source&) = delete;

    // Everything comes that has room, or only what somebody waits for.
    void load(bool everything);
    Now now();

    // The engine. Experts have the numbers of the table in the file.
    bool has(int expert);
    // A pass uses these, and waits for `absent`, which it does not have in memory. rows: how many of its rows, may be null.
    void plan(const int* expert, const int* rows, int count, const std::vector<int>& absent);
    // It will probably take these soon.
    void hope(std::vector<int> expert);
    // Waits until an expert is on the disk, where it stays until drop(). Throws if it cannot come. quit: do not wait longer.
    void take(int expert, const std::atomic<bool>& quit);
    void drop(int expert);
    // It is damaged: it has to come again. Or it is not needed any more: the disk gets its place back.
    void forget(int expert);
    // Reads bytes that are here already. False: some of them are missing.
    bool read(int64_t at, int64_t n, uint8_t* to);
    // A pass with so many tokens begins. What the last one waited for is void.
    void clear(int tokens);

private:
    struct Item {
        int64_t from = 0, to = 0, lack = 0; // units, and how many of them are missing
        float prior = 0, use = 0;           // uses that are usual, and the real ones
        int pins = 0;
        bool busy = false, asked = false; // on its way, a pass waits for it
    };

    struct Task {
        int64_t from = 0, to = 0; // units
        int item = -1;            // -1: a part that every pass needs
        bool idle = true;         // no pass has asked for it, or will soon
        uint64_t pass = 0;        // that was running
    };

    enum Step { TOP, TABLE, KNOWN }; // the header and the table of the experts come first

    Source(const std::string& path, const std::string* url, int64_t bytes, const std::string& sha, int64_t limit, bool only);

    bool bit(int64_t u) const { return map[u >> 3] >> (u & 7) & 1; }

    void want(int e);
    void lose(int e);
    void keep(int64_t most);
    bool tight() const;
    void study();
    bool gap(int64_t from, int64_t to, int64_t most, Task& t) const;
    bool room(int64_t units, bool others);
    bool asked(const Task& t) const { return t.item >= 0 && item[size_t(t.item)].asked; }
    bool pick(Task& t);
    void arrived(const Task& t, int64_t from, int64_t to);
    bool fetch(const Task& t, std::string& why);
    void again();
    void seal(std::unique_lock<std::mutex>& g);
    bool mend();
    void work();

    const std::string path;
    std::string url, sha;
    int64_t bytes = 0, limit = 0, units = 0, there = 0, coming = 0; // units
    int file = -1;
    uint8_t* map = nullptr;
    size_t wide = 0; // bytes of the map
    Step step = TOP;
    int64_t table = 0, count = 0; // place of the table of the experts, and how many there are
    std::vector<Item> item;
    std::vector<int> order; // those with the most uses for their size first
    size_t next = 0;
    std::vector<std::pair<int64_t, int64_t>> base; // units that every pass needs
    size_t part = 0;
    int64_t cursor = 0, need = 0, lack = 0;
    std::deque<int> wanted, hoped;
    int rush = 0, calm = 0; // experts that a pass waits for, and workers with something else
    double rest = 0;        // until then only passes get something
    bool dry = false;       // the last word of the network was a failure
    float unit = 1;
    bool front = false, loading = false, checking = false, whole = false, dead = false;
    int mended = 0;       // how often damage has been looked for
    int64_t seen = 0;     // checked bytes
    int64_t moved = 0;    // that have arrived
    uint64_t failures = 0, passes = 0;
    std::string error, reason; // reason: why a pass did not get an expert
    std::deque<std::pair<double, int64_t>> times;
    std::atomic<bool> quit{false};
    std::mutex lock;
    std::condition_variable todo, done;
    std::vector<std::thread> worker;
};
} // namespace zd
