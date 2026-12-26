// A lighter copy of a large model, which this computer makes itself. An expert that certain kinds of texts hardly need gets
// coarser weights, see lighten.cpp, and one that they use often stays as it is. The result is an ordinary weight file: it is
// complete, has a checksum and needs no network.
//
// The original does not have to be here. It comes from the network in the order of the file, and only the lighter experts are
// written. What a download has left on this disk is used first, and leaves it as soon as its lighter form is there. Until the
// copy is complete it is FILE.light, which ends with a note how far it is. After an interruption it goes on from there.
#pragma once
#include "kinds.hpp"
#include "model.hpp"
#include "pull.hpp"
#include "source.hpp"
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
class Slim {
public:
    // What the copy is for.
    struct Wish {
        int64_t bytes = 0;            // it gets about so many
        float kind[Kinds::MOST] = {}; // how much every kind of texts counts. All 0: like in the model
    };

    struct Now {
        int64_t bytes = 0, done = 0; // of the original, and those of them that have been used
        Wish wish;
        bool working = false, whole = false;
        bool dry = false;  // nothing arrives at the moment. It tries again and again
        double speed = 0;  // bytes of the original per second
        std::string error; // why it has stopped
        // An estimate for a complete copy: how much further from the model as it was before any compression its answers are,
        // for the texts that it was made for. 0: as far as those of the original file, 1: twice as far.
        float harm = 0;
    };

    // Goes on with a copy for `path`, or begins it. original: the whole file, which stays as it is. Empty: it comes from the
    // network, or from what Source has for this path.
    Slim(const std::string& path, const std::string& original, const std::string& url, int64_t bytes, const Wish&);
    ~Slim(); // stops. What is done stays
    Slim(const Slim&) = delete;
    Slim& operator=(const Slim&) = delete;

    Now now();
    // What there is of such a copy. False: nothing.
    static bool look(const std::string& path, Now&);
    static std::string place(const std::string& path) { return path + ".light"; }
    // The same for a complete copy: bytes are those of the original.
    static bool ready(const std::string& path, Now&);

private:
    // How far it is. The last two units of FILE.light have the last two of them.
    struct Note {
        char magic[8];
        int64_t turn, bytes;
        Wish wish;
        int64_t known;                 // so many experts have their old entries here
        int64_t front, done, at, tail; // bytes before the experts, experts, the end of the last one, bytes behind them
        uint8_t top[4096];             // the beginning of the original
        uint32_t check;
    };
    struct Quit {};
    struct Made {
        std::vector<uint8_t> data;
        std::vector<ExpertFile> entry;
    };

    static bool read(int file, int64_t size, Note&);
    void run();
    void get(int64_t at, int64_t n, uint8_t* to, bool again = false); // again: what is on this disk was wrong
    void begin();
    void front();
    void experts();
    void tail();
    void finish();
    void settle();
    void done(int64_t bytes);
    std::vector<float> worth() const;
    std::vector<uint8_t> plan(int64_t from, int64_t start) const;
    Made make(int64_t from, int64_t to, const std::vector<uint8_t>& steps);
    void each(int64_t n, const std::function<Made(int64_t)>& job, const std::function<void(int64_t, Made&)>& take);

    const std::string path;
    const Pull pull;
    const Wish wish;
    int original = -1, file = -1;
    std::shared_ptr<Source> cache;
    Note note{};
    Header h{};
    // Places in FILE.light: the new entries of the experts in the order of the file, their steps, and the old entries.
    int64_t table = 0, stairs = 0, before = 0;
    int64_t first = 0, last = 0;            // of the original: its first expert, and the end of the last one
    std::vector<ExpertFile> old, fresh;     // in the order of the original's table
    std::vector<int> order;                 // in that of the file
    std::vector<uint8_t> step;              // [experts], places in STEPS
    std::vector<float> value;               // see worth()
    int64_t settled = 0, written = 0;       // experts and bytes since the last note
    float harm = 0;

    std::atomic<bool> quit{false};
    std::atomic<bool> dry{false}, begun{false}; // the last word of the network was a failure; it has sent something
    std::mutex lock;
    bool working = true, whole = false;
    int64_t used = 0, moved = 0;
    std::string error;
    std::deque<std::pair<double, int64_t>> times;
    std::thread thread;
};
} // namespace zd
