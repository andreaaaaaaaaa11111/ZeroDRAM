// A model that is open and ready to answer, and what the program says about it. The server can exchange it.
#pragma once
#include "scheduler.hpp"
#include "system.hpp"

namespace zd {
struct Settings {
    std::string model, draft;           // weight files
    int threads = 0, gpu = -1;          // 0: as many as are useful. -1: no GPU
    int64_t memory = 0, gpu_memory = 0; // limits in bytes for the whole program and for the GPU, 0: none
    bool ram = false;                   // conversations stay in memory, on top of the limit
    double skip = 0, prefer = 0, rough = 0; // see zd_skip, zd_prefer and zd_rough
    bool local = false;                 // see ZD_LOCAL
    bool learn = true;                  // see ZD_LEARN
    int power = 0;                      // see zd_power
    Scheduler::Limits limits;
};

struct Host {
    using Handle = std::unique_ptr<zd_model, void (*)(zd_model*)>;

    // talks: conversations at once. Throws if a file cannot be used.
    Host(const Settings&, int talks);

    // Starts to answer. Before this only the model is there.
    void work();
    // Ends all answers and closes the model.
    void close();

    Settings settings; // the limit is the one that is used
    bool chosen = false; // nobody has asked for the limit, but the file is large
    std::string name;  // of the file, without .zdram
    int64_t least = 0; // the smallest possible limit
    double opening = 0; // seconds
    Handle model{nullptr, zd_close}, draft{nullptr, zd_close};
    std::unique_ptr<Scheduler> scheduler;
};

// Memory of this computer, 0 if it is not known.
int64_t installed();
// The memory that this process has now and the most so far, with the pages of the weight file that it keeps there. Not the
// cache of the system, for example the whole file if there is no limit. -1: unknown, as Linux gives the second number only
// together with these pages.
int64_t footprint(const zd_model*);
int64_t footprint_peak(const zd_model*);
// The names of what zd_power knows.
extern const char* const POWER_NAME[3];
int power_named(const std::string&); // throws if there is no such name
// Number of the weights of a model.
double weights(const zd_model&);
// Bytes of weights that were read from the disk since the model was opened.
extern const char* const KIND_NAME[5];

// JSON
std::string memory_and_work(Host&);                             // memory, sessions and work so far
std::string describe(const zd_model&, const std::string& file); // what the file holds

struct Found {
    std::string file; // without the folder
    int64_t bytes;
};

// The weight files of a folder, by name.
std::vector<Found> weight_files(const std::string& folder);
} // namespace zd
