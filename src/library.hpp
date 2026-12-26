// The models that can be downloaded, and the downloads.
#pragma once
#include "slim.hpp"
#include "source.hpp"
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace zd {
struct Offer {
    std::string id, file, url, sha; // sha: SHA-256 of the file
    std::string about;              // a sentence in English
    int64_t bytes = 0;
    int64_t experts = 0; // 0: it needs its whole file
    std::string card;    // the whole entry of the catalogue, as JSON without the braces
};

class Library {
public:
    enum State { NONE, PART, HERE, CHECKING, LOADING, FAILED }; // NONE: not on this computer. PART: some of it is

    struct Now {
        State state = NONE;
        int64_t done = 0;
        double speed = 0; // bytes per second
        bool dry = false; // the network is away. It tries again and again
        std::string error;
        // Can it be used? Even a part of a large model can: what is missing comes when it is needed. start: this happens as
        // soon as so many bytes are there, 0: this is not known yet. limit: no more of them stay on the disk, 0: all.
        bool ready = false;
        int64_t start = 0, limit = 0;
        // A lighter copy: of so many bytes, or it will have about so many. done is then a part of the original.
        int64_t light = 0;
        Slim::Wish wish;
        float harm = 0; // see Slim::Now
    };

    explicit Library(std::string folder);
    ~Library(); // stops the downloads. What has arrived stays, and the next time goes on from there

    // Begins a download, or goes on with it. disk: at most so many bytes of the file stay on the disk. 0: all of them, or as
    // many as there is room for. With a limit, a complete file loses the experts that are used least; nobody may have it
    // open. Throws std::invalid_argument if there is no such model.
    void get(const std::string& id, int64_t disk = 0);
    // Makes a lighter copy, or goes on with it. It takes the place of the file, or of what has arrived of it, and nobody may
    // have that part open. Throws std::invalid_argument if there is no such model.
    void light(const std::string& id, const Slim::Wish&);
    void stop(const std::string& id);
    // Deletes a weight file, or the part of it that has arrived. file: without the folder
    void remove(const std::string& file);
    Now now(const Offer&);
    // The work on a lighter copy. False: there is none now
    bool lighter(const Offer&, Slim::Now&);
    std::string describe(); // JSON
    const Offer* find(const std::string& id) const; // by id or file, or null

    const std::string folder;
    std::vector<Offer> offers;

    // Where models are if nobody says something else: the same folder for the program and for the app.
    static std::string usual_folder();
    static std::string size(int64_t bytes); // "10.7 GB"

private:
    std::mutex lock;
    std::map<std::string, std::shared_ptr<Source>> jobs; // by file, those that were asked for
    std::map<std::string, std::unique_ptr<Slim>> slims;   // the same for lighter copies
    std::map<std::string, std::string> errors;           // of downloads that could not begin
};
} // namespace zd
