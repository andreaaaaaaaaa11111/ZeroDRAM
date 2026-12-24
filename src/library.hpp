// The models that can be downloaded, and the downloads.
#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace zd {
struct Offer {
    std::string id, file, url, sha; // sha: SHA-256 of the file
    std::string about;              // a sentence in English
    int64_t bytes = 0;
    std::string card; // the whole entry of the catalogue, as JSON without the braces
};

class Library {
public:
    enum State { NONE, PART, HERE, CHECKING, LOADING, FAILED }; // NONE: not on this computer. PART: some of it is

    struct Now {
        State state = NONE;
        int64_t done = 0;
        double speed = 0; // bytes per second
        std::string error;
    };

    explicit Library(std::string folder);
    ~Library(); // stops the downloads. What has arrived stays, and the next time goes on from there

    // Begins a download, or goes on with it. Throws std::invalid_argument if there is no such model.
    void get(const std::string& id);
    void stop(const std::string& id);
    // Deletes a weight file, or the part of it that has arrived. file: without the folder
    void remove(const std::string& file);
    Now now(const Offer&);
    std::string describe(); // JSON
    const Offer* find(const std::string& id) const; // by id or file, or null

    const std::string folder;
    std::vector<Offer> offers;

    // Where models are if nobody says something else: the same folder for the program and for the app.
    static std::string usual_folder();
    static std::string size(int64_t bytes); // "10.7 GB"

private:
    struct Job;

    void work(Job&);

    std::mutex lock;
    std::vector<std::unique_ptr<Job>> jobs; // one for every offer that was asked for
};
} // namespace zd
