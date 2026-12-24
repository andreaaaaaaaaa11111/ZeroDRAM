// Downloads are done by the program curl, so nothing here has to know about encryption. A file has its name only when it is
// complete and its checksum is right. Until then it is FILE.part.
#include "library.hpp"
#include "child.hpp"
#include "host.hpp"
#include "json.hpp"
#include "sha.hpp"
#include <cerrno>
#include <cstdlib>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

namespace zd {
namespace {
constexpr std::string_view CATALOGUE =
#include "models.inc"
    ;
constexpr int64_t ROOM = 300 << 20; // bytes of the disk that stay free
constexpr int TRIES = 6;            // without any progress
const char* const STATE[] = {"none", "part", "here", "checking", "loading", "failed"};

// -1: there is no such file.
int64_t size_of(const std::string& path) {
    struct stat s;
    return stat(path.c_str(), &s) || !S_ISREG(s.st_mode) ? -1 : int64_t(s.st_size);
}

int64_t free_bytes(const std::string& folder) {
    struct statvfs s;
    return statvfs(folder.c_str(), &s) ? -1 : int64_t(s.f_bavail) * int64_t(s.f_frsize);
}

void make_folder(const std::string& path) {
    for (size_t at = 1; at != path.npos;) {
        at = path.find('/', at);
        const std::string part = path.substr(0, at);
        if (mkdir(part.c_str(), 0755) && errno != EEXIST && errno != EISDIR && errno != EROFS)
            throw std::runtime_error("cannot make the folder " + part);
        if (at != path.npos) at++;
    }
}

bool begins(const std::string& s, const char* with) { return !s.compare(0, std::strlen(with), with); }
} // namespace

std::string Library::size(int64_t b) {
    char s[32];
    const bool large = b >= 999500000;
    std::snprintf(s, sizeof s, large ? "%.1f GB" : "%.0f MB", double(b) / (large ? 1e9 : 1e6));
    return s;
}

struct Library::Job {
    const Offer& offer;
    std::atomic<bool> quit{false};
    std::mutex lock;
    Now now;
    std::thread thread;

    explicit Job(const Offer& o) : offer(o) {}

    void tell(State s, int64_t done, double speed = 0) {
        std::lock_guard<std::mutex> g(lock);
        now.state = s;
        now.done = done;
        now.speed = speed;
    }
};

Library::Library(std::string f) : folder(std::move(f)) {
    std::string text(CATALOGUE);
    if (const char* other = std::getenv("ZERODRAM_MODELS")) {
        std::ifstream in(other);
        std::ostringstream s;
        s << in.rdbuf();
        if (!in) throw std::runtime_error("cannot read the list of models " + std::string(other));
        text = s.str();
    }
    const Json all = Json::parse(text), *const list = all.get("models");
    if (!list || list->type != Json::LIST) throw std::runtime_error("the list of models is damaged");
    for (auto& x : list->list) {
        const auto word = [&](const char* k) {
            const Json* v = x.get(k);
            if (!v || v->type != Json::TEXT || v->text.empty()) throw std::runtime_error("a model of the list has no " + std::string(k));
            return v->text;
        };
        Offer o{word("id"), word("file"), word("url"), word("sha256"), x.get("en") ? word("en") : "", 0, {}};
        const Json* n = x.get("bytes");
        o.bytes = n ? int64_t(n->number) : 0;
        const bool here = begins(o.url, "http://127.0.0.1:") || begins(o.url, "http://localhost:");
        if (o.bytes <= 0 || o.sha.size() != 64 || (!here && !begins(o.url, "https://")) || o.file.find('/') != o.file.npos ||
            o.file[0] == '.' || o.file.size() < 7 || o.file.compare(o.file.size() - 6, 6, ".zdram"))
            throw std::runtime_error("the entry of " + o.id + " in the list of models is damaged");
        for (size_t i = 0; i < x.keys.size(); i++) {
            const Json& v = x.list[i];
            char s[32];
            std::snprintf(s, sizeof s, "%.17g", v.number);
            if (v.type == Json::TEXT || v.type == Json::NUMBER)
                o.card += (o.card.empty() ? "" : ",") + quote(x.keys[i]) + ":" + (v.type == Json::TEXT ? quote(v.text) : s);
        }
        offers.push_back(std::move(o));
    }
}

Library::~Library() {
    for (auto& j : jobs) j->quit = true;
    for (auto& j : jobs)
        if (j->thread.joinable()) j->thread.join();
}

const Offer* Library::find(const std::string& id) const {
    for (auto& o : offers)
        if (o.id == id || o.file == id) return &o;
    return nullptr;
}

void Library::get(const std::string& id) {
    const Offer* const o = find(id);
    if (!o) throw std::invalid_argument("there is no model with the name " + id);
    if (const State s = now(*o).state; s == HERE || s == CHECKING || s == LOADING) return;
    std::lock_guard<std::mutex> g(lock);
    for (auto it = jobs.begin(); it != jobs.end(); ++it)
        if (&(*it)->offer == o) {
            (*it)->quit = true;
            if ((*it)->thread.joinable()) (*it)->thread.join();
            jobs.erase(it);
            break;
        }
    jobs.push_back(std::make_unique<Job>(*o));
    Job& j = *jobs.back();
    j.tell(CHECKING, 0);
    j.thread = std::thread([this, &j] {
        try {
            work(j);
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> g(j.lock);
            j.now.state = FAILED;
            j.now.speed = 0;
            j.now.error = e.what();
        }
    });
}

void Library::stop(const std::string& id) {
    const Offer* const o = find(id);
    std::lock_guard<std::mutex> g(lock);
    for (auto it = jobs.begin(); it != jobs.end(); ++it)
        if (&(*it)->offer == o) {
            (*it)->quit = true;
            if ((*it)->thread.joinable()) (*it)->thread.join();
            jobs.erase(it);
            return;
        }
}

void Library::remove(const std::string& file) {
    if (file.empty() || file[0] == '.' || file.find('/') != file.npos || file.size() < 7 || file.compare(file.size() - 6, 6, ".zdram"))
        throw std::invalid_argument("not the name of a weight file");
    stop(file);
    const std::string path = folder + "/" + file;
    const bool a = !unlink(path.c_str()), b = !unlink((path + ".part").c_str());
    if (!a && !b) throw std::invalid_argument("there is no such file, or it cannot be deleted");
}

Library::Now Library::now(const Offer& o) {
    {
        std::lock_guard<std::mutex> g(lock);
        for (auto& j : jobs)
            if (&j->offer == &o) {
                std::lock_guard<std::mutex> k(j->lock);
                if (j->now.state != HERE && j->now.state != NONE) return j->now;
            }
    }
    Now n;
    if (size_of(folder + "/" + o.file) == o.bytes)
        n = {HERE, o.bytes, 0, {}};
    else if (const int64_t part = size_of(folder + "/" + o.file + ".part"); part > 0)
        n = {PART, part, 0, {}};
    return n;
}

std::string Library::describe() {
    std::string s = "{\"folder\":" + quote(folder) + ",\"free\":" + std::to_string(free_bytes(folder)) + ",\"models\":[";
    for (auto& o : offers) {
        const Now n = now(o);
        s += (s.back() == '[' ? "{" : ",{") + o.card + ",\"state\":\"" + STATE[n.state] + "\",\"done\":" + std::to_string(n.done) +
             ",\"speed\":" + std::to_string(int64_t(n.speed)) + (n.error.empty() ? "" : ",\"error\":" + quote(n.error)) + "}";
    }
    return s + "]}";
}

void Library::work(Job& job) {
    const Offer& o = job.offer;
    const std::string path = folder + "/" + o.file, part = path + ".part";
    make_folder(folder);

    struct File {
        const std::string& path;
        int n;

        ~File() {
            if (n < 0) return;
            if (!lseek(n, 0, SEEK_END)) unlink(path.c_str()); // nothing has arrived
            close(n);
        }
    } f{part, open(part.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644)};

    if (f.n < 0) throw std::runtime_error("cannot write to the folder " + folder);
    if (flock(f.n, LOCK_EX | LOCK_NB)) throw std::runtime_error("another program is downloading this model");
    std::vector<uint8_t> block(1 << 20);
    Sha sha;
    int64_t done = 0;
    const auto again = [&] { // from the beginning
        if (ftruncate(f.n, 0)) throw std::runtime_error("cannot write to the disk");
        sha = Sha();
        done = 0;
    };
    // What has arrived earlier goes into the checksum as well.
    if (lseek(f.n, 0, SEEK_END) > o.bytes) again();
    for (ssize_t k; !job.quit && (k = pread(f.n, block.data(), block.size(), done)) != 0; job.tell(CHECKING, done)) {
        if (k < 0) throw std::runtime_error("cannot read " + part);
        sha.add(block.data(), size_t(k));
        done += k;
    }
    if (const int64_t room = free_bytes(folder); room >= 0 && room < o.bytes - done + ROOM)
        throw std::runtime_error("not enough room on the disk: " + size(o.bytes - done) + " are needed, " + size(room) + " are free");
    std::deque<std::pair<double, int64_t>> times{{zd::now(), done}};
    for (int tries = 0; done < o.bytes && !job.quit;) {
        job.tell(LOADING, done);
        const int64_t before = done;
        Child curl({"curl", "-q", "--fail", "--location", "--max-redirs", "8", "--silent", "--show-error", "--connect-timeout", "20",
                    "--speed-limit", "1", "--speed-time", "45", "--proto", begins(o.url, "https:") ? "=https" : "=http", "--user-agent",
                    "zerodram/" ZD_VERSION, "--continue-at", std::to_string(done), "--output", "-", "--url", o.url});
        for (;;) {
            if (job.quit) break;
            const ssize_t k = curl.read(reinterpret_cast<char*>(block.data()), block.size(), .25);
            if (!k) break;
            if (k > 0) {
                if (done + k > o.bytes) throw std::runtime_error("the server sent more than expected");
                for (ssize_t at = 0; at < k;) {
                    const ssize_t w = pwrite(f.n, block.data() + at, size_t(k - at), done + at);
                    if (w < 0 && errno != EINTR)
                        throw std::runtime_error(errno == ENOSPC ? "the disk is full" : "cannot write to the disk");
                    at += std::max<ssize_t>(w, 0);
                }
                sha.add(block.data(), size_t(k));
                done += k;
            }
            const double t = zd::now();
            if (t > times.back().first + .5) {
                times.emplace_back(t, done);
                if (times.size() > 12) times.pop_front();
            }
            const auto& a = times.front();
            job.tell(LOADING, done, t > a.first + .2 ? double(done - a.second) / (t - a.first) : 0);
        }
        if (job.quit) curl.stop();
        const int result = curl.wait();
        if (job.quit || done == o.bytes) break;
        if (result == 33 && done) { // this server cannot begin in the middle
            again();
            continue;
        }
        tries = done > before ? 1 : tries + 1;
        std::string why = curl.words.substr(0, curl.words.find('\n'));
        if (begins(why, "curl: ")) why.erase(0, 6);
        if (result == 22 || tries >= TRIES)
            throw std::runtime_error("the download has stopped" + (why.empty() ? "" : ": " + why));
        for (int i = 0; i < 5 << tries && !job.quit; i++) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        times.assign(1, {zd::now(), done});
    }
    if (done < o.bytes) return job.tell(NONE, 0); // stopped: the file says how much is there
    job.tell(CHECKING, done);
    uint8_t d[32];
    char hex[65];
    sha.end(d);
    for (int i = 0; i < 32; i++) std::snprintf(hex + 2 * i, 3, "%02x", d[i]);
    if (o.sha != hex) {
        unlink(part.c_str());
        throw std::runtime_error("the file has arrived damaged and was deleted: its checksum is wrong");
    }
    if (fsync(f.n) || rename(part.c_str(), path.c_str())) throw std::runtime_error("cannot write to the disk");
    job.tell(HERE, done);
}

std::string Library::usual_folder() {
    if (const char* f = std::getenv("ZERODRAM_FOLDER"); f && *f) return f;
    const char* const home = std::getenv("HOME");
    if (!home || !*home) return "models";
#if defined(__APPLE__)
    return std::string(home) + "/Library/Application Support/ZeroDRAM/models";
#else
    const char* const data = std::getenv("XDG_DATA_HOME");
    return (data && *data ? std::string(data) : std::string(home) + "/.local/share") + "/zerodram/models";
#endif
}
} // namespace zd
