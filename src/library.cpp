// The list, and where its files are. source.cpp does the downloads.
#include "library.hpp"
#include "habits.hpp"
#include "json.hpp"
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

namespace zd {
namespace {
constexpr std::string_view CATALOGUE =
#include "models.inc"
    ;
constexpr int64_t ROOM = 300 << 20;           // bytes of the disk that stay free
constexpr int64_t SPARE_DISK = 10000000000ll; // and if the whole file has no room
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
        Offer o{word("id"), word("file"), word("url"), word("sha256"), x.get("en") ? word("en") : "", 0, 0, {}};
        const auto number = [&](const char* k) {
            const Json* v = x.get(k);
            return v ? int64_t(v->number) : 0;
        };
        o.bytes = number("bytes");
        o.experts = number("experts");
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
        Source::recover(folder + "/" + o.file, o.bytes);
        offers.push_back(std::move(o));
    }
}

Library::~Library() {
    for (auto& [file, job] : jobs) job->load(false);
}

const Offer* Library::find(const std::string& id) const {
    for (auto& o : offers)
        if (o.id == id || o.file == id) return &o;
    return nullptr;
}

void Library::get(const std::string& id, int64_t disk) {
    const Offer* const o = find(id);
    if (!o) throw std::invalid_argument("there is no model with the name " + id);
    const std::string path = folder + "/" + o->file;
    const bool whole = size_of(path) == o->bytes;
    std::lock_guard<std::mutex> g(lock);
    errors.erase(o->file);
    if (whole && (!disk || disk >= o->bytes)) return;
    try {
        if (whole) {
            jobs[o->file] = Source::shrink(path, o->url, o->bytes, o->sha, disk);
            return;
        }
        make_folder(folder);
        Source::Now before;
        const int64_t done = Source::look(path, before) ? before.done : 0, room = free_bytes(folder);
        if (room >= 0 && room < (disk ? std::min(disk, o->bytes) : o->bytes) - done + ROOM) {
            // Not for the whole file: most of a large model is enough. Other programs need the rest of the disk.
            const int64_t most = done + room - SPARE_DISK;
            if (disk || !o->experts || most < o->bytes / 4 * 3)
                throw std::runtime_error("not enough room on the disk: " + size((disk ? disk : o->bytes) - done) + " are needed, " +
                                         size(room) + " are free");
            disk = most;
        }
        auto& job = jobs[o->file];
        job = Source::make(path, o->url, o->bytes, o->sha, disk < o->bytes ? disk : 0);
        job->load(true);
    } catch (const std::exception& e) {
        jobs.erase(o->file);
        errors[o->file] = e.what();
    }
}

void Library::stop(const std::string& id) {
    const Offer* const o = find(id);
    if (!o) return;
    std::lock_guard<std::mutex> g(lock);
    errors.erase(o->file);
    if (const auto it = jobs.find(o->file); it != jobs.end()) {
        it->second->load(false);
        jobs.erase(it);
    }
}

void Library::remove(const std::string& file) {
    if (file.empty() || file[0] == '.' || file.find('/') != file.npos || file.size() < 7 || file.compare(file.size() - 6, 6, ".zdram"))
        throw std::invalid_argument("not the name of a weight file");
    stop(file);
    const std::string path = folder + "/" + file;
    Source::discard(path);
    const bool a = !unlink(path.c_str()), b = !unlink((path + ".part").c_str());
    unlink(Habits::place(path).c_str());
    if (!a && !b) throw std::invalid_argument("there is no such file, or it cannot be deleted");
}

Library::Now Library::now(const Offer& o) {
    const std::string path = folder + "/" + o.file;
    Now n;
    std::lock_guard<std::mutex> g(lock);
    if (size_of(path) == o.bytes) {
        n.state = HERE;
        n.done = o.bytes;
        n.ready = true;
        if (const auto it = errors.find(o.file); it != errors.end()) n.error = it->second; // it could not get smaller
        return n;
    }
    if (Source::Now s; Source::look(path, s)) {
        n.done = s.done;
        n.speed = s.loading ? s.speed : 0;
        n.ready = s.ready();
        n.start = s.start;
        n.limit = s.limit;
        n.error = s.error;
        n.state = s.whole ? HERE : !s.error.empty() ? FAILED : s.checking ? CHECKING : s.loading ? LOADING : s.done ? PART : NONE;
    }
    if (const auto it = errors.find(o.file); it != errors.end()) {
        n.state = FAILED;
        n.error = it->second;
    }
    return n;
}

std::string Library::describe() {
    std::string s = "{\"folder\":" + quote(folder) + ",\"free\":" + std::to_string(free_bytes(folder)) + ",\"spare\":" + std::to_string(SPARE_DISK) +
                    ",\"models\":[";
    for (auto& o : offers) {
        const Now n = now(o);
        s += (s.back() == '[' ? "{" : ",{") + o.card + ",\"state\":\"" + STATE[n.state] + "\",\"done\":" + std::to_string(n.done) +
             ",\"speed\":" + std::to_string(int64_t(n.speed)) + ",\"ready\":" + (n.ready ? "true" : "false") + ",\"start\":" +
             std::to_string(n.start) + ",\"limit\":" + std::to_string(n.limit) +
             (n.error.empty() ? "" : ",\"error\":" + quote(n.error)) + "}";
    }
    return s + "]}";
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
