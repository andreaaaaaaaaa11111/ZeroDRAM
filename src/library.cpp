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

void Library::light(const std::string& id, const Slim::Wish& wish) {
    const Offer* const o = find(id);
    if (!o) throw std::invalid_argument("there is no model with the name " + id);
    if (!o->experts) throw std::invalid_argument("only a model with experts can get lighter");
    const std::string path = folder + "/" + o->file;
    std::lock_guard<std::mutex> g(lock);
    errors.erase(o->file);
    slims.erase(o->file);
    jobs.erase(o->file);
    try {
        make_folder(folder);
        const bool whole = size_of(path) == o->bytes;
        // What is here of the copy, and what a download has left, which leaves the disk while the copy grows.
        struct stat s;
        int64_t here = stat(Slim::place(path).c_str(), &s) ? 0 : int64_t(s.st_blocks) * 512;
        if (Source::Now n; !whole && Source::look(path, n)) here += n.done;
        if (const int64_t room = free_bytes(folder); room >= 0 && room < wish.bytes - here + ROOM)
            throw std::runtime_error("not enough room on the disk: " + size(wish.bytes - here) + " are needed, " + size(room) + " are free");
        slims[o->file] = std::make_unique<Slim>(path, whole ? path : "", o->url, o->bytes, wish);
    } catch (const std::exception& e) { errors[o->file] = e.what(); }
}

bool Library::lighter(const Offer& o, Slim::Now& out) {
    std::lock_guard<std::mutex> g(lock);
    const auto it = slims.find(o.file);
    if (it == slims.end()) return false;
    out = it->second->now();
    return true;
}

void Library::stop(const std::string& id) {
    const Offer* const o = find(id);
    if (!o) return;
    std::lock_guard<std::mutex> g(lock);
    errors.erase(o->file);
    slims.erase(o->file);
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
    const bool a = !unlink(path.c_str()), b = !unlink((path + ".part").c_str()), c = !unlink(Slim::place(path).c_str());
    unlink(Habits::place(path).c_str());
    if (!a && !b && !c) throw std::invalid_argument("there is no such file, or it cannot be deleted");
}

Library::Now Library::now(const Offer& o) {
    const std::string path = folder + "/" + o.file;
    Now n;
    std::lock_guard<std::mutex> g(lock);
    if (const auto it = errors.find(o.file); it != errors.end()) n.error = it->second;
    const auto slim = slims.find(o.file);
    Slim::Now s;
    if (slim != slims.end()) s = slim->second->now();
    if (s.whole) slims.erase(slim);
    const int64_t here = size_of(path);
    if (Slim::Now m; here > 0 && here != o.bytes && !s.working && Slim::ready(path, m) && m.bytes == o.bytes) {
        n.state = HERE;
        n.done = n.light = here;
        n.wish = m.wish;
        n.harm = m.harm;
        n.ready = true;
        return n;
    }
    if (!s.whole && ((slim != slims.end() && s.bytes) || Slim::look(path, s))) {
        n.state = s.working ? LOADING : !s.error.empty() || !n.error.empty() ? FAILED : PART;
        n.done = s.done;
        n.speed = s.working ? s.speed : 0;
        n.dry = s.dry;
        n.light = s.wish.bytes;
        n.wish = s.wish;
        if (!s.error.empty()) n.error = s.error;
        n.ready = here == o.bytes;
        return n;
    }
    if (here == o.bytes) {
        n.state = HERE;
        n.done = o.bytes;
        n.ready = true;
        return n; // with an error: it could not get smaller
    }
    if (Source::Now p; Source::look(path, p)) {
        n.done = p.done;
        n.speed = p.loading ? p.speed : 0;
        n.dry = p.dry;
        n.ready = p.ready();
        n.start = p.start;
        n.limit = p.limit;
        n.error = p.error;
        n.state = p.whole ? HERE : !p.error.empty() ? FAILED : p.checking ? CHECKING : p.loading ? LOADING : p.done ? PART : NONE;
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
             std::to_string(n.start) + ",\"limit\":" + std::to_string(n.limit) + (Kinds::known(o.bytes) ? ",\"subjects\":true" : "");
        if (n.light) {
            s += ",\"copy\":" + std::to_string(n.light) + ",\"kinds\":[";
            for (size_t k = 0; k < Kinds::names().size(); k++)
                if (n.wish.kind[k] > 0) s += (s.back() == '[' ? "" : ",") + quote(Kinds::names()[k]);
            s += "]";
        }
        s += (n.dry ? ",\"dry\":true" : "") + (n.error.empty() ? "" : ",\"error\":" + quote(n.error)) + "}";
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
