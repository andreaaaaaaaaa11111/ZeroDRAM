// See host.hpp.
#include "host.hpp"
#include "cipher.hpp"
#include "experts.hpp"
#include "json.hpp"
#include "source.hpp"
#include <algorithm>
#include <cstdio>
#include <dirent.h>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>

namespace zd {
namespace {
constexpr int64_t OWN = 3000000; // code, stacks, heap

// 0: there is none, or it cannot be used yet.
int64_t file_size(const std::string& path) {
    struct stat s;
    if (!stat(path.c_str(), &s)) return S_ISREG(s.st_mode) ? int64_t(s.st_size) : 0;
    Source::Now now; // it is still on its way
    return Source::look(path, now) && now.ready() ? now.bytes : 0;
}

// Do all weights go to a GPU? Only those of large models do, the newer ones leave it a part of their experts.
bool travels(const std::string& path) {
    Header h{};
    std::ifstream f(path, std::ios::binary);
    return f.read(reinterpret_cast<char*>(&h), sizeof h) && h.kind == 2;
}
} // namespace

const char* const POWER_NAME[3] = {"full", "auto", "cool"};

int power_named(const std::string& name) {
    const int i = int(std::find(POWER_NAME, POWER_NAME + 3, name) - POWER_NAME);
    need(i < 3, "power must be full, auto or cool");
    return i;
}

const char* const KIND_NAME[5] = {"exact", "compact", "large", "deep", "hybrid"};

int64_t installed() {
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    return pages > 0 && page > 0 ? int64_t(pages) * page : 0;
}

Host::Host(const Settings& s, int talks) : settings(s) {
    Settings& a = settings;
    zd_power(a.power);
    if (const int64_t half = installed() / 2; !a.memory && half && file_size(a.model) > half && (a.gpu < 0 || !travels(a.model))) {
        a.memory = half;
        a.ram |= !Cipher::usable();
        chosen = true;
    }
    const int flags = (a.memory && !a.ram && a.gpu < 0 ? ZD_DISK : 0) | (a.local ? ZD_LOCAL : 0) | (a.learn ? ZD_LEARN : 0);
    int64_t large = a.memory ? std::max<int64_t>(1, a.memory - OWN) : 0, small = 0;
    // What is left goes to the draft model first, which reads its weights for every token of a guess.
    if (large && !a.draft.empty()) {
        const int64_t x = least_memory(a.model.c_str(), a.threads, flags, talks);
        need(x >= 0, zd_error());
        const int64_t y = least_memory(a.draft.c_str(), a.threads, flags, talks);
        need(y >= 0, zd_error());
        small = y + std::max<int64_t>(0, std::min<int64_t>(large - x - y, file_size(a.draft)));
        large = std::max<int64_t>(1, large - small);
    }
    const auto load = [&](const std::string& path, int64_t limit, int gpu) {
        Handle h(open_model(path.c_str(), a.threads, flags, limit, talks, gpu, a.gpu_memory), zd_close);
        need(h != nullptr, zd_error());
        return h;
    };
    const double start = now();
    model = load(a.model, large, a.gpu);
    opening = now() - start;
    if (a.skip > 0) need(!zd_skip(model.get(), float(a.skip)), zd_error());
    if (a.prefer > 0) need(!zd_prefer(model.get(), float(a.prefer)), zd_error());
    if (a.rough > 0) need(!zd_rough(model.get(), float(a.rough)), zd_error());
    if (!a.draft.empty()) draft = load(a.draft, small, -1); // a small model computes on the CPU
    least = OWN + model->least + (draft ? draft->least : 0);
    if (a.memory && model->feed) a.memory = std::max(a.memory, least);
    const size_t slash = a.model.rfind('/');
    name = slash == std::string::npos ? a.model : a.model.substr(slash + 1);
    if (const size_t e = name.rfind(".zdram"); e != std::string::npos && e) name.resize(e);
}

void Host::work() {
    need(model->text.ready(), "the weight file has no tokenizer");
    scheduler = std::make_unique<Scheduler>(model.get(), settings.limits, draft.get());
}

void Host::close() {
    scheduler.reset();
    draft.reset();
    model.reset();
}

double weights(const zd_model& m) {
    const Header& h = m.h;
    if (m.shape) {
        // Not the numbers of a table of n-grams.
        double n = double(h.dim) * (double(h.vocab) * 2 + 3 * double(h.hidden) * double(h.layers * (h.experts + 1)));
        const auto add = [&](const Matrix& w) { n += double(w.t.k) * double(w.t.panels) * R; };
        for (const DeepLayer& l : m.deep) {
            for (const Matrix& w : l.m) add(w);
            n += double(h.dim) * 2 * 4 * 24;
        }
        for (const HybridLayer& l : m.hybrid)
            for (const Matrix& w : l.m) add(w);
        for (const Matrix& w : m.tail.m) add(w);
        return n;
    }
    const double heads = double((h.heads + h.kv) * (h.kind == 2 ? h.head : int64_t(HD))), E = double(h.experts);
    return double(h.dim) * double(h.vocab) * (h.first.tree ? 2 : 1) +
           double(h.layers) * double(h.dim) * (2 * heads + 3 * double(h.hidden) * (E > 0 ? E : 1) + E);
}

int64_t footprint(const zd_model* m) { return footprint() + (m->store ? int64_t(m->store->outside()) : 0); }

int64_t footprint_peak(const zd_model* m) {
#ifndef __APPLE__
    if (!m->feed) return -1; // it counts what is in memory of the weight file, too
#endif
    return std::max(footprint_peak(), m->store ? m->store->mostly() : 0);
}

static std::string number(const char* key, int64_t x) { return std::string("\"") + key + "\":" + std::to_string(x); }

std::string memory_and_work(Host& h) {
    int64_t v[12], d[12] = {};
    zd_model* m = h.model.get();
    zd_stats(m, v);
    if (h.draft) zd_stats(h.draft.get(), d);
    const auto t = h.scheduler->totals();
    const auto n = number;
    return "\"memory\":{" + n("process", footprint(m)) + "," + n("process_peak", footprint_peak(m)) + "," +
           n("returned", m->store ? int64_t(m->store->returned()) : 0) + "," +
           n("weights_file", v[0] + d[0]) + "," + n("weights_held", v[5] + d[5]) + "," + n("conversations", t.cache) +
           "," + n("conversations_on_disk", t.filed) + "," + n("scratch_reserved", v[1] + d[1]) + "," + n("gpu", v[10]) +
           "},\"sessions\":{" + n("open", t.sessions) + "," + n("active", t.active) + "," + n("waiting", t.waiting) +
           "},\"work\":{" + n("answers", t.answers) + "," + n("tokens", t.written) + "," + n("passes", t.passes) + "," +
           n("guessed", t.guessed) + "," + n("right", t.right) + "," + n("drafted", t.drafted) + "," +
           n("drafted_right", t.drafted_right) + "," + n("reused", t.reused) + "," + n("experts", v[8]) + "," +
           n("experts_read", v[9]) + "," + n("bytes_read", zd_moved(m) + (h.draft ? zd_moved(h.draft.get()) : 0)) + "," +
           n("millijoules", int64_t(Power::joules() * 1e3)) + "}";
}

std::string describe(const zd_model& m, const std::string& file) {
    const Header& h = m.h;
    const auto n = number;
    char share[32];
    std::snprintf(share, sizeof share, "%.4g", double(h.share));
    return "{\"file\":" + quote(file) + ",\"kind\":\"" + KIND_NAME[h.kind] + "\",\"storage\":\"" +
           (h.storage ? "coded" : "plain") + "\"," + n("bytes", h.bytes) + "," + n("weights", int64_t(weights(m))) + "," +
           n("layers", h.layers) + "," + n("dim", h.dim) + "," + n("experts", h.experts + m.shared) + "," + n("top", h.top + m.shared) +
           ",\"share\":" + share + "," + n("vocab", h.vocab) + "," + n("positions", h.positions) +
           ",\"tokenizer\":" + (m.text.ready() ? "true" : "false") + "," + n("guesses", m.guesses.entries) +
           ",\"thoughts\":\"" + (m.text.choice() ? "choice" : m.text.thinks() ? "own" : "none") +
           "\",\"note\":" + (m.note.empty() ? "null" : m.note) + "}";
}

std::vector<Found> weight_files(const std::string& folder) {
    std::vector<Found> v;
    if (DIR* d = opendir(folder.empty() ? "." : folder.c_str())) {
        while (const dirent* e = readdir(d)) {
            std::string f = e->d_name;
            if (f.size() > 5 && !f.compare(f.size() - 5, 5, ".part")) f.resize(f.size() - 5);
            if (f.size() < 7 || f[0] == '.' || f.compare(f.size() - 6, 6, ".zdram")) continue;
            if (const int64_t n = file_size((folder.empty() ? "" : folder + "/") + f)) v.push_back({f, n});
        }
        closedir(d);
    }
    std::sort(v.begin(), v.end(), [](const Found& a, const Found& b) { return a.file < b.file; });
    return v;
}
} // namespace zd
