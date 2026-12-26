// Which experts of a large model this computer uses. After a few hundred tokens this tells much better than the model itself
// which ones will be needed: they are in memory before somebody asks, and they stay on a disk that has no room for all of them.
// A small file next to the model keeps a number for every expert, and nothing else.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

namespace zd {
class Habits {
public:
    static constexpr float USUAL = 300; // what the model says counts like so many tokens

    static std::string place(const std::string& model) { return model + ".uses"; }

    // model: path of the weight file, which has so many bytes.
    Habits(const std::string& model, int64_t bytes, size_t experts) : path(place(model)), size(bytes), uses(experts) { load(before); }

    void add(int e, float rows) { uses[size_t(e)] += rows; }
    void pass(int n) { tokens += n; }

    // So many tokens are known from earlier times.
    float known() const { return float(before.tokens); }
    // The part of all tokens that take an expert. general: what the model says about it.
    float share(int e, float general) const {
        return ((before.uses.empty() ? 0 : before.uses[size_t(e)]) + USUAL * general) / (known() + USUAL);
    }

    // The part of the tokens known from earlier times that has taken an expert.
    float own(int e) const { return before.tokens > 0 ? float(before.uses[size_t(e)] / before.tokens) : 0; }

    // Adds what has been used since then. Another program may have done the same. A folder that cannot be written has none.
    void save() {
        if (tokens < 1) return;
        load(before);
        before.uses.resize(uses.size());
        const float left = float(std::exp2(-tokens / HALF));
        for (size_t i = 0; i < uses.size(); i++) before.uses[i] = before.uses[i] * left + uses[i];
        before.tokens = before.tokens * left + tokens;
        tokens = 0;
        uses.assign(uses.size(), 0);
        const std::string other = path + ".new";
        const int f = open(other.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (f < 0) return;
        const Head h = head();
        const size_t n = uses.size() * sizeof(float);
        const bool good = write(f, &h, sizeof h) == ssize_t(sizeof h) && write(f, before.uses.data(), n) == ssize_t(n);
        if (close(f) || !good || std::rename(other.c_str(), path.c_str())) unlink(other.c_str());
    }

private:
    static constexpr double HALF = 30000; // tokens: after so many an old use counts half

    struct Head {
        char magic[8];
        int64_t bytes, experts;
        double tokens;
    };

    struct Known {
        double tokens = 0;
        std::vector<float> uses;
    };

    Head head() const {
        Head h{{'Z', 'D', 'U', 'S', 'E', 'S', '0', '1'}, size, int64_t(uses.size()), before.tokens};
        return h;
    }

    void load(Known& k) const {
        k = {};
        const int f = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (f < 0) return;
        Head h{}, mine = head();
        std::vector<float> x(uses.size());
        const size_t n = x.size() * sizeof(float);
        bool good = read(f, &h, sizeof h) == ssize_t(sizeof h) && !std::memcmp(&h, &mine, offsetof(Head, tokens)) &&
                    h.tokens > 0 && h.tokens < 1e9 && read(f, x.data(), n) == ssize_t(n);
        for (float v : x) good = good && v >= 0 && v < 1e9f;
        close(f);
        if (good) k = {h.tokens, std::move(x)};
    }

    const std::string path;
    const int64_t size;
    double tokens = 0;       // of this time
    std::vector<float> uses; // and how many of them have taken every expert
    Known before;
};
} // namespace zd
