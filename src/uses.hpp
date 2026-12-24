// How much the experts of a large model are used. Old uses count less, so the numbers follow the text: half after ten
// tokens when they come one by one, later when a pass has many, since such a pass uses most experts. Of a tenth of every
// use half is left after two hundred tokens: an expert that has often been useful in this text stays a bit longer than
// one that came only once. This keeps the right experts in memory for real texts, see docs/large.md.
#pragma once
#include <cmath>
#include <vector>

namespace zd {
class Uses {
public:
    explicit Uses(size_t experts = 0) : v(experts) {}

    void add(int e, float rows) {
        v[size_t(e)].near += near * rows;
        v[size_t(e)].far += far * rows;
    }

    // A pass with so many tokens begins. New uses get larger instead of old ones smaller.
    void fade(int tokens) {
        const float n = std::pow(float(tokens), .4f);
        near *= std::exp2(n / 10);
        far *= std::exp2(n / 200);
        if (near > 1e20f || far > 1e20f) {
            for (Use& x : v) x = {x.near / near, x.far / far};
            near = far = 1;
        }
        part = .1f * near / far;
    }

    // Only for comparing them.
    float operator[](int e) const { return v[size_t(e)].near + part * v[size_t(e)].far; }

private:
    struct Use {
        float near = 0, far = 0;
    };

    std::vector<Use> v;
    float near = 1, far = 1, part = .1f;
};
} // namespace zd
