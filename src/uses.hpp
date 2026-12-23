// How much the experts of a large model are used. Old uses count less, so the numbers follow the text: half after ten
// tokens when they come one by one, later when a pass has many, since such a pass uses most experts. This keeps the
// right experts in memory for real texts, see docs/large.md.
#pragma once
#include <cmath>
#include <vector>

namespace zd {
class Uses {
public:
    explicit Uses(size_t experts = 0) : v(experts) {}

    void add(int e, float rows) { v[size_t(e)] += unit * rows; }

    // A pass with so many tokens begins. New uses get larger instead of old ones smaller.
    void fade(int tokens) {
        unit *= std::exp2(std::pow(float(tokens), .4f) / 10);
        if (unit < 1e20f) return;
        for (float& x : v) x /= unit;
        unit = 1;
    }

    float operator[](int e) const { return v[size_t(e)]; }

private:
    std::vector<float> v;
    float unit = 1;
};
} // namespace zd
