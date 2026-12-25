// How much the experts of a large model are used. Old uses count less, so the numbers follow the text: half after eight
// tokens when they come one by one, later when a pass has many, since such a pass uses most experts. A longer memory helps a
// little as long as a text stays the same, and costs much more when the subject changes, see docs/large.md.
#pragma once
#include <cmath>
#include <vector>

namespace zd {
class Uses {
public:
    // Old uses count half after so many single tokens.
    explicit Uses(size_t experts = 0, float half = 8) : v(experts), half_(half) {}

    void add(int e, float rows) { v[size_t(e)] += unit * rows; }

    // A pass with so many tokens begins. New uses get larger instead of old ones smaller.
    void fade(int tokens) {
        unit *= std::exp2(std::pow(float(tokens), .7f) / half_);
        if (unit > 1e20f) {
            for (float& x : v) x /= unit;
            unit = 1;
        }
    }

    // Only for comparing them.
    float operator[](int e) const { return v[size_t(e)]; }

    // As a number of uses.
    float now(int e) const { return v[size_t(e)] / unit; }

private:
    std::vector<float> v;
    float half_, unit = 1;
};
} // namespace zd
