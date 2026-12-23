// How much the experts of a large model are used. Old uses count less, so the numbers follow the text.
#pragma once
#include <cmath>
#include <vector>

namespace zd {
class Uses {
public:
    static constexpr float HALF = 256; // tokens after which a use counts half

    explicit Uses(size_t experts = 0) : v(experts) {}

    void add(int e, float rows) { v[size_t(e)] += unit * rows; }

    // So many tokens have passed. New uses get larger instead of old ones smaller.
    void fade(int tokens) {
        unit *= std::exp2(float(tokens) / HALF);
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
