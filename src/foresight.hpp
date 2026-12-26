// How good are the forecasts of the experts?
//
// Before a layer, its router and those of the next layers say from the state that is there now which experts a token will ask.
// Until then the state changes. A part of that change is the same for all tokens: the mean of what the forecasts have missed,
// which is learned here for every layer and distance. What is left is chance, and its usual size says how sure a forecast is: an
// expert whose score is above the limit by twice this size is nearly always asked, one right at the limit every second time.
// All this decides only what is read early, never a result.
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <utility>
#include <vector>

namespace zd {
class Foresight {
public:
    static constexpr int FAR = 3; // so many layers are looked at

    void shape(int layers, int experts) {
        wide = size_t(experts);
        note.resize(size_t(layers * FAR));
        score.assign(note.size() * wide * 2, 0);
    }

    size_t bytes() const { return (score.size() + wide) * sizeof(float) + note.size() * sizeof(Note); }

    // What to add to the scores that are foreseen for a layer, `ahead` layers before.
    const float* missed(int layer, int ahead) const { return at(layer, ahead); }

    // These scores were foreseen, what is missed is in them.
    void tell(int layer, int ahead, const float* v) {
        std::copy_n(v, wide, at(layer, ahead) + wide);
        note[size_t(layer * FAR + ahead)].told = true;
    }

    // And these are the real ones.
    void learn(int layer, const float* real) {
        best.clear();
        for (int i = 0; i < FAR; i++) {
            Note& o = note[size_t(layer * FAR + i)];
            if (!std::exchange(o.told, false)) continue;
            if (best.empty()) { // only the errors of scores that are near the limit or above it matter
                best.assign(real, real + wide);
                std::nth_element(best.begin(), best.begin() + CLOSE - 1, best.end(), std::greater<>());
            }
            float *m = at(layer, i), square = 0, rate = 1.f / float(std::min(++o.count, SLOW));
            const float *t = m + wide, least = best[CLOSE - 1];
            for (size_t e = 0; e < wide; e++) {
                const float d = real[e] - t[e];
                square += real[e] >= least ? d * d : 0;
                m[e] += rate * d;
            }
            o.error += rate * (std::sqrt(square / CLOSE) - o.error);
        }
    }

    // How sure it is that a score which was foreseen to be this much above the limit will be there.
    float sure(int layer, int ahead, float above) const {
        const Note& o = note[size_t(layer * FAR + ahead)];
        return o.count < 2 ? above > 0 ? 9.f : 0.f : above / std::max(o.error, 1e-6f);
    }

private:
    static constexpr int CLOSE = 10, SLOW = 8;
    struct Note {
        float error = 0; // root of the mean square
        int count = 0;
        bool told = false;
    };
    float* at(int layer, int ahead) { return score.data() + size_t(layer * FAR + ahead) * 2 * wide; }
    const float* at(int layer, int ahead) const { return score.data() + size_t(layer * FAR + ahead) * 2 * wide; }

    size_t wide = 0;
    std::vector<Note> note;
    std::vector<float> score, best; // for every layer and distance: what is missed, what was told
};
} // namespace zd
