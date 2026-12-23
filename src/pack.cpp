// Offline part: writes weight trees, the inverse of the readers in neon.cpp. The formats are described in kernels.hpp.
#include "kernels.hpp"
#include "lanes.hpp"
#include "zerodram.h"
#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>
using namespace zd;

namespace {
struct Digits {
    int group, digit;
    int16_t v[4 * R]; // [column][input]
};

// Bytes, or only their number.
struct Out {
    uint8_t* p;
    int64_t n = 0;

    void put(const void* x, size_t b) {
        if (p) std::memcpy(p + n, x, b);
        n += int64_t(b);
    }

    void align() {
        while (n % 16) put("", 1);
    }
};

template <int B> void raw(const uint8_t* v, Out& o) {
    uint8x16_t x[8];
    uint8_t t[16 * B];
    for (int j = 0; j < 8; j++) x[j] = vld1q_u8(v + 16 * j);
    pack<B>(x, t);
    o.put(t, sizeof t);
}

void raw(int b, const uint8_t* v, Out& o) {
    width(b, [&]<int B>() { raw<B>(v, o); });
}

int magnitude(int v) { return v < 0 ? ~v : v; }

int peak(const int16_t* v) {
    int m = 0;
    for (int i = 0; i < 4 * R; i++) m = std::max(m, magnitude(v[i]));
    return m;
}

// Width of a number in two's complement.
int bits(int m) {
    int b = 1;
    while (m >> (b - 1)) b++;
    return b;
}

struct Prefix {
    uint32_t code[SHAPES][256];
    uint8_t len[SHAPES][256];
};
} // namespace

// w [k][n]. flags: 1 coded storage, 2 trellis integers (compact files). top: offset of 8-bit blocks in exact files.
// lengths [SHAPES][256], classes [16]: see Codes. side [n/32][lead]: bytes to put before every panel. The tree starts
// at offset `base` of the file, dir receives its panels. Returns the size, or -1 if a value does not fit. out may be
// NULL. counts [16][256]: symbols per class.
extern "C" int64_t zd_pack(const int16_t* w, int k, int n, int flags, int top, const uint8_t* lengths,
                           const uint8_t* classes, const uint8_t* side, int lead, int64_t base, uint8_t* out, void* dir,
                           int64_t* counts) {
    const bool coded = flags & 1, trellis = flags & 2;
    const int groups = k / 4;
    if (base % 16 || k % 4 || n % R || groups > GROUPS || lead % 16) return -1;
    Out o{out};
    std::unique_ptr<Prefix> prefix;
    if (coded) {
        prefix.reset(new Prefix);
        std::vector<uint32_t> table(size_t(SHAPES) << CODE);
        if (!tree_table(lengths, table.data())) return -1;
        std::memcpy(prefix->len, lengths, sizeof prefix->len);
        for (int s = 0; s < SHAPES; s++)
            for (uint32_t c = 1u << CODE; c--;) {
                const uint32_t e = table[(size_t(s) << CODE) + c];
                int v = 0;
                for (int i = 0; i < 4; i++) v |= int(e >> (6 + 8 * i) & 3) << (2 * i);
                prefix->code[s][v] = c & ((1u << (e & 63)) - 1);
            }
    }
    std::vector<Digits> d;
    std::vector<uint8_t> cls(size_t(groups + 31) / 32 * 32);
    for (int p = 0; p < n / R; p++) {
        d.clear();
        if (lead) o.put(side + size_t(p) * size_t(lead), size_t(lead));
        for (int g = 0; g < groups; g++) {
            Digits a{g, 0, {}}, b{g, 1, {}};
            bool some = false, wide = false;
            for (int c = 0; c < R; c++)
                for (int i = 0; i < 4; i++) {
                    const int v = w[size_t(4 * g + i) * size_t(n) + size_t(p * R + c)];
                    a.v[4 * c + i] = int16_t(v);
                    some |= v != 0;
                    wide |= v < -128 || v > 127;
                }
            if (trellis) {
                if (!some) continue;
                if (wide)
                    for (int i = 0; i < 4 * R; i++) {
                        const int v = a.v[i], lo = ((v + 64) & 127) - 64;
                        a.v[i] = int16_t(lo);
                        b.v[i] = int16_t((v - lo) / 128);
                    }
            }
            d.push_back(a);
            if (trellis && wide) d.push_back(b);
        }
        const auto lanes = [&](const Digits& x, int b, uint8_t* v) {
            const int m = trellis ? 0 : b == 8 ? top : 0;
            for (int i = 0; i < 4 * R; i++) v[i] = uint8_t(x.v[i] + m + (1 << (b - 1)));
        };
        uint8_t v[4 * R];
        if (!coded) {
            Panel q{};
            const int size = k <= 1024 ? 1 : 2;
            std::vector<int> b(d.size()), at;
            for (size_t i = 0; i < d.size(); i++) {
                b[i] = trellis && !d[i].digit ? std::max(3, bits(peak(d[i].v))) : std::min(8, bits(peak(d[i].v)));
                at.push_back(int(i));
                if (!trellis && b[i] == 8)
                    for (int j = 0; j < 4 * R; j++)
                        if (d[i].v[j] + top < -128 || d[i].v[j] + top > 127) return -1;
                if (b[i] > 8 || (d[i].digit && b[i] > 7)) return -1;
                q.count[d[i].digit][b[i] - 1]++;
            }
            std::stable_sort(at.begin(), at.end(), [&](int x, int y) {
                const auto key = [&](int i) { return d[size_t(i)].digit * 16 + b[size_t(i)]; };
                return key(x) < key(y);
            });
            q.at = base + o.n;
            if (dir) static_cast<Panel*>(dir)[p] = q;
            for (int i : at) {
                const uint16_t g = uint16_t(d[size_t(i)].group);
                o.put(&g, size_t(size));
            }
            o.align();
            for (int i : at) {
                const int x = b[size_t(i)];
                lanes(d[size_t(i)], x, v);
                if (trellis && !d[size_t(i)].digit) {
                    for (auto& y : v) y = uint8_t((y >> 2) << 1 | (y & 1));
                    raw(x - 1, v, o);
                } else {
                    if (x == 8)
                        for (auto& y : v) y ^= 128;
                    raw(x, v, o);
                }
            }
            continue;
        }

        // Class of every group: the cheapest one that holds its values.
        struct Pick {
            const Digits *a, *b;
            int cls, low, shape;
        };

        std::vector<Pick> list;
        std::fill(cls.begin(), cls.end(), uint8_t(0));
        for (size_t i = 0; i < d.size(); i++) {
            const Digits &a = d[i], *b = i + 1 < d.size() && d[i + 1].digit ? &d[i + 1] : nullptr;
            Pick best{&a, b, 0, 0, 0};
            int64_t cost = INT64_MAX;
            for (int c = 1; c < 16; c++) {
                const int low = classes[c] & 15, shape = classes[c] >> 4, wide = trellis && low > 6;
                const Digits* x = wide ? b : &a;
                if ((b != nullptr) != wide) continue;
                const int width = (wide ? low - 6 : low) + 2 + (trellis && !wide);
                int16_t y[4 * R];
                for (int j = 0; j < 4 * R; j++) y[j] = int16_t(x->v[j] + (!trellis && width == 8 ? top : 0));
                if (peak(y) >> (width - 1)) continue;
                int64_t t = int64_t(low) * 4 * R;
                for (int j = 0; j < R; j++) {
                    int s = 0;
                    for (int h = 0; h < 4; h++) s |= (magnitude(y[4 * j + h]) >> (width - 3)) << (2 * h);
                    t += lengths[shape * 256 + s];
                }
                if (t < cost) {
                    cost = t;
                    best.cls = c;
                    best.low = low;
                    best.shape = shape;
                }
            }
            if (!best.cls) return -1;
            list.push_back(best);
            cls[size_t(a.group)] = uint8_t(best.cls);
            if (b) i++;
        }
        const auto run = [&](const Pick& x) { return std::min(x.low - 2, 4); };
        std::stable_sort(list.begin(), list.end(), [&](const Pick& x, const Pick& y) { return run(x) < run(y); });
        const int64_t start = o.n;
        if (dir) static_cast<int64_t*>(dir)[p] = base + start;
        Coded h{};
        int64_t plain = 0;
        for (auto& x : list) plain += x.low;
        h.raw = uint16_t(plain);
        std::vector<uint8_t> stream[8];
        for (int j = 0; j < 8; j++) {
            uint64_t acc = 0;
            int fill = 0;
            for (auto& x : list) {
                const bool wide = trellis && x.low > 6;
                const Digits& a = wide ? *x.b : *x.a;
                const int width = (wide ? x.low - 6 : x.low) + 2 + (trellis && !wide),
                          add = !trellis && width == 8 ? top : 0;
                for (int c = 4 * j; c < 4 * j + 4; c++) {
                    int s = 0;
                    for (int i = 0; i < 4; i++) s |= (magnitude(a.v[4 * c + i] + add) >> (width - 3)) << (2 * i);
                    if (counts) counts[x.cls * 256 + s]++;
                    acc |= uint64_t(prefix->code[x.shape][s]) << fill;
                    fill += prefix->len[x.shape][s];
                    while (fill >= 8) {
                        stream[j].push_back(uint8_t(acc));
                        acc >>= 8;
                        fill -= 8;
                    }
                }
            }
            if (fill) stream[j].push_back(uint8_t(acc));
            if (stream[j].size() > 65535) return -1;
            if (j < 7) h.size[j] = uint16_t(stream[j].size());
        }
        o.put(&h, sizeof h);
        for (size_t g = 0; g < cls.size(); g += 32)
            for (size_t i = 0; i < 16; i++) {
                const uint8_t b = uint8_t(cls[g + i] | cls[g + 16 + i] << 4);
                o.put(&b, 1);
            }
        for (auto& x : list) {
            const bool wide = trellis && x.low > 6;
            // The plain bits of a lane: the sign, then the bits below the class.
            const auto field = [&](const Digits& a, int width, bool both, bool parity) {
                lanes(a, width, v);
                for (auto& y : v) {
                    int f = both ? (y >> (width - 1)) << (width - 3) | (y & ((1 << (width - 3)) - 1)) : y;
                    if (parity) f = (f >> 2) << 1 | (f & 1);
                    y = uint8_t(f);
                }
                raw(width - (both ? 2 : 0) - parity, v, o);
            };
            if (wide) {
                field(*x.a, 7, false, true);
                field(*x.b, x.low - 4, true, false);
            } else
                field(*x.a, x.low + 2 + trellis, true, trellis);
        }
        if (o.n - start != int64_t(sizeof h) + int64_t(cls.size() / 2) + plain * 16) return -1;
        for (auto& x : stream) o.put(x.data(), x.size());
        o.align();
    }
    return o.n;
}
