// Packs and unpacks the experts of files with storage 1. tight.hpp describes them.
//
// Head: CRC-32C of all that follows up to the first part, bytes of the unpacked expert, number of parts, where the first one
// starts, which kinds of blocks have a code, and for every part its end and its CRC-32C. Then the bytes before the first panel,
// and the lengths of the codes, 4 bits each: of the kinds, for both matrices and every kind before, and of the symbols.
//
// Part: the scales and biases of its panels, the kinds of all their blocks in 8 streams with the sizes of these before them (2 bytes each),
// then for every kind what its blocks have besides symbols and last bits, and 8 streams of symbols (sizes: 4 bytes each).
//
// Part with last bits: 16 bytes for every block, in their order in memory, without those with two digits.
#include "tight.hpp"
#include "lanes.hpp"
#include "unroll.hpp"
#include "zerodram.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <memory>

namespace zd {
uint32_t checksum(const uint8_t* p, size_t n);

namespace {
constexpr int LANES = 8, BATCH = 32; // streams, blocks that are unpacked together
constexpr uint64_t TOP = 1ull << 63;

// Bits of a weight that are stored: the last one, if the block has one digit, and above it the bits of a symbol, up to four,
// and those between them. Symbols have the bits of two weights, or of four with two bits each.
constexpr int stored(int k) { return KIND[k].bits - 1; }
constexpr bool single(int k) { return KIND[k].bits < 9; }
constexpr bool possible(int k) { return KIND[k].bits > 3 && single(k); }
constexpr int below(int k) { return std::max(0, stored(k) - 5); }
constexpr int alphabet(int k) { return stored(k) == 4 ? 64 : 256; }
constexpr int symbols(int k) { return stored(k) == 3 ? 32 : 64; } // of a block
constexpr size_t whole(int k) { return size_t(stored(k)) * 16; }
// Bytes of a block without a code, besides its last bits.
constexpr size_t rough(int k) { return whole(k) - (single(k) ? 16 : 0); }

// In place of last bits. The bit before the last one follows from those of three neighbours, and with these it is always the
// opposite of the last one: the lowest two bits are 1 or 2 of 0 .. 3. They change with the inputs and with the columns, so the
// errors of a sum have no direction. In blocks with two bits per weight (L 1) the kernels turn the higher one around.
template <int L> inline uint8x16_t middle() { return vreinterpretq_u8_u16(vdupq_n_u16(L == 1 ? 0x55AA : 0x33CC)); }

// Where the last bit of lane j lies in a block with L bits per weight, see lanes.hpp.
struct Place {
    int vector, bit;
};

constexpr Place place(int L, int j) {
    if (j < L) return {j, 0};
    switch (L) {
    case 1: return {0, j};
    case 2: return {j % 2, j / 2 * 2};
    case 3: return j < 6 ? Place{j - 3, 3} : j == 6 ? Place{2, 7} : Place{2, 6};
    case 4: return {j - 4, 4};
    case 5: return j < 7 ? Place{2 * j - 9, 6} : Place{3, 5};
    case 6: return {3 * j - 16, 6};
    default: return {6, 7};
    }
}

template <int L, int J> inline __attribute__((always_inline)) void close(uint8x16_t last, uint8x16_t* v) {
    constexpr Place P = place(L, J);
    uint8x16_t& o = v[P.vector];
    if constexpr (P.bit > J)
        last = vshlq_n_u8(last, P.bit - J);
    else if constexpr (P.bit < J)
        last = vshrq_n_u8(last, J - P.bit);
    o = choice(vdupq_n_u8(uint8_t(1 << P.bit)), last, o);
}

// Puts the last bits into a block, those of lane j come from bit j.
template <int L> inline __attribute__((always_inline)) void close(uint8x16_t last, uint8_t* p) {
    uint8x16_t v[L];
    UNROLL
    for (int i = 0; i < L; i++) v[i] = vld1q_u8(p + 16 * i);
    [&]<int... J>(std::integer_sequence<int, J...>) { (close<L, J>(last, v), ...); }(std::make_integer_sequence<int, 8>());
    UNROLL
    for (int i = 0; i < L; i++) vst1q_u8(p + 16 * i, v[i]);
}

// Bit streams, the lowest bit first. x holds the unread bits of a stream below a mark in the top bit, so the number of used
// bits is the number of leading zeros. One refill serves four codes of up to 11 bits: 7 + 4 * 11 < 63.
struct Streams {
    const uint8_t* p[LANES];
    uint64_t x[LANES];
    const uint8_t* stop[LANES];

    // size: of the streams, which follow each other from `data` on. Returns the place after them.
    template <class T> const uint8_t* start(const uint8_t* data, const T* size) {
        for (int j = 0; j < LANES; j++) {
            p[j] = data;
            x[j] = TOP;
            stop[j] = data += size[j];
        }
        return data;
    }

    static inline __attribute__((always_inline)) void fill(uint64_t& v, const uint8_t*& q) {
        const uint64_t used = uint64_t(__builtin_clzll(v));
        q += used >> 3;
        uint64_t w;
        std::memcpy(&w, q, 8);
        v = (w | TOP) >> (used & 7);
    }

    // Four symbols of every stream at a time, `count` times: 32 bytes each. The streams take turns.
    void next(const uint16_t* table, int bits, int count, uint8_t* out) {
        const uint64_t mask = (1ull << bits) - 1;
        const uint8_t *p0 = p[0], *p1 = p[1], *p2 = p[2], *p3 = p[3], *p4 = p[4], *p5 = p[5], *p6 = p[6], *p7 = p[7];
        uint64_t x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3], x4 = x[4], x5 = x[5], x6 = x[6], x7 = x[7];
        const auto four = [&](uint64_t& v, const uint8_t*& q, uint8_t* o) __attribute__((always_inline)) {
            fill(v, q);
            UNROLL
            for (int i = 0; i < 4; i++) {
                const uint32_t e = table[v & mask];
                v >>= e & 63;
                o[LANES * i] = uint8_t(e >> 8);
            }
        };
        for (int i = 0; i < count; i++, out += 4 * LANES) {
            four(x0, p0, out);
            four(x1, p1, out + 1);
            four(x2, p2, out + 2);
            four(x3, p3, out + 3);
            four(x4, p4, out + 4);
            four(x5, p5, out + 5);
            four(x6, p6, out + 6);
            four(x7, p7, out + 7);
        }
        p[0] = p0, p[1] = p1, p[2] = p2, p[3] = p3, p[4] = p4, p[5] = p5, p[6] = p6, p[7] = p7;
        x[0] = x0, x[1] = x1, x[2] = x2, x[3] = x3, x[4] = x4, x[5] = x5, x[6] = x6, x[7] = x7;
    }

    // Damaged streams read beyond their ends, but the next steps stay within SPARE bytes behind `limit`.
    bool good(const uint8_t* limit) const {
        return std::all_of(p, p + LANES, [&](const uint8_t* q) { return q <= limit; });
    }
    // Every stream has been read up to its end.
    bool over() const {
        for (int j = 0; j < LANES; j++)
            if (p[j] + (__builtin_clzll(x[j]) + 7) / 8 != stop[j]) return false;
        return true;
    }
};

// Codes ordered by length, then by symbol. table [1 << top]: symbol << 8 | length. code: the same for the encoder,
// bits << 8 | length. False: the lengths are not those of a complete code.
bool canonical(const uint8_t* length, int n, int top, uint16_t* table, uint32_t* code) {
    uint32_t next = 0;
    for (int l = 1; l <= top; l++)
        for (int s = 0; s < n; s++)
            if (length[s] == l) {
                const uint32_t first = next;
                next += 1u << (top - l);
                if (next > 1u << top) return false;
                uint32_t c = 0;
                for (int i = 0; i < l; i++) c |= (first >> (top - 1 - i) & 1) << i;
                if (code) code[s] = c << 8 | uint32_t(l);
                if (table)
                    for (uint32_t i = c; i < 1u << top; i += 1u << l) table[i] = uint16_t(s << 8 | l);
            }
    return next == 1u << top;
}

// The best lengths of up to `top` bits for symbols with these counts (package-merge). Symbols without a count get none, but
// a code has at least two.
void lengths(const int64_t* count, int n, int top, uint8_t* length) {
    std::fill_n(length, n, uint8_t(0));
    using Item = std::pair<int64_t, std::vector<int>>;
    std::vector<Item> all;
    for (int s = 0; s < n; s++)
        if (count[s]) all.push_back({count[s], {s}});
    for (int s = 0; all.size() < 2; s++)
        if (!count[s]) all.push_back({0, {s}});
    std::stable_sort(all.begin(), all.end(), [](const Item& a, const Item& b) { return a.first < b.first; });
    std::vector<Item> list = all;
    for (int l = 1; l < top; l++) {
        std::vector<Item> pairs;
        for (size_t i = 0; i + 1 < list.size(); i += 2) {
            Item x = std::move(list[i]);
            x.first += list[i + 1].first;
            x.second.insert(x.second.end(), list[i + 1].second.begin(), list[i + 1].second.end());
            pairs.push_back(std::move(x));
        }
        list.clear();
        std::merge(all.begin(), all.end(), std::make_move_iterator(pairs.begin()), std::make_move_iterator(pairs.end()),
                   std::back_inserter(list), [](const Item& a, const Item& b) { return a.first < b.first; });
    }
    for (size_t i = 0; i < 2 * all.size() - 2; i++)
        for (int s : list[i].second) length[s]++;
}

// A block is split into symbols, or without a code (C 0) into its high bits, then bits between, and last bits. And the way back.
template <int K, bool C> void split(const uint8_t* p, uint8_t* symbol, uint8_t* between, uint8_t* last) {
    constexpr int L = stored(K), U = L - 1, B = below(K);
    uint8x16_t o[8], u[8], t[8];
    unpack<L>(p, o);
    for (int j = 0; j < 8; j++) {
        t[j] = vandq_u8(o[j], vdupq_n_u8(1));
        u[j] = vshrq_n_u8(o[j], 1);
    }
    pack<1>(t, last);
    if constexpr (U > 0 && (!C || U == 2)) {
        pack<U>(u, symbol);
    } else if constexpr (U > 2) {
        if constexpr (B > 0) {
            for (int j = 0; j < 8; j++) t[j] = vandq_u8(u[j], vdupq_n_u8(uint8_t((1 << B) - 1)));
            pack<B>(t, between);
            for (int j = 0; j < 8; j++) u[j] = vshrq_n_u8(u[j], B);
        }
        for (int j = 0; j < 4; j++) vst1q_u8(symbol + 16 * j, vorrq_u8(u[j], vshlq_n_u8(u[4 + j], U == 3 ? 3 : 4)));
    }
}

template <int K, bool C> inline __attribute__((always_inline)) void join(const uint8_t* symbol, const uint8_t* between, uint8_t* p) {
    constexpr int L = stored(K), U = L - 1, B = below(K);
    uint8x16_t o[8], t[8];
    if constexpr (U == 0) {
        vst1q_u8(p, middle<1>());
        return;
    } else if constexpr (!C || U == 2) {
        unpack<U>(symbol, o);
    } else {
        const uint8x16_t low = vdupq_n_u8(U == 3 ? 7 : 15);
        if constexpr (B > 0) unpack<B>(between, t);
        UNROLL
        for (int j = 0; j < 4; j++) {
            const uint8x16_t s = vld1q_u8(symbol + 16 * j);
            o[j] = vandq_u8(s, low);
            o[4 + j] = vshrq_n_u8(s, U == 3 ? 3 : 4);
            if constexpr (B > 0) {
                o[j] = vsliq_n_u8(t[j], o[j], B);
                o[4 + j] = vsliq_n_u8(t[4 + j], o[4 + j], B);
            }
        }
    }
    const uint8x16_t last = middle<L>();
    spread<1>(&last, t);
    UNROLL
    for (int j = 0; j < 8; j++) o[j] = vsliq_n_u8(t[j], o[j], 1);
    pack<L>(o, p);
}

// Calls f<K>() for kind k.
template <class Fn> void kind(int k, Fn&& f) {
    [&]<int... K>(std::integer_sequence<int, K...>) {
        ((K == k ? f.template operator()<K>() : void()), ...);
    }(std::make_integer_sequence<int, KINDS>());
}

template <class T> T number(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

constexpr size_t SIDE = sizeof(Side), FRONT = 20; // bytes of the head before the parts
inline int padded(int groups) { return (groups + 31) / 32 * 32; }
} // namespace

bool Tight::open(const Form& f, const uint8_t* p, size_t bytes) {
    form = f;
    from = p;
    count = 0;
    if (bytes < FRONT + size_t(SPARE)) return false;
    bytes -= size_t(SPARE);
    total = number<uint32_t>(p + 4);
    const uint32_t parts = 2 * number<uint32_t>(p + 8), body = number<uint32_t>(p + 12);
    std::memcpy(coded, p + 16, sizeof coded);
    int want = 0;
    for (int m = 0; m < 2; m++) want += (panels(f, m) + each(f, m) - 1) / each(f, m);
    size_t to = FRONT + 8 * parts;
    if (int64_t(number<uint32_t>(p + 8)) != want || want > MOST || body > bytes || body > begin(f) || body < to + f.front() || total < f.front() ||
        checksum(p + 4, body - 4) != number<uint32_t>(p))
        return false;
    at[0] = body;
    for (uint32_t i = 0; i < parts; i++) {
        at[i + 1] = number<uint32_t>(p + FRONT + 8 * i);
        check[i] = number<uint32_t>(p + FRONT + 8 * i + 4);
        if (at[i + 1] < at[i] || at[i + 1] > bytes) return false;
    }
    if (at[parts] != bytes) return false;
    vectors = p + to;
    to += f.front();
    const uint8_t* q = p + to;
    size_t left = 0;
    for (int m = 0; m < 2; m++)
        for (int k = 0; k < KINDS; k++)
            if (coded[m] >> k & 1) {
                if (!possible(k)) return false;
                left += size_t(alphabet(k)) / 2;
            }
    const size_t some = size_t(2 * (START + 1)) * ((KINDS + 1 + 1) / 2);
    if (to + some + left > body) return false;
    uint8_t length[256];
    const auto read = [&](int n) {
        for (int i = 0; i < n; i++) length[i] = q[i / 2] >> (i % 2 * 4) & 15;
        q += (n + 1) / 2;
    };
    for (auto& matrix : kinds)
        for (auto& table : matrix) {
            read(KINDS + 1);
            if (!canonical(length, KINDS + 1, SHORT, table, nullptr)) return false;
        }
    for (int m = 0; m < 2; m++)
        for (int k = 0; k < KINDS; k++)
            if (coded[m] >> k & 1) {
                read(alphabet(k));
                if (!canonical(length, alphabet(k), CODE, code[m][k], nullptr)) return false;
            }
    count = want;
    return true;
}

Tight::Range Tight::range(int part) const {
    const int few = (panels(form, 0) + each(form, 0) - 1) / each(form, 0), m = part >= few, step = each(form, m),
              begin = (m ? part - few : part) * step;
    return {m, begin, std::min(begin + step, panels(form, m))};
}

bool Tight::first(int part, uint8_t* out, bool test) const {
    const uint8_t *p = from + at[part], *limit = from + at[part + 1];
    if (test && checksum(p, size_t(limit - p)) != check[part]) return false;
    const auto [m, begin, end] = range(part);
    const int all = panels(form, m), n = end - begin, groups = (m ? form.hidden : form.dim) / 4, wide = padded(groups);
    // Where the panels of this matrix lie in the unpacked expert, in units of 16 bytes.
    const uint8_t* places = vectors + sizeof(ExpertHead) + size_t(form.hidden) * (form.sized ? 4 : 2) + size_t(m ? panels(form, 0) : 0) * 4;
    const auto grid = [&](int q) { return size_t(number<uint32_t>(places + 4 * size_t(q))) * 16; };
    struct Run {
        uint8_t* p;
        int n;
    };
    std::vector<Run> runs[KINDS];
    int blocks[KINDS] = {};
    if (size_t(limit - p) < size_t(n) * SIDE + 2 * LANES) return false;
    const uint8_t* sides = p;
    p += size_t(n) * SIDE;
    uint16_t sizes[LANES];
    std::memcpy(sizes, p, sizeof sizes);
    Streams s;
    p = s.start(p + sizeof sizes, sizes);
    if (p > limit) return false;
    std::vector<uint8_t> now(static_cast<size_t>(wide)), before = now;
    std::fill(before.begin(), before.end(), uint8_t(START));
    for (int i = 0; i < n; i++) {
        if (!s.good(limit)) return false;
        for (int g = 0; g < wide; g += 32)
            for (int j = 0; j < LANES; j++) {
                Streams::fill(s.x[j], s.p[j]);
                for (int r = 0; r < 4; r++) {
                    const size_t to = size_t(g + LANES * r + j);
                    const uint32_t e = kinds[m][before[to]][s.x[j] & ((1u << SHORT) - 1)];
                    s.x[j] >>= e & 63;
                    now[to] = uint8_t(e >> 8);
                }
            }
        // A panel lies between its own place and the vectors of the next one.
        const int q = begin + i;
        const bool last = m && q + 1 == all;
        size_t to = grid(q);
        const size_t stop = last ? total : grid(q + 1) - SIDE;
        if (to < form.front() + SIDE || stop > total || to > stop) return false;
        std::memcpy(out + to - SIDE, sides + size_t(i) * SIDE, SIDE);
        for (int a = 0; a < groups; a += SECTION) {
            const int b = std::min(SECTION, groups - a);
            uint16_t c[KINDS + 1] = {};
            for (int g = 0; g < b; g++) c[now[size_t(a + g)]]++;
            size_t list = 0, data = 0, place[KINDS + 1];
            for (int k = 0; k < KINDS; k++) {
                place[k] = list;
                list += c[k];
                data += c[k] * whole(k);
            }
            const size_t lead = 2 * KINDS + (list + 15) / 16 * 16;
            if (lead + data > stop - to) return false;
            uint8_t* o = out + to;
            std::memcpy(o, c, 2 * KINDS);
            uint8_t some[SECTION + 1];
            place[NONE] = SECTION; // these are written to one place that nobody reads
            for (int g = 0; g < b; g++) {
                const int k = now[size_t(a + g)];
                some[place[k]] = uint8_t(g);
                place[k] += k != NONE;
            }
            std::memset(some + list, 0, SECTION - list);
            std::memcpy(o + 2 * KINDS, some, lead - 2 * KINDS);
            o += lead;
            for (int k = 0; k < KINDS; k++)
                if (c[k]) {
                    runs[k].push_back({o, c[k]});
                    blocks[k] += c[k];
                    o += c[k] * whole(k);
                }
            to += lead + data;
        }
        if (to != stop) return false;
        std::swap(before, now);
    }
    if (!s.over()) return false;
    alignas(64) uint8_t symbol[BATCH * 64];
    for (int k = 0; k < KINDS; k++) {
        if (!blocks[k]) continue;
        const bool packed = coded[m] >> k & 1;
        bool good = true;
        kind(k, [&]<int K>() {
            if (!packed) {
                if (size_t(limit - p) < size_t(blocks[k]) * rough(K)) return void(good = false);
                for (const Run& r : runs[k])
                    if constexpr (single(K))
                        for (int i = 0; i < r.n; i++, p += rough(K)) join<K, false>(p, nullptr, r.p + size_t(i) * whole(K));
                    else {
                        std::memcpy(r.p, p, size_t(r.n) * whole(K));
                        p += size_t(r.n) * whole(K);
                    }
                return;
            }
            if constexpr (possible(K)) {
                constexpr size_t BETWEEN = size_t(below(K)) * 16;
                constexpr int EACH = symbols(K);
                uint32_t lots[LANES];
                if (size_t(limit - p) < size_t(blocks[k]) * BETWEEN + sizeof lots) return void(good = false);
                const uint8_t* between = p;
                p += size_t(blocks[k]) * BETWEEN;
                std::memcpy(lots, p, sizeof lots);
                p += sizeof lots;
                size_t sum = 0;
                for (uint32_t v : lots) sum += v;
                if (size_t(limit - p) < sum) return void(good = false);
                p = s.start(p, lots);
                int have = 0, used = 0, left = blocks[k];
                for (const Run& r : runs[k]) {
                    uint8_t* o = r.p;
                    for (int i = 0; i < r.n; i++, o += whole(K), between += BETWEEN) {
                        if (used == have) {
                            if (!s.good(limit)) return void(good = false);
                            have = std::min(BATCH, left);
                            left -= have;
                            used = 0;
                            s.next(code[m][K], CODE, have * EACH / 32, symbol);
                        }
                        join<K, true>(symbol + EACH * used++, between, o);
                    }
                }
                good = s.over();
            }
        });
        if (!good) return false;
    }
    return p == limit;
}

bool Tight::last(int part, uint8_t* out, bool test) const {
    const uint8_t *p = from + at[part], *limit = from + at[part + 1];
    if (test && checksum(p, size_t(limit - p)) != check[part]) return false;
    const auto [m, begin, end] = range(part - count);
    const Expert x(out, form.dim, form.hidden, form.sized);
    for (int i = begin; i < end; i++) {
        bool good = true;
        blocks(x.t[m], i, [&]<int B, int T>(int, const uint8_t*, int n, const uint8_t* d) {
            if constexpr (B < 9) {
                if (!good || !(good = limit - p >= ptrdiff_t(n) * 16)) return;
                uint8_t* o = const_cast<uint8_t*>(d);
                for (int j = 0; j < n; j++, o += 16 * (B - 1), p += 16) close<B - 1>(vld1q_u8(p), o);
            }
        });
        if (!good) return false;
    }
    return p == limit;
}

std::vector<uint8_t> Tight::pack(const Form& f, const uint8_t* p, size_t bytes) {
    struct Item {
        const uint8_t* p;
    };
    struct Piece { // a part
        int m, first, n;
        std::vector<uint8_t> kinds, last; // [n][padded groups], the last bits of all blocks
        std::vector<const uint8_t*> block[KINDS];
    };
    std::vector<Piece> pieces;
    Expert x(p, f.dim, f.hidden, f.sized);
    std::vector<std::array<int64_t, KINDS + 1>> after(size_t(2 * (START + 1)));
    std::vector<std::array<int64_t, 256>> seen(size_t(2 * KINDS)); // the symbols
    for (int m = 0; m < 2; m++)
        for (int a = 0; a < panels(f, m); a += each(f, m)) {
            Piece q{m, a, std::min(each(f, m), panels(f, m) - a), {}, {}, {}};
            const int groups = (m ? f.hidden : f.dim) / 4, wide = padded(groups);
            q.kinds.assign(size_t(q.n) * size_t(wide), uint8_t(NONE));
            for (int i = 0; i < q.n; i++) {
                int turn = 0;
                blocks(x.t[m], a + i, [&]<int B, int T>(int first, const uint8_t* group, int n, const uint8_t* d) {
                    int k = 0;
                    while (KIND[k].bits != B || KIND[k].by != T) k++;
                    turn++;
                    for (int j = 0; j < n; j++) {
                        q.kinds[size_t(i) * size_t(wide) + size_t(first + group[j])] = uint8_t(k);
                        q.block[k].push_back(d + size_t(j) * whole(k));
                        if constexpr (B < 9) {
                            uint8x16_t o[8];
                            zd::unpack<B - 1>(d + size_t(j) * whole(k), o);
                            for (auto& v : o) v = vandq_u8(v, vdupq_n_u8(1));
                            q.last.resize(q.last.size() + 16);
                            zd::pack<1>(o, &q.last[q.last.size() - 16]);
                        }
                    }
                });
                for (int g = 0; g < wide; g++) {
                    const int old = i ? q.kinds[size_t(i - 1) * size_t(wide) + size_t(g)] : START;
                    after[size_t(m * (START + 1) + old)][q.kinds[size_t(i) * size_t(wide) + size_t(g)]]++;
                }
            }
            for (int k = 0; k < KINDS; k++)
                kind(k, [&]<int K>() {
                    if constexpr (possible(K)) {
                        uint8_t s[128], b[128], o[16];
                        for (const uint8_t* d : q.block[k]) {
                            split<K, true>(d, s, b, o);
                            for (int j = 0; j < symbols(K); j++) seen[size_t(m * KINDS + k)][s[j]]++;
                        }
                    }
                });
            pieces.push_back(std::move(q));
        }
    // The codes. A kind with few blocks, or with even numbers, stays as it is.
    uint8_t length[256];
    uint16_t some[2] = {};
    std::vector<uint8_t> codes;
    const auto write = [&](int n) {
        for (int i = 0; i < n; i += 2) codes.push_back(uint8_t(length[i] | (i + 1 < n ? length[i + 1] << 4 : 0)));
    };
    std::vector<std::array<uint32_t, KINDS + 1>> kindcode(after.size());
    for (size_t i = 0; i < after.size(); i++) {
        lengths(after[i].data(), KINDS + 1, SHORT, length);
        canonical(length, KINDS + 1, SHORT, nullptr, kindcode[i].data());
        write(KINDS + 1);
    }
    std::vector<std::array<uint32_t, 256>> symbolcode(seen.size());
    for (int m = 0; m < 2; m++)
        for (int k = 0; k < KINDS; k++) {
            const auto& c = seen[size_t(m * KINDS + k)];
            int64_t n = 0, bits = 0;
            for (int64_t v : c) n += v;
            if (!n) continue;
            lengths(c.data(), alphabet(k), CODE, length);
            for (int s = 0; s < alphabet(k); s++) bits += c[size_t(s)] * length[s];
            const int64_t lots = int64_t(pieces.size()) * 36 + alphabet(k) / 2;
            if (bits / 8 + lots >= n / symbols(k) * int64_t(rough(k) - size_t(below(k)) * 16)) continue;
            some[m] = uint16_t(some[m] | 1 << k);
            canonical(length, alphabet(k), CODE, nullptr, symbolcode[size_t(m * KINDS + k)].data());
            write(alphabet(k));
        }
    std::vector<uint8_t> out(FRONT + 16 * pieces.size());
    const auto add = [&](const void* from_, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(from_);
        out.insert(out.end(), b, b + n);
    };
    add(p, f.front());
    add(codes.data(), codes.size());
    const uint32_t top[3] = {uint32_t(bytes), uint32_t(pieces.size()), uint32_t(out.size())};
    std::memcpy(out.data() + 4, top, sizeof top);
    std::memcpy(out.data() + 16, some, sizeof some);
    if (out.size() > begin(f)) return {};
    struct Bits {
        std::vector<uint8_t> b;
        uint64_t x = 0;
        int n = 0;
        void put(uint32_t c) {
            x |= uint64_t(c >> 8) << n;
            for (n += int(c & 255); n >= 8; n -= 8, x >>= 8) b.push_back(uint8_t(x));
        }
        void close() {
            if (n) b.push_back(uint8_t(x));
        }
    };
    for (size_t i = 0; i < pieces.size(); i++) {
        const Piece& q = pieces[i];
        const size_t start = out.size(), wide = size_t(padded((q.m ? f.hidden : f.dim) / 4));
        for (int j = 0; j < q.n; j++) add(p + size_t(x.t[q.m].grid[q.first + j]) * 16 - SIDE, SIDE);
        Bits s[LANES];
        for (size_t j = 0; j < q.kinds.size(); j++)
            s[j % LANES].put(kindcode[size_t(q.m * (START + 1) + (j < wide ? START : q.kinds[j - wide]))][q.kinds[j]]);
        for (Bits& b : s) {
            b.close();
            if (b.b.size() > 65535) return {};
            const uint16_t n = uint16_t(b.b.size());
            add(&n, 2);
        }
        for (Bits& b : s) add(b.b.data(), b.b.size());
        for (int k = 0; k < KINDS; k++) {
            if (q.block[k].empty()) continue;
            kind(k, [&]<int K>() {
                uint8_t symbol[128], between[128], last[16];
                if (!(some[q.m] >> k & 1)) {
                    for (const uint8_t* d : q.block[k]) {
                        if constexpr (single(K)) split<K, false>(d, symbol, between, last);
                        add(single(K) ? symbol : d, rough(K));
                    }
                    return;
                }
                if constexpr (possible(K)) {
                    Bits t[LANES];
                    for (const uint8_t* d : q.block[k]) {
                        split<K, true>(d, symbol, between, last);
                        add(between, size_t(below(K)) * 16);
                        for (int j = 0; j < symbols(K); j++) t[j % LANES].put(symbolcode[size_t(q.m * KINDS + k)][symbol[j]]);
                    }
                    for (Bits& b : t) {
                        b.close();
                        const uint32_t n = uint32_t(b.b.size());
                        add(&n, 4);
                    }
                    for (Bits& b : t) add(b.b.data(), b.b.size());
                }
            });
        }
        const uint32_t end[2] = {uint32_t(out.size()), checksum(out.data() + start, out.size() - start)};
        std::memcpy(out.data() + FRONT + 8 * i, end, sizeof end);
    }
    for (size_t i = 0; i < pieces.size(); i++) {
        const std::vector<uint8_t>& b = pieces[i].last;
        add(b.data(), b.size());
        const uint32_t end[2] = {uint32_t(out.size()), checksum(b.data(), b.size())};
        std::memcpy(out.data() + FRONT + 8 * (pieces.size() + i), end, sizeof end);
    }
    const uint32_t check = checksum(out.data() + 4, top[2] - 4);
    std::memcpy(out.data(), &check, 4);
    out.resize(out.size() + size_t(SPARE));
    return out;
}
} // namespace zd

extern "C" int64_t zd_tight(int64_t dim, int64_t hidden, int sized, int pack, const void* in, int64_t bytes, void* out, int64_t room) {
    using namespace zd;
    const Tight::Form f{int(dim), int(hidden), sized != 0};
    const uint8_t* p = static_cast<const uint8_t*>(in);
    if (pack) {
        const std::vector<uint8_t> a = Tight::pack(f, p, size_t(bytes));
        if (a.empty() || int64_t(a.size()) > room) return -1;
        std::memcpy(out, a.data(), a.size());
        return int64_t(a.size());
    }
    const std::unique_ptr<Tight> t(new Tight);
    if (!t->open(f, p, size_t(bytes)) || int64_t(t->plain()) > room) return -1;
    t->head(static_cast<uint8_t*>(out));
    for (int i = 0; i < t->parts(); i++)
        if (!t->unpack(i, static_cast<uint8_t*>(out), true)) return -1;
    return int64_t(t->plain());
}
