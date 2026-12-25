// What a conversation keeps with a hybrid model, files of kind 4.
//
// Most layers have a recurrence. Every value head of it has a matrix of 128 x 128 numbers that all tokens change, in half
// precision. This state is the one before a position that is a multiple of 32. What the tokens since then add to it is
// kept token by token and is only added up when 32 of them are complete. So the result for a token does not depend on
// how a text is divided into passes, and the last tokens can be taken back.
//
// The other layers have an attention with keys and values as bytes, and one more key for every group of 4 tokens, with
// which the tokens of long texts find the groups that they read. These records of 32 tokens never change after they are
// full. Copies of a conversation share them, and the states.
//
// An older state cannot be computed from a newer one. So the last states before the ends of two prompts are kept, too.
#pragma once
#include "history.hpp"
#include <algorithm>

namespace zd {
// Bytes where the numbers of a layer lie: in a block of 32 tokens, in a state, and among what the last tokens add.
struct FlowPlace {
    bool looks;                 // an attention
    size_t key, value, index;   // block: [heads][32 rows], rows of the index
    size_t state, last;         // state: [value heads][128][128], the inputs of the last 3 tokens
    size_t near, add, sum, raw; // [key heads][32][128], [value heads][32][128], [value heads][32] floats, [8] inputs
};

struct FlowShape : HistoryShape {
    // KEEP: tokens before a token that a convolution reads, GRAMS: the same for the n-grams. RING, LONG: so many are
    // kept, a power of two. GROUP: tokens of an entry of the index
    static constexpr int UNIT = 128, KEEP = 3, GRAMS = 9, RING = 8, LONG = 16, GROUP = 4;
    std::vector<FlowPlace> layer;
    int keys, values, wide, kv, head, dim; // heads of a recurrence, inputs of its convolution; those of an attention;
                                           // numbers of the four branches
    size_t state = 0, open = 0;            // bytes
    bool grams;                            // a layer has n-grams
    size_t words = 0, recent = 0;          // where state and open have the inputs of their convolution

    explicit FlowShape(const zd_model& m)
        : keys(m.hy.keys), values(m.hy.keys * m.hy.twins), wide((2 * keys + values) * UNIT), kv(int(m.h.kv)), head(m.hd),
          dim(4 * int(m.h.dim)) {
        const auto take = [](size_t& at, size_t n) { return std::exchange(at, at + (n + 63) / 64 * 64); };
        constexpr size_t half = sizeof(float16_t);
        for (const HybridLayer& l : m.hybrid) {
            FlowPlace p{};
            p.looks = l.looks;
            if (l.looks) {
                p.key = take(bytes, size_t(kv) * rows_size(R, head));
                p.value = take(bytes, size_t(kv) * rows_size(R, head));
                p.index = take(bytes, rows_size(R / GROUP, UNIT));
                p.raw = take(open, size_t(RING * UNIT) * half);
            } else {
                p.state = take(state, size_t(values * UNIT * UNIT) * half);
                p.last = take(state, size_t(KEEP * wide) * half);
                p.near = take(open, size_t(keys * R * UNIT) * half);
                p.add = take(open, size_t(values * R * UNIT) * half);
                p.sum = take(open, size_t(values * R) * 4);
                p.raw = take(open, size_t(RING * wide) * half);
            }
            layer.push_back(p);
        }
        grams = m.hy.grams > 0;
        if (grams) {
            words = take(state, size_t(GRAMS * dim) * half);
            recent = take(open, size_t(LONG * dim) * half);
        }
        bytes = whole_pages(std::max<size_t>(bytes, 1));
        state = whole_pages(std::max<size_t>(state, 1));
        open = whole_pages(std::max<size_t>(open, 1));
    }

    std::unique_ptr<History> make() const override;

    // The state, one that is being made, and those of two prompts.
    size_t room(int tokens) const override { return size_t(tokens / R + 1) * bytes + 4 * state + open; }
};

struct Flow : History {
    using Shape = FlowShape;

    struct State {
        int at = 0; // it is the one before this position
        Shared data;

        uint8_t* p() const { return data->data.p; }
    };

    const Shape* shape;
    std::vector<Shared> block; // 32 tokens in the layers with an attention
    std::vector<State> mark;   // of the ends of prompts, in order
    State state;               // at <= done <= at + 32
    Shared open;               // what the tokens from state.at on add, and the last inputs of the convolutions
    bool stale = true;         // these inputs must come from the state
    int reach = 0;             // the longest text that has written its last inputs there, up to the last cut
    enum { WHOLE, OPEN, ALL } lost = WHOLE; // what a pass that has failed has overwritten

    explicit Flow(const Shape* s) : shape(s) {}

    size_t bytes() const override {
        return block.size() * shape->bytes + (mark.size() + bool(state.data)) * shape->state + (open ? shape->open : 0);
    }

    void follow(const History& other) override { *this = static_cast<const Flow&>(other); }

    static Shared own(const Shared& from, size_t bytes, Store* store) {
        Shared to = std::make_shared<Block>(bytes, store);
        std::memcpy(to->data.p, from->data.p, bytes);
        return to;
    }

    // Before a pass that ends with n tokens: room for them.
    void ready(int n, Store* store) {
        while (int(block.size()) * R < n) block.push_back(std::make_shared<Block>(shape->bytes, store));
        // The pass writes into the block that is not full.
        if (done % R && block[size_t(done / R)].use_count() > 1)
            block[size_t(done / R)] = own(block[size_t(done / R)], shape->bytes, store);
        if (!state.data) {
            state = {0, std::make_shared<Block>(shape->state, store)}; // zeros
            stale = true;
        }
        if (!open)
            open = std::make_shared<Block>(shape->open, store);
        else if (open.use_count() > 1)
            open = own(open, shape->open, store);
        if (!stale) return;
        for (const FlowPlace& p : shape->layer)
            for (int i = 0; i < Shape::KEEP && !p.looks; i++)
                std::memcpy(raw(p, state.at - Shape::KEEP + i), last(p, state.p(), i), size_t(shape->wide) * 2);
        for (int i = 0; i < Shape::GRAMS && shape->grams; i++)
            std::memcpy(gram(state.at - Shape::GRAMS + i), words(state.p(), i), size_t(shape->dim) * 2);
        stale = false;
    }

    // The last inputs of the convolutions are still those before the token n.
    bool near_end(int n) const {
        return lost == WHOLE && n >= state.at && n >= std::max(reach, done) - (Shape::RING - Shape::KEEP);
    }

    int left(int n) const override {
        if (lost == WHOLE && n >= done) return done;
        if (near_end(n)) return n;
        if (lost != ALL && n >= state.at) return state.at;
        const auto m = std::find_if(mark.rbegin(), mark.rend(), [&](const State& i) { return i.at <= n; });
        return m == mark.rend() ? 0 : m->at;
    }

    void cut(int n) override {
        token.resize(size_t(n));
        reach = std::max(reach, done);
        if (n >= done && lost == WHOLE) return;
        if (near_end(n))
            done = n;
        else {
            if (lost == ALL || n < state.at) {
                while (!mark.empty() && mark.back().at > n) mark.pop_back();
                state = mark.empty() ? State{} : mark.back();
            }
            reach = done = state.at;
            stale = true;
        }
        lost = WHOLE;
        block.resize(size_t((done + R - 1) / R));
    }

    // The state after the next token must be the last one that the pass makes.
    int back() const override {
        return int(token.size()) > done ? 0 : std::min(Shape::RING - Shape::KEEP, R - (done + 1) % R);
    }

    // The last two stay.
    void add(const State& s) {
        if (!mark.empty() && mark.back().at >= s.at) return;
        shrink();
        mark.push_back(s);
    }

    // Makes place for another one.
    void shrink() {
        if (mark.size() > 1) mark.erase(mark.begin());
    }

    Bytes keys(const FlowPlace& p, int b, int g) const {
        return rows_at(block[size_t(b)]->data.p + p.key + size_t(g) * rows_size(R, shape->head), R, shape->head);
    }
    Bytes values(const FlowPlace& p, int b, int g) const {
        return rows_at(block[size_t(b)]->data.p + p.value + size_t(g) * rows_size(R, shape->head), R, shape->head);
    }
    Bytes index(const FlowPlace& p, int b) const {
        return rows_at(block[size_t(b)]->data.p + p.index, R / Shape::GROUP, Shape::UNIT);
    }

    // The matrix of a value head in a state, and the inputs of the convolution for the i-th of the three tokens before it.
    static float16_t* matrix(const FlowPlace& p, uint8_t* s, int h) {
        return reinterpret_cast<float16_t*>(s + p.state) + size_t(h) * Shape::UNIT * Shape::UNIT;
    }
    float16_t* last(const FlowPlace& p, uint8_t* s, int i) const {
        return reinterpret_cast<float16_t*>(s + p.last) + i * shape->wide;
    }
    float16_t* words(uint8_t* s, int i) const { return reinterpret_cast<float16_t*>(s + shape->words) + i * shape->dim; }

    // What the tokens since then add: keys of a key head, new values of a value head [32][128], and the logarithms of
    // how much of the state is left after each of them.
    float16_t* near(const FlowPlace& p, int j) const { return at<float16_t>(p.near) + size_t(j) * R * Shape::UNIT; }
    float16_t* news(const FlowPlace& p, int h) const { return at<float16_t>(p.add) + size_t(h) * R * Shape::UNIT; }
    float* sums(const FlowPlace& p, int h) const { return at<float>(p.sum) + size_t(h) * R; }
    // The inputs of a convolution, or the numbers for the index, for one of the last tokens.
    float16_t* raw(const FlowPlace& p, int t) const {
        return at<float16_t>(p.raw) + (t & (Shape::RING - 1)) * (p.looks ? Shape::UNIT : shape->wide);
    }
    float16_t* gram(int t) const { return at<float16_t>(shape->recent) + (t & (Shape::LONG - 1)) * shape->dim; }

private:
    template <class T> T* at(size_t offset) const { return reinterpret_cast<T*>(open->data.p + offset); }
};

inline std::unique_ptr<History> FlowShape::make() const { return std::make_unique<Flow>(this); }
} // namespace zd
