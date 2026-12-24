// What a conversation keeps with a model of kind 3 (DeepSeek V4). Every layer has one vector of 512 numbers per token,
// which is key and value at once. A query sees those of the last 128 tokens. In most layers it also sees older vectors:
// one for every 4 or 128 tokens, a weighted mean with weights for every dimension. For their choice, layers with 4 have
// an index of vectors with 128 numbers. All of them are kept as bytes with one scale for each vector.
//
// Records of 32 tokens never change after they are full, so copies of a conversation share them. The means that are not
// finished yet cannot be taken back token by token. So there are copies of them for some lengths of the conversation, and
// after a cut the tokens since the last such place are computed again.
#pragma once
#include "experts.hpp"
#include "model.hpp"
#include <algorithm>
#include <limits>

namespace zd {
// Where the records of a layer lie in a block of 32 tokens, and its sums among all sums.
struct PastPlace {
    int ratio;
    size_t token, older, index; // bytes: vectors, then the scales
    size_t sums;                // floats
};

struct PastShape {
    static constexpr int WIDE = 512, INDEX = 128;
    std::vector<PastPlace> layer;
    size_t bytes = 0, sums = 0; // of a block. sums: floats
    size_t mark = 0;            // bytes of a copy of them

    explicit PastShape(const zd_model& m) {
        const auto take = [&](int rows, int size) {
            const size_t at = bytes;
            bytes += (size_t(rows) * size_t(size + 4) + 63) / 64 * 64;
            return at;
        };
        for (const DeepLayer& l : m.deep) {
            PastPlace p{l.ratio, take(R, WIDE), 0, 0, sums};
            if (l.ratio) p.older = take(older(l.ratio), WIDE);
            if (l.ratio == 4) p.index = take(older(l.ratio), INDEX);
            sums += size_t(l.ratio == 4 ? 2 * 3 * (WIDE + INDEX) : l.ratio ? 3 * WIDE : 0);
            layer.push_back(p);
        }
        const auto whole = [](size_t n) { return (n + size_t(PAGE) - 1) / size_t(PAGE) * size_t(PAGE); };
        bytes = whole(bytes);
        mark = whole(sums * 4);
    }

    // Rows for older vectors in a block. With more than 32 tokens for each, the block where one ends has it.
    static int older(int ratio) { return std::max(1, R / ratio); }
};

struct Past {
    static constexpr int WIDE = PastShape::WIDE, INDEX = PastShape::INDEX, FREE = 448, WINDOW = 128, EVERY = 256;
    using Place = PastPlace;
    using Shape = PastShape;

    // Rows of bytes with their scales.
    struct Rows {
        int8_t* x;
        float* scale;
        int size;

        int8_t* row(int i) const { return x + i * size; }
    };

    // 32 tokens in all layers, or a copy of the sums. The memory comes from the buffer for experts if there is a limit.
    struct Block {
        Map data;
        Store* store;

        Block(size_t bytes, Store* from) : store(from) {
            need(!store || store->lend(bytes), "the conversation does not fit into the memory limit");
            try {
                data = Map(bytes);
            } catch (...) {
                if (store) store->give(bytes);
                throw;
            }
        }
        ~Block() {
            const size_t n = data.n;
            data = Map();
            if (store && n) store->give(n);
        }
        Block(const Block&) = delete;
        Block& operator=(const Block&) = delete;
    };

    struct Mark {
        int at;
        std::shared_ptr<Block> sums;

        float* p() const { return reinterpret_cast<float*>(sums->data.p); }
    };

    const Shape* shape;
    std::vector<std::shared_ptr<Block>> block;
    std::vector<Mark> mark;     // in order
    std::vector<float> sums;    // after `done` tokens
    std::vector<int32_t> token; // all tokens
    int done = 0;               // so many are in the records. The others must be computed again

    explicit Past(const Shape* s) : shape(s), sums(s->sums) { clear(); }

    size_t bytes() const { return block.size() * shape->bytes + (mark.size() + 1) * shape->mark; }

    // Makes room for the tokens up to `n`, before a pass.
    void grow(int n, Store* store) {
        while (int(block.size()) * R < n) block.push_back(std::make_shared<Block>(shape->bytes, store));
        // The pass writes into the block that is not full.
        if (done % R && block[size_t(done / R)].use_count() > 1) {
            auto own = std::make_shared<Block>(shape->bytes, store);
            std::memcpy(own->data.p, block[size_t(done / R)]->data.p, shape->bytes);
            block[size_t(done / R)] = std::move(own);
        }
    }

    Rows tokens(int l, int b) const { return rows(shape->layer[size_t(l)].token, R, WIDE, b); }
    Rows older(int l, int b) const {
        const Place& p = shape->layer[size_t(l)];
        return rows(p.older, Shape::older(p.ratio), WIDE, b);
    }
    Rows index(int l, int b) const {
        const Place& p = shape->layer[size_t(l)];
        return rows(p.index, Shape::older(p.ratio), INDEX, b);
    }

    // Of the copies at ends of prompts, the last two stay.
    void add(const Mark& m) {
        const auto extra = [](const Mark& i) { return i.at % EVERY != 0; };
        if (extra(m) && std::count_if(mark.begin(), mark.end(), extra) > 1)
            mark.erase(std::find_if(mark.begin(), mark.end(), extra));
        mark.push_back(m);
    }

    // Forgets the tokens from n on.
    void cut(int n) {
        token.resize(size_t(n));
        if (n >= done) return;
        while (!mark.empty() && mark.back().at > n) mark.pop_back();
        if (mark.empty())
            clear();
        else {
            std::copy_n(mark.back().p(), sums.size(), sums.data());
            done = mark.back().at;
        }
        block.resize(size_t((done + R - 1) / R));
    }

private:
    Rows rows(size_t at, int count, int size, int b) const {
        uint8_t* p = block[size_t(b)]->data.p + at;
        return {reinterpret_cast<int8_t*>(p), reinterpret_cast<float*>(p + count * size), size};
    }

    // Nothing has been added up: the largest weight is minus infinity.
    void clear() {
        done = 0;
        std::fill(sums.begin(), sums.end(), 0.f);
        for (const Place& p : shape->layer) {
            const auto none = [&](size_t at, int n) {
                std::fill_n(sums.begin() + ptrdiff_t(p.sums + at), n, -std::numeric_limits<float>::infinity());
            };
            if (p.ratio == 4)
                for (int half = 0; half < 2; half++) {
                    none(size_t(half * 3 * WIDE), WIDE);
                    none(size_t(2 * 3 * WIDE + half * 3 * INDEX), INDEX);
                }
            else if (p.ratio)
                none(0, WIDE);
        }
    }
};
} // namespace zd
