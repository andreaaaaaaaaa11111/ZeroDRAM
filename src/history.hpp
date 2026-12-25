// What a conversation keeps with models whose layers need more than keys and values: past.hpp for files of kind 3,
// flow.hpp for those of kind 4. The memory consists of blocks that copies of a conversation share. It comes from the
// buffer for experts if there is a limit.
#pragma once
#include "experts.hpp"
#include "model.hpp"
#include <memory>
#include <vector>

namespace zd {
struct Block {
    Map data;
    Store* store;

    Block(size_t bytes, Store* from) : store(from) {
        need(!store || store->lend(bytes), NO_ROOM);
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

using Shared = std::shared_ptr<Block>;

// Vectors of bytes with a scale for each.
struct Bytes {
    int8_t* x;
    float* scale;
    int size;

    int8_t* row(int i) const { return x + i * size; }
};

inline Bytes rows_at(uint8_t* p, int count, int size) {
    return {reinterpret_cast<int8_t*>(p), reinterpret_cast<float*>(p + count * size), size};
}

// Room for them.
inline size_t rows_size(int count, int size) { return (size_t(count) * size_t(size + 4) + 63) / 64 * 64; }

inline size_t whole_pages(size_t n) { return (n + size_t(PAGE) - 1) / size_t(PAGE) * size_t(PAGE); }

struct History {
    std::vector<int32_t> token; // all tokens
    int done = 0;               // so many are in the records. The others must be computed again

    virtual ~History() = default;
    virtual size_t bytes() const = 0;
    virtual void cut(int n) = 0;                  // forgets the tokens from n on
    virtual int left(int n) const = 0;            // so many need not be computed again after that
    virtual int back() const { return 0; }        // so many that follow the next one in its pass can be forgotten for free
    virtual void follow(const History& other) = 0; // becomes a copy
};

struct HistoryShape {
    size_t bytes = 0; // of the records of 32 tokens

    virtual ~HistoryShape() = default;
    virtual std::unique_ptr<History> make() const = 0;
    virtual size_t room(int tokens) const = 0; // that a conversation of this length can need
};
} // namespace zd
