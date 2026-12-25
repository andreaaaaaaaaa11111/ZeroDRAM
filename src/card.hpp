// A model on a GPU: the computer's side of gpu.hpp. The GPU has a copy of the weights and all conversations. The
// computer looks up the input tokens, sends experts that are missing, and computes what needs FP64 or a sort.
#pragma once
#include "gpu.hpp"
#include "model.hpp"

namespace zd {
inline void sure(const char* error) {
    if (error) fail(error);
}

// Some experts on a GPU, for a model that the computer runs itself.
std::unique_ptr<Aide> helper(const zd_model& m, int number, int64_t memory);

// One caller at a time, see zd_model::pass.
class Card {
public:
    // memory: limit for the memory of the GPU in bytes. 0: what is useful, or most of what is free.
    Card(zd_model& m, int number, int64_t memory);
    ~Card();
    Card(const Card&) = delete;
    Card& operator=(const Card&) = delete;

    Gpu* operator->() const { return gpu; }

    // The token at a place of the table.
    uint32_t token(uint32_t spot) const { return tokens[spot]; }

private:
    void fetch(int expert, uint8_t* to);

    zd_model& m;
    Gpu* gpu = nullptr;
    std::vector<uint32_t> bytes, tokens;
    Pool pool; // for copies
};
} // namespace zd
