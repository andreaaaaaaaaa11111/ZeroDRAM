// Experts in less space. Files of kinds 2 to 4 with storage 1 have every expert packed once more, without any loss: the
// engine unpacks it when it comes from the disk, and all that computes with it sees the same bytes as with storage 0.
//
// What is saved. A block uses the bits that its largest weight needs, but most of its weights are smaller. So the four
// highest bits of two weights are one symbol of a prefix code, with a code for every kind of block, matrix and expert. The bits
// below them are nearly random and stay as they are, like the blocks with one or two bits per weight and those with two
// digits. The kinds of the blocks are written with a code that knows the kind of the same inputs in the panel before.
//
// An expert consists of a head, what lies before its panels, the lengths of the codes, and parts with some panels each. The
// parts can be unpacked at the same time, and each one as soon as it has arrived.
#pragma once
#include "grid.hpp"
#include "model.hpp"
#include <vector>

namespace zd {
class Tight {
public:
    // The shape of an expert: its inputs, hidden units, and whether these have factors (files of kind 3).
    struct Form {
        int dim, hidden;
        bool sized;
        size_t front() const { // bytes before the first panel
            return (sizeof(ExpertHead) + size_t(hidden) * (sized ? 4 : 2) + size_t(2 * hidden + dim) / R * 4 + 15) / 16 * 16;
        }
    };

    // Of the whole expert. The head has them, too: this is the first number.
    static size_t plain(const uint8_t* p) {
        uint32_t n;
        std::memcpy(&n, p, 4);
        return n;
    }

    // Reads the head of an expert with so many bytes, of which the first ones up to `begin` must be there. False: it is damaged.
    // The bytes must stay where they are, with SPARE more after the last one.
    bool open(const Form& f, const uint8_t* p, size_t bytes);
    // So many bytes are enough for open().
    static size_t begin(const Form& f) { return f.front() + LEAD; }

    int parts() const { return count; }
    // A part lies before this place.
    size_t end(int part) const { return size_t(at[part + 1]); }
    // Writes the head and the vectors, or the panels of a part, into the expert with plain() bytes. False: it is damaged.
    bool head(uint8_t* out) const;
    bool unpack(int part, uint8_t* out) const;

    // The packed form of an expert with these bytes.
    static std::vector<uint8_t> pack(const Form& f, const uint8_t* p, size_t bytes);

private:
    static constexpr int CODE = 11, SHORT = 9; // longest codes: of symbols, of kinds
    static constexpr int NONE = KINDS, START = KINDS + 1; // instead of a kind: a block of zeros, no panel before
    static constexpr int MOST = 64;                       // parts
    static constexpr size_t LEAD = 8192;                  // room for the head and the lengths of the codes
    static constexpr size_t PART = 1 << 21;               // about so many weights are a part

    static int each(const Form& f, int matrix) { return std::max<int>(1, int(PART / (size_t(matrix ? f.hidden : f.dim) * R))); }
    static int panels(const Form& f, int matrix) { return (matrix ? f.dim : 2 * f.hidden) / R; }

    Form form{};
    const uint8_t* from = nullptr;
    size_t size = 0;
    int count = 0;
    uint32_t at[MOST + 1]{}, check[MOST]{};
    uint16_t coded[2]{};                // bit k: blocks of kind k have a code
    uint16_t code[2][KINDS][1 << CODE]; // symbol << 8 | length
    uint16_t kinds[2][START + 1][1 << SHORT];
    const uint8_t* vectors = nullptr;
};
} // namespace zd
