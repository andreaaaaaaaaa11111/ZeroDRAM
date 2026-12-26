// The weight file and the model in memory.
#pragma once
#include "../include/zerodram.h"
#include "errands.hpp"
#include "feed.hpp"
#include "foresight.hpp"
#include "math.hpp"
#include "pool.hpp"
#include "power.hpp"
#include "text.hpp"
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace zd {
void report(const char*) noexcept; // message of zd_error()

[[noreturn]] inline void fail(const char* s) { throw std::runtime_error(s); }

inline void need(bool v, const char* s) {
    if (!v) fail(s);
}

// File layout: this header, the token table and the layers one after the other, then at `small` everything else.
// Numbers that belong to a panel lie right before its blocks, and the vectors of a layer before its first panel, so
// they are read, used and forgotten together. All numbers are little endian, offsets count from the start of the file.
// Kind 0 keeps the INT8 integers of the source, kind 1 holds a model compressed for this engine. Kind 2 is for large
// models: the same, but with weight blocks as in grid.hpp, normalised queries and keys, and layers of experts. Storage 0
// is plain, 1 is coded. Kind 3 is the same as kind 2 with the layers of DeepSeek V4, see DeepFile, and kind 4 with those of
// hybrid models, see HybridFile. docs/format.md describes the format.
struct MatrixFile {
    int64_t tree;     // directory of the panels
    float unit, base; // of the scales and the biases of the columns, or the lengths in a token table
};

struct Header {
    char magic[8];
    int64_t version, kind, storage, layers, dim, hidden, kv, heads, vocab, positions, bytes, small;
    MatrixFile table;
    int64_t codes;       // of the coded storage
    int64_t place;       // kind 1: panel and column of every token
    int64_t norm, input; // vectors of the last normalisation and, kind 1, of the token table
    int64_t cos, sin;    // kind 1: for the positions 0..127, then for 0, 128, 256, ..
    int64_t turn;        // kind 0: [positions/16][cos, sin][32][16 positions]
    int64_t layer, text, note;
    float scale, eps;
    int32_t zero;
    int32_t guess;      // table of likely next tokens, the last item, in units of 4096 bytes. 0: there is none
    uint8_t digest[32]; // checksum of the file with these bytes set to zero, see Seal. Kind 2: of its part up to `far`
    // Kind 2, version 6, 7 or 10.
    int64_t head;         // dimensions of an attention head, 64 or 128
    int64_t experts, top; // of a layer, and how many of them a token uses. 0: ordinary layers
    int64_t far;          // from here on: what never needs to be in memory, the first token table and the experts
    MatrixFile first;     // table of the input tokens. tree 0: it is the same as the last one
    int64_t seat;         // place of every token in it
    int64_t expert;       // [layers][experts] ExpertFile
    float share;          // an expert with a smaller share in the result for a token is left out. Below 1/top
    // Version 10: how the layers differ from the others of kind 2, see Ways. window: the first layer and every second one after
    // it see only so many of the last tokens. 0: all layers see all of them.
    uint16_t ways, window;
};

enum Ways : uint16_t {
    RAW = 1,     // queries and keys are not normalised
    BOUNDED = 2, // the hidden units of an expert are g*sigmoid(STEEP*g)*(u+1), g up to BOUND and u in -BOUND..BOUND
    FOURS = 4,   // the weights of the experts are those of fours.hpp
    SINKS = 8,   // the attention of every head also sees a vector of zeros that has a score of its own
};
constexpr float STEEP = 1.702f, BOUND = 7;

struct LayerFile {
    MatrixFile m[4];
    int64_t front;              // the vectors
    int64_t cache;              // kind 1: widths, [kv heads][keys, values][16]
    float q, k, v, so, g, u, d; // kind 0: scales of the products
    int32_t pad;
};

// Files of kind 3: what follows the header.
struct DeepFile {
    int64_t layer;      // [layers] DeepLayerFile
    int64_t mixer;      // the last mixing of the four branches: [4 dim][4] in half precision
    float base[4];      // and what is added there
    int64_t cos, sin;   // like those of the header, for layers with older vectors
    int32_t query;      // inputs of the second matrix
    int32_t parts;      // of what the attention returns, each with a matrix of its own
    int32_t rank;       // outputs of each
    int32_t choice;     // a query sees so many of the older vectors
    float limit, scale; // of the gates of the experts, and the sum of the shares
    int32_t rest[4];
};

struct DeepLayerFile {
    static constexpr int PARTS = 8, COUNT = PARTS + 4;
    MatrixFile m[COUNT]; // see DeepLayer
    int64_t half;        // vectors in half precision
    int64_t whole;       // and with 32 bits
    int64_t hash;        // the experts of every token [vocab][top], or 0
    int32_t ratio, rest; // tokens of an older vector: 0, 4 or 128
};

// Files of kind 4: what follows the header. Its `norm` are the shares of the numbers of all branches in the result, in
// place of a last normalisation.
struct HybridFile {
    int64_t layer;       // [layers] HybridLayerFile
    uint64_t looks[2];   // one bit for every layer: it has an attention
    int32_t rank;        // inner numbers of a gate
    int32_t keys, twins; // key heads of a recurrence, and value heads for each of them
    int32_t asks, reach; // query heads of the index, and how many groups of 4 tokens a token of a long text reads
    // The table of n-grams. A token has so many rows of `size` numbers, half of them for the last two tokens, the others for the
    // last three. 0: there is none. A row is a ring of bits. Every `count` numbers are those of the book for `window`
    // bits, which start `step` bits later than those before.
    int32_t grams, place; // place: the layer that gets them
    int32_t size, step, count, window, rest;
    int64_t gram;        // pages of 4096 bytes: as many rows as fit, zeros, CRC-32C of the first 4092 bytes
    int64_t book, prime; // [2^window][count] floats, [grams][number of its rows, the first one] int64
    int64_t stop;        // tokens before this one do not count
    int64_t factor[3];   // of the last token, the one before it, and the one before that
    MatrixFile last[2];  // the gate after the last layer
    int64_t front;       // its vectors
};

struct HybridLayerFile {
    static constexpr int COUNT = 8;
    MatrixFile m[COUNT]; // see HybridLayer
    int64_t front;       // vectors in half precision
};

// Lies before a panel of a layer, kind 1.
struct Side {
    float16_t scale[R], bias[R];
};

// Lies before a panel of the token table. Kind 0 has only the norms. high: only with more than 65,536 tokens.
struct Names {
    float16_t norm[R], scale[R];
    uint16_t token[R], high[R];

    static size_t bytes(bool compact, int64_t vocab) { return compact ? vocab > 65536 ? 256 : 192 : 64; }

    uint32_t number(int i, bool wide) const { return wide ? uint32_t(high[i]) << 16 | token[i] : token[i]; }
};

// The table of likely next tokens starts with a page that holds this. python/zerodram/guesses.py describes it.
struct GuessFile {
    uint32_t pages, bits, entries, pad; // bits: of a token number
    static constexpr int PAGE = 4096, SETS = 64, SLOTS = 16;
};

struct Likely {
    int64_t token;
    float chance;
};

// An expert in the file. check: CRC-32C of its bytes. With storage 1 these are packed, see tight.hpp.
struct ExpertFile {
    int64_t place; // a multiple of 16384, plus how often the expert is used (version 7)
    uint32_t bytes, check;

    // Bits of a place. Above them, with storage 1: 13 bits, how many units of 16384 bytes the unpacked expert needs, and
    // 8 bits, so many of 256 parts of the packed one come before the last bits of its weights.
    static constexpr int FAR = 43;
    int64_t at() const { return place & ((int64_t(1) << FAR) - PAGE); }
    int64_t units() const { return int64_t(uint64_t(place) >> FAR & 8191); }
    int64_t room() const { return units() ? units() * PAGE : bytes; } // of the expert in memory
    int64_t most() const { return units() ? (int64_t(bytes) * int64_t(uint64_t(place) >> 56) + 255) / 256 : bytes; }
    // n for a share of 2^((n - 16383) / 1024) of all tokens. 0: this is not known, or nearly never.
    int often() const { return int(place & (PAGE - 1)); }
    float usual() const { return often() ? std::exp2(float(often() - 16383) / 1024) : 0; }
};

// An expert starts with this. The means of its hidden units follow (float16), then the places of the panels of its two
// matrices (uint32, in units of 16 bytes from the start of the expert), and the panels.
struct ExpertHead {
    float unit[2], base[2]; // of gate/up and down
};

constexpr int64_t HEAD = 4096; // the weights start here

// At COPY in the first bytes of a lighter copy of another file, see slim.hpp. Everything else is as in other files.
constexpr int64_t COPY = 3072;
struct CopyFile {
    char magic[8];      // "ZDLIGHT1"
    int64_t bytes;      // of the original
    uint8_t digest[32]; // of the original
    int64_t size;       // that was asked for
    float kind[16];     // how much every kind of texts has counted, see kinds.hpp
    float harm;         // see Slim::Now
    int32_t rest;

    bool good() const { return !std::memcmp(magic, "ZDLIGHT1", 8) && bytes > 0; }
};
static_assert(sizeof(Header) == 320 && sizeof(LayerFile) == 112 && sizeof(Side) == 128 && sizeof(Names) == 256 &&
              sizeof(ExpertFile) == 16 && sizeof(ExpertHead) == 16 && sizeof(DeepFile) == 88 &&
              sizeof(DeepLayerFile) == 224 && sizeof(HybridFile) == 168 && sizeof(HybridLayerFile) == 136);
class Spill;
class Store;
struct HistoryShape;
class Card;
struct Aide;

// Panels of a matrix that lie in one piece of the file.
struct Part {
    int first, last, piece;
};

struct Matrix {
    Tree t;
    std::vector<Part> part;
    int64_t end = 0; // of its last panel
    int lead = 0;    // bytes of the numbers before every panel
    float unit = 1, base = 1;

    // Offset of a panel with its numbers.
    int64_t start(int p) const {
        return p == t.panels ? end : (t.grid ? int64_t(t.grid[p]) * 16 : t.codes ? t.at[p] : t.dir[p].at) - lead;
    }

    template <class T> const T* side(int p) const { return reinterpret_cast<const T*>(t.base + start(p)); }

    Columns columns(int p, const int32_t* sum) const {
        if (!lead) return {sum, nullptr, nullptr, 1, 1};
        const Side* s = side<Side>(p);
        return {sum, s->scale, s->bias, unit, base};
    }
};

// One head in the record of a layer: scales of keys and values, keys, values. Heads of 128 dimensions have two streams
// for each, one after the other.
struct Slot {
    Stream k[2], v[2];
    size_t at;
    int keys = 0, values = 0; // bytes
    static constexpr size_t scales = 2 * R * sizeof(float16_t);

    size_t bytes() const { return scales + size_t(keys + values); }
};

// The inputs of the four products are x/rms(x)*n1-z1, attention*ao-zo, x/rms(x)*n2-z2 and activation-zd. Kind 0 has
// only n1 and n2, in FP32. In the others all vectors are in half precision. Kind 2: queries and keys are
// q/rms(q)*nq and k/rms(k)*nk, with one row for every key/value head. Layers of experts have the router as third
// matrix, no fourth one and no zd.
struct Layer {
    std::vector<Slot> slot;
    Matrix m[4]; // qkv, out, gate/up, down
    int64_t front;
    const float *n1, *n2;
    const float16_t *h1, *z1, *h2, *z2, *ao, *zo, *zd;
    float q, k, v, so, g, u, d;
    const float16_t *nq = nullptr, *nk = nullptr, *sink = nullptr; // sink: see SINKS, one for every head
};

// A layer of DeepSeek V4. The state of a token has four branches, and a small function of the whole state says how they
// are mixed before a block and where its result goes. Matrices: 0: from the input of the attention to a compressed query,
// the vector that is key and value at once, and what makes the older vectors and their index. 1: from the compressed query
// to the queries and those for the index. 2 to 9: the results of 8 heads each. 10: from these to the state. 11: the
// router.
struct DeepLayer {
    Matrix m[DeepLayerFile::COUNT];
    int ratio;
    // Weights of the mixing [4 dim][24] for both blocks, scales and what is subtracted for the inputs of the products.
    const float16_t *mix[2], *n1, *z1, *n2, *z2, *qn, *zq, *ao, *zo, *kn;
    // Older vectors: scale, what is added to the weights of the tokens [ratio][..], and the same for the index.
    const float16_t *cn, *place, *icn, *iplace;
    const float *base[2], *sink, *bias; // of the mixing, the score of an empty vector [heads], of the choice of experts
    const uint8_t* hash;
};

// What a block of a hybrid model gets from the branches of the state, and what every branch gets of its result. The
// normalised state times n minus z goes through a small network. down: to its inner numbers, then one for every branch.
// up: to one for every number of the state. These say how much of it, times w, counts in the sum of the branches, from
// which s is subtracted.
struct Gate {
    const float16_t *n, *z, *w, *s;
};

// A layer of a hybrid model. Matrices in the order of a pass: 0: from the rows of the n-grams to keys for all branches and
// values. 1, 2: the first gate. 3: of a recurrence to queries, keys, values, gates of the results, steps and decays, of an
// attention to queries, keys, values, gates, and the queries and the key of the index. 4: back to the state. 5, 6: the
// second gate. 7: the router, with the score of the expert that all tokens use after the others.
struct HybridLayer {
    Matrix m[HybridLayerFile::COUNT];
    bool looks;             // an attention
    Gate gate[2];
    const float16_t *ao, *zo;                               // scales of the inputs of matrix 4, and what is subtracted
    const float16_t *conv = nullptr, *rate = nullptr;       // recurrence: [4][inputs], [value heads]
    const float16_t *nq = nullptr, *nk = nullptr, *iq = nullptr, *ik = nullptr; // attention, [kv heads][head] and [128]
    const float16_t *pg = nullptr, *pc = nullptr;           // n-grams: [4 dim], [4][4 dim]
};

// The place of every token in the table.
struct Index {
    const void* p = nullptr;
    bool wide = false;

    uint32_t operator[](int64_t i) const {
        return wide ? static_cast<const uint32_t*>(p)[i] : static_cast<const uint16_t*>(p)[i];
    }
};

// An expert in memory.
struct Expert {
    const ExpertHead* h;
    const float16_t *mean, *size; // of the hidden units. size: only in files of kind 3
    Tree t[2];                    // gate/up, down

    Expert(const uint8_t* p, int dim, int hidden, bool sized, bool fours = false)
        : h(reinterpret_cast<const ExpertHead*>(p)),
          mean(reinterpret_cast<const float16_t*>(h + 1)),
          size(sized ? mean + hidden : nullptr) {
        const uint32_t* at = reinterpret_cast<const uint32_t*>(mean + (sized ? 2 : 1) * hidden);
        for (int i = 0; i < 2; i++) {
            t[i].base = p;
            t[i].k = i ? hidden : dim;
            t[i].panels = (i ? dim : 2 * hidden) / R;
            t[i].grid = at + (i ? 2 * hidden / R : 0);
            t[i].compact = true;
            t[i].fours = fours;
        }
    }

    Columns columns(int i, int p, const int32_t* sum) const {
        const Side* s = reinterpret_cast<const Side*>(t[i].base + size_t(t[i].grid[p]) * 16) - 1;
        return {sum, s->scale, s->bias, h->unit[i], h->base[i]};
    }
};

constexpr int CHUNKS = 8 * R; // most rows that are multiplied with a panel in one go

// Scratch of one thread. Pages are touched only as far as a call needs them.
struct Arena {
    Map raw;
    uint8_t *codes, *packed, *pick;
    uint8_t *old, *share; // a record of the exact cache, attention of few rows
    int8_t *panel, *second, *open, *rest;
    int32_t *acc, *xs;
    float *row, *q, *score, *y, *tmp;
    uint8_t* many;       // experts: the inputs of CHUNKS rows
    float *units, *sent; // their hidden units and results
    // Of the unfolded panel: sums of its columns, groups with second digits.
    alignas(16) int32_t sum[R];
    uint16_t* list;
    int two = 0;
    explicit Arena(const Header&);

    void unfold(const Tree& t, int p) { two = tree_unfold(t, p, panel, sum, list, second); }

    // The unfolded panel with k inputs times rows of packed codes, into acc [rows][32].
    void multiply(const Isa& u, const uint8_t* x, int rows, size_t k) {
        u.tiles(x, rows, k, panel, 1, acc);
        if (!two) return;
        // The inputs of the blocks with second digits once more.
        const size_t n = size_t(two);
        int32_t* b = acc + CHUNKS * R;
        uint8_t* o = pick;
        for (int r = 0; r < rows; r += R)
            for (size_t i = 0; i < n; i++, o += 128) std::memcpy(o, x + size_t(r) * k + size_t(list[i]) * 128, 128);
        u.tiles(pick, rows, 4 * n, second, 1, b);
        for (int i = 0; i < rows * R; i += 4)
            vst1q_s32(acc + i, vmlaq_n_s32(vld1q_s32(acc + i), vld1q_s32(b + i), 128));
    }
};

struct Scratch {
    Pool pool;
    std::vector<Arena> arena;
    Map work;         // rows between the products
    bool big = false; // takes more memory than single tokens need
    size_t lent = 0;  // so much of it comes from the experts
    std::unique_ptr<Errands> errands; // rows of the table of n-grams that are on their way
    Scratch(const Header&, int threads);
};
} // namespace zd

struct zd_model {
    zd::Map file;                  // the whole file, or with a memory limit its last part
    zd::Map distant;               // then on a Mac the whole file for the experts, see Store
    zd::Map held, hints;           // with a memory limit: pieces and the table of guesses, if they stay in memory
    const uint8_t* base = nullptr; // where offset 0 of the file would be
    zd::Header h{};
    float skip = 0;   // experts with a smaller share are left out
    float prefer = 0; // so much better must be one that is not in memory
    float rough = 0;  // those with a smaller share do without the last bits of their weights
    std::vector<uint8_t> gone; // those that are not on this computer and are not asked, see ZD_LOCAL. Empty: there are none

    const uint8_t* without(int64_t layer) const {
        return gone.empty() ? nullptr : gone.data() + layer * (h.experts + (h.kind >= 3));
    }

    std::vector<zd::Layer> l;
    zd::DeepFile d{};               // files of kind 3, with their layers
    std::vector<zd::DeepLayer> deep;
    zd::HybridFile hy{};            // files of kind 4
    std::vector<zd::HybridLayer> hybrid;
    struct {
        zd::Matrix m[2];
        zd::Gate g;
    } tail{};                       // the gate after their last layer
    int shared = 0;                 // kinds 3 and 4: experts that every token uses, after the others of a layer
    std::unique_ptr<zd::HistoryShape> shape; // of their conversations
    zd::Matrix table{};
    zd::Index where;
    zd::Matrix first{}; // large models: the token table of the input, if it is another one. It stays in the file
    zd::Index seat;
    int hd = zd::HD;                  // dimensions of a head
    std::unique_ptr<zd::Aide> aide;   // some of the experts, on a GPU
    std::unique_ptr<zd::Store> store; // the experts
    std::unique_ptr<zd::Codes> codes;
    zd::GuessFile guesses{};
    const uint8_t* hint = nullptr; // the table of likely next tokens, if it is in memory
    bool compact = false;
    size_t vectors = 0; // bytes of the vectors of a layer
    // With a memory limit: the vectors of the current layer, how many positions have their sines in memory, and how
    // many bytes stay there.
    zd::Map front;
    int turned = 0;
    // For experts that must be read: n2 and z2 of all layers, or what the gates of a hybrid model usually let through. See
    // foresee().
    zd::Map ways;
    zd::Foresight foresight; // how good these forecasts are
    size_t resident = 0;
    // The cache of 32 positions. Compact files: bytes of all layers, places of the layers. Both kinds: most bytes and
    // usual bytes of a layer.
    size_t segment = 0;
    std::vector<size_t> place;
    size_t most = 0, usual = 0;

    size_t width(int layer) const { return place[size_t(layer) + 1] - place[size_t(layer)]; }

    // So many of the last tokens can a layer see. 0: all of them.
    int sight(int layer) const { return layer % 2 ? 0 : h.window; }

    std::unique_ptr<zd::Feed> feed;   // with a memory limit
    std::unique_ptr<zd::Spill> spill; // with conversations in files
    std::unique_ptr<zd::Card> card;   // on a GPU
    std::mutex pass;                  // with one of them, or experts, a single pass runs at a time
    zd::Text text;
    std::string note;
    const zd::Isa* isa = nullptr;
    int threads = 1, flags = 0;
    int talks = 1;     // conversations at once that a memory limit allows for
    int batch = 0;     // prompt rows of a pass
    // What every row of a long pass needs, and for every thread every row that it multiplies at the same time.
    size_t line = 0, chunk = 0;
    int64_t least = 0; // the smallest limit that can be kept
    std::atomic<int> refs{1};
    std::atomic<bool> fault{false};
    std::atomic<int64_t> selections{0}, exact{0};
    // Scratch returns here after every call.
    std::mutex lock;
    std::vector<std::unique_ptr<zd::Scratch>> idle;
    int sets = 0;

    template <class T> const T* at(int64_t o) const { return o ? reinterpret_cast<const T*>(base + o) : nullptr; }

    // A page of 4096 bytes far behind in the file, there or read to `room`.
    const uint8_t* sheet(int64_t at, uint8_t* room) const {
        if (!feed) return base + at;
        zd::transfer(feed->fd(), false, room, 4096, at, "cannot read the weight file");
        return room;
    }

    // Copies a part of the file.
    void read(int64_t from, size_t bytes, void* to) const {
        if (feed)
            zd::transfer(feed->fd(), false, static_cast<uint8_t*>(to), bytes, from, "cannot read the weight file");
        else
            std::memcpy(to, base + from, bytes);
    }

    // The reference score of a token.
    float score(const int16_t* row, const float* x, float scale) const;
    // The weights of the token at a place of a table. Returns its scale.
    float column(const zd::Matrix& w, int spot, int16_t* row) const;
    // Is this expert undamaged?
    bool sound(int expert, const uint8_t* p, int64_t bytes) const;
    // Guesses for the token after `count` tokens that end here. Chances up to `lowest` need not be right.
    int likely(const int64_t* end, int count, zd::Likely* out, int room, float lowest = 0) const;
    // Makes the vectors of a layer available.
    void enter(int layer);
    // Makes the sines and cosines of these positions available.
    void reach(int positions);
    // graphics: a GPU will compute. If it has all weights, files of kind 2, only experts stay in memory.
    void open(const char* path, int64_t memory, bool graphics = false);
    zd_model();
    ~zd_model();
};

// zd_open_gpu is this for one conversation at a time. gpu -1: none.
inline constexpr const char* NO_ROOM = "the conversation does not fit into the memory limit";
zd_model* open_model(const char* path, int threads, int flags, int64_t memory, int talks, int gpu = -1,
                     int64_t gpu_memory = 0);
// The smallest possible limit, without reading the weights.
int64_t least_memory(const char* path, int threads, int flags, int talks);

namespace zd {
// Memory that a pass with n rows needs, and one with a few rows does not. It belongs to the experts otherwise.
inline size_t loan(const zd_model& m, int n) {
    n = std::min(n, m.batch);
    if (n <= FEW) return 0;
    const size_t all = size_t(n - FEW) * m.line + size_t(m.threads) * size_t(std::min(n, CHUNKS) - FEW) * m.chunk;
    return (all + size_t(PAGE) - 1) / size_t(PAGE) * size_t(PAGE);
}

// Scratch memory for one pass over the weights.
class Lease {
    Power::Guest guest;
    zd_model* m;
    std::unique_lock<std::mutex> turn;
    std::unique_ptr<Scratch> s;

public:
    explicit Lease(zd_model* model) : m(model) {
        if (m->feed || m->spill || m->store || m->card) turn = std::unique_lock<std::mutex>(m->pass);
        {
            std::lock_guard<std::mutex> g(m->lock);
            if (!m->idle.empty()) {
                s = std::move(m->idle.back());
                m->idle.pop_back();
                return;
            }
            m->idle.reserve(size_t(m->sets) + 1);
        }
        s.reset(new Scratch(m->h, m->threads));
        std::lock_guard<std::mutex> g(m->lock);
        m->sets++;
        m->idle.reserve(size_t(m->sets));
    }

    ~Lease() {
        if (s) {
            std::lock_guard<std::mutex> g(m->lock);
            m->idle.push_back(std::move(s));
        }
    }

    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;

    Scratch* operator->() const { return s.get(); }

    Scratch& operator*() const { return *s; }
};
} // namespace zd
