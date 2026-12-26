// Large models on a GPU. The code for NVIDIA GPUs (cuda.cu) is a library of its own, which is loaded only when somebody
// asks for it, so this interface has plain types. Its functions return null or a message.
#pragma once
#include <cstddef>
#include <cstdint>

namespace zd {
// Panels of 32 columns. The blocks of a panel start at 16*tree[panel], counted from the start of the file. What belongs
// to a panel lies before them: scales and biases of the columns, or for the token table a struct Names.
struct GpuMatrix {
    const uint32_t* tree;
    int inputs, panels;
    float unit, base; // of the scales and of the biases
};

struct GpuLayer {
    GpuMatrix m[4];       // as in struct Layer
    const float* vectors; // n1, z1, n2, z2 [dim], ao, zo [heads*head], zd [hidden, ordinary layers], nq, nk [kv*head]
    // Of the cache, [kv][keys, values][head/4]: 1/largest byte, 2^(bits-8), 8-bits.
    const float *limit, *fine;
    const int32_t* up;
};

struct GpuModel {
    int layers, dim, hidden, kv, heads, head, vocab, experts, top;
    float eps, share; // an expert with a smaller share is left out
    int64_t from, to; // the part of the file with the weights that stay on the GPU
    const GpuLayer* layer;
    GpuMatrix table;
    int names;              // bytes before a panel of the table
    const float *cos, *sin; // [turns][head/2], for the positions 0..127, then for 0, 128, 256, ..
    int turns;
    const uint32_t* bytes; // of every expert. Stays there
    int64_t memory;        // limit for the memory of the GPU. 0: what is useful, or most of what is free
    int positions;         // of all conversations together, for which there should be room besides the experts
    // The computer's side: a part of the file, the weights of an expert, and those that will be needed soon.
    void* self;
    void (*read)(void* self, int64_t at, size_t bytes, uint8_t* to);
    void (*fetch)(void* self, int expert, uint8_t* to);
    void (*plan)(void* self, const int* expert, int count);
};

// A row of a pass.
struct GpuRow {
    int cache;      // of its session
    int pos, place; // in the text, and in the cache
    int seen;       // it sees the places before this one,
    const int* way; // and these, up to its own one. Null: all before its own
    float* out;     // receives its last state [dim]. May be null
};

// Bounds for the score of a token at a place of the table, see head.cpp.
struct GpuPick {
    float upper, score;
    uint32_t spot;
};

struct GpuQuery {
    float e, ratio, base;
};

struct Gpu {
    virtual ~Gpu() = default;
    virtual const char* name() = 0;
    virtual int rows() = 0; // most rows of a pass
    // Caches of sessions have numbers.
    virtual const char* open(int positions, int* cache) = 0;
    virtual void close(int cache) = 0;
    virtual int64_t bytes(int positions) = 0; // of a cache
    virtual const char* copy(int from, int to, int positions) = 0;
    // x [n][dim]: the rows of the input table.
    virtual const char* pass(const GpuRow* row, int n, const float* x, const int32_t* cancel) = 0;
    // Moves the rows at seen+row[i] to the places seen+i.
    virtual const char* keep(int cache, int seen, const int32_t* row, int rows) = 0;
    // Keys or values of a layer, [positions][head] bytes and [positions] scales.
    virtual const char* read(int cache, int layer, int head, bool value, int positions, int8_t* out, float* scale) = 0;
    // digits [rows][2][dim]. For every row: the tokens that can be among the k best, at out+room*row. count: how many
    // there are. If they are more than room, only some are there.
    virtual const char* select(const int8_t* digits, const GpuQuery* query, int rows, int k, GpuPick* out, int room,
                               int* count) = 0;
    virtual void skip(float share) = 0; // experts with a smaller share are left out
    // Bytes in use, experts on the GPU, experts that were used, those that had to be copied for it.
    virtual void stats(int64_t out[4]) = 0;
};

// Only experts are on the GPU, those that are used most. The computer has the others in its memory or on the disk, and it
// does everything else. So the weights stay where they are, and only the inputs of an expert and its results have to travel:
// 20 KB instead of 10 MB for DeepSeek V4.
struct AideModel {
    int dim, hidden, count; // experts of all layers
    bool sized;             // hidden units have sizes besides the means, files of kind 3
    float limit;            // and the gates and what they multiply have this limit
    const uint32_t* bytes;  // of every expert
    int64_t memory;         // as above
};

struct AideJob {
    int expert, count; // rows that need it
    const int* row;    // their numbers
    int place;         // receives where its results begin
};

struct Aide {
    virtual ~Aide() = default;
    virtual const char* name() = 0;
    virtual int most() = 0; // rows of all jobs of a call, where every job counts as a multiple of eight if there are many
    // Copies an expert to the GPU. One thread at a time calls these three, and others may compute meanwhile.
    virtual const char* bring(int expert, const uint8_t* p) = 0;
    virtual bool fits(int expert) = 0; // is there room for it?
    virtual void drop(int expert) = 0;
    // Computes jobs for some of the rows. codes [rows][dim], with these scales and zero points. finish() waits for the
    // results [places][dim], which stay until the next start().
    virtual const char* start(const uint8_t* codes, const float* scale, const int32_t* zero, int rows, AideJob* job, int jobs) = 0;
    virtual const char* finish(const float** out) = 0;
    virtual void stats(int64_t out[2]) = 0; // bytes in use, experts that are there
};
} // namespace zd

extern "C" const char* zd_gpu(const zd::GpuModel*, int device, zd::Gpu** out);
extern "C" const char* zd_aide(const zd::AideModel*, int device, zd::Aide** out);
