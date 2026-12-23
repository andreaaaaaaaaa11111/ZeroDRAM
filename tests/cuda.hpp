// As much of CUDA as src/cuda.cu uses, on a CPU, for tests on computers without a GPU:
//
//   c++ -x c++ -std=c++20 -O2 -ffp-contract=off -DZD_EMULATE='"../tests/cuda.hpp"' -shared -fPIC src/cuda.cu
//
// The threads of a block are fibers that take turns: each one runs until it has to wait for others.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static thread_local // a thread of the CPU has one block at a time

struct uint2 {
    unsigned x, y;
};

struct alignas(16) uint4 {
    unsigned x, y, z, w;
};

struct dim3 {
    unsigned x = 1, y = 1, z = 1;
};

// ---------------------------------------------------------------------------------------------------------- fibers
// Saves the registers that a call preserves, and goes on with another stack.
extern "C" void fiber_switch(void** from, void* to);
#if defined(__APPLE__)
#define FIBER_NAME "_fiber_switch"
#else
#define FIBER_NAME "fiber_switch"
#endif
#if defined(__aarch64__)
asm(".text\n.p2align 2\n.globl " FIBER_NAME "\n" FIBER_NAME ":\n"
    "sub sp, sp, #160\n"
    "stp x19, x20, [sp]\nstp x21, x22, [sp, #16]\nstp x23, x24, [sp, #32]\nstp x25, x26, [sp, #48]\n"
    "stp x27, x28, [sp, #64]\nstp x29, x30, [sp, #80]\n"
    "stp d8, d9, [sp, #96]\nstp d10, d11, [sp, #112]\nstp d12, d13, [sp, #128]\nstp d14, d15, [sp, #144]\n"
    "mov x9, sp\nstr x9, [x0]\nmov sp, x1\n"
    "ldp x19, x20, [sp]\nldp x21, x22, [sp, #16]\nldp x23, x24, [sp, #32]\nldp x25, x26, [sp, #48]\n"
    "ldp x27, x28, [sp, #64]\nldp x29, x30, [sp, #80]\n"
    "ldp d8, d9, [sp, #96]\nldp d10, d11, [sp, #112]\nldp d12, d13, [sp, #128]\nldp d14, d15, [sp, #144]\n"
    "add sp, sp, #160\nret\n");
constexpr int FIBER_FRAME = 20, FIBER_START = 11; // words, and which one is the address where it goes on
#else
asm(".text\n.globl " FIBER_NAME "\n" FIBER_NAME ":\n"
    "pushq %rbp\npushq %rbx\npushq %r12\npushq %r13\npushq %r14\npushq %r15\n"
    "movq %rsp, (%rdi)\nmovq %rsi, %rsp\n"
    "popq %r15\npopq %r14\npopq %r13\npopq %r12\npopq %rbx\npopq %rbp\nret\n");
constexpr int FIBER_FRAME = 8, FIBER_START = 6;
#endif

inline thread_local dim3 threadIdx, blockIdx, blockDim;

namespace emulated {
constexpr int MOST = 1024;
constexpr size_t STACK = 1 << 16;

// Shuffles of a thread with the same partners.
struct Turns {
    uint32_t mask = 0;
    unsigned count = 0;     // so far
    uint32_t given[2] = {}; // the last two values for the others
};

struct Thread {
    void* stack = nullptr;
    bool over = false;
    Turns turns[4];

    Turns& with(uint32_t mask) {
        for (Turns& t : turns)
            if (!t.mask || t.mask == mask) {
                t.mask = mask;
                return t;
            }
        std::abort();
    }
};

struct Block {
    Thread thread[MOST];
    void* home = nullptr;
    std::unique_ptr<char[]> memory{new char[MOST * STACK]};
    const std::function<void()>* kernel = nullptr;
    int count = 0, left = 0, waiting = 0;
    unsigned round = 0;
};

inline Block& block() {
    static thread_local Block b;
    return b;
}

// Goes on with the next thread that is not over.
inline void yield() {
    Block& b = block();
    const int t = int(threadIdx.x);
    int next = t;
    do next = next + 1 == b.count ? 0 : next + 1;
    while (b.thread[next].over && next != t);
    if (next == t) return;
    threadIdx.x = unsigned(next);
    fiber_switch(&b.thread[t].stack, b.thread[next].stack);
}

inline void entry() {
    Block& b = block();
    (*b.kernel)();
    b.thread[threadIdx.x].over = true;
    if (--b.left)
        yield();
    else
        fiber_switch(&b.thread[threadIdx.x].stack, b.home);
    std::abort();
}

inline uint32_t shuffle(uint32_t v, uint32_t mask, int from) {
    Block& b = block();
    const int first = int(threadIdx.x) / 32 * 32;
    Turns& t = b.thread[threadIdx.x].with(mask);
    t.given[t.count++ & 1] = v;
    for (int i = 0; i < 32; i++)
        if (mask >> i & 1)
            while (b.thread[first + i].with(mask).count < t.count) {
                if (b.thread[first + i].over || first + i >= b.count) {
                    std::fprintf(stderr, "a thread is missing in a shuffle\n");
                    std::abort();
                }
                yield();
            }
    return b.thread[first + from].with(mask).given[(t.count - 1) & 1];
}
} // namespace emulated

inline void __syncthreads() {
    auto& b = emulated::block();
    const unsigned round = b.round;
    if (++b.waiting == b.count) {
        b.waiting = 0;
        b.round++;
        return;
    }
    while (b.round == round) {
        if (b.left < b.count) {
            std::fprintf(stderr, "a thread is missing at a barrier\n");
            std::abort();
        }
        emulated::yield();
    }
}

inline void emulate(int x, int y, int threads, const std::function<void()>& kernel) {
    using namespace emulated;
    std::atomic<int> next{0};
    const auto work = [&] {
        Block& b = block();
        b.kernel = &kernel;
        b.count = threads;
        blockDim = {unsigned(threads)};
        for (int i; (i = next++) < x * y;) {
            blockIdx = {unsigned(i % x), unsigned(i / x)};
            for (int t = 0; t < threads; t++) {
                uintptr_t top = reinterpret_cast<uintptr_t>(b.memory.get()) + size_t(t + 1) * STACK;
                void** p = reinterpret_cast<void**>(top / 64 * 64) - FIBER_FRAME;
                std::fill_n(p, FIBER_FRAME, nullptr);
                p[FIBER_START] = reinterpret_cast<void*>(entry);
                b.thread[t] = Thread();
                b.thread[t].stack = p;
            }
            b.left = threads;
            b.waiting = 0;
            threadIdx.x = 0;
            fiber_switch(&b.home, b.thread[0].stack);
        }
    };
    std::vector<std::thread> others;
    for (int i = 1; i < std::min(x * y, int(std::thread::hardware_concurrency())); i++) others.emplace_back(work);
    work();
    for (auto& t : others) t.join();
}

template <class U> inline U __shfl_sync(uint32_t mask, U v, int from) {
    static_assert(sizeof(U) == 4);
    uint32_t i;
    std::memcpy(&i, &v, 4);
    i = emulated::shuffle(i, mask, from);
    std::memcpy(&v, &i, 4);
    return v;
}

template <class U> inline U __shfl_xor_sync(uint32_t mask, U v, int other) {
    return __shfl_sync(mask, v, int(threadIdx.x) % 32 ^ other);
}

// --------------------------------------------------------------------------------------------------------- numbers
using std::max;
using std::min;

inline unsigned max(unsigned a, int b) { return a > unsigned(b) ? a : unsigned(b); }

template <class U> inline U atomicAdd(U* p, U v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
template <class U> inline U atomicOr(U* p, U v) { return __atomic_fetch_or(p, v, __ATOMIC_RELAXED); }

template <class U> inline U atomicMax(U* p, U v) {
    U o = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (o < v && !__atomic_compare_exchange_n(p, &o, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    return o;
}

inline unsigned __dp4a(unsigned a, unsigned b, unsigned c) {
    for (int i = 0; i < 32; i += 8) c += (a >> i & 255) * (b >> i & 255);
    return c;
}

inline int __dp4a(int a, int b, int c) {
    for (int i = 0; i < 32; i += 8) c += int(int8_t(a >> i)) * int(int8_t(b >> i));
    return c;
}

inline int __ffs(unsigned v) { return __builtin_ffs(int(v)); }

inline int __float_as_int(float v) {
    int i;
    std::memcpy(&i, &v, 4);
    return i;
}

inline float __int_as_float(int i) {
    float v;
    std::memcpy(&v, &i, 4);
    return v;
}

inline int __float2int_rn(float v) {
    v = std::nearbyintf(v);
    return v != v ? 0 : v >= 2147483648.f ? 2147483647 : v <= -2147483648.f ? -2147483647 - 1 : int(v);
}

struct half {
    uint16_t bits;
};

inline float __half2float(half h) {
    const int sign = h.bits >> 15, e = h.bits >> 10 & 31, m = h.bits & 1023;
    const float v = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp(float(m + 1024), e - 25) : std::ldexp(float(m), -24);
    return sign ? -v : v;
}

inline half __float2half_rn(float v) {
    const uint16_t sign = std::signbit(v) ? 0x8000 : 0;
    v = std::fabs(v);
    if (v != v) return {uint16_t(sign | 0x7E00)};
    if (v >= 65520.f) return {uint16_t(sign | 0x7C00)};
    int e = 0;
    std::frexp(v, &e);
    e = std::max(e, -13); // v < 2^e, eleven bits
    const int m = int(std::nearbyintf(std::ldexp(v, 11 - e)));
    return {uint16_t(sign + (e < -13 || m < 1024 ? m : ((e + 13) << 10) + m))};
}

// ------------------------------------------------------------------------------------------------- functions of the host
enum cudaError_t { cudaSuccess, cudaErrorMemoryAllocation = 2 };
enum { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice, cudaEventDisableTiming = 2 };
using cudaStream_t = void*;
using cudaEvent_t = void*;

struct cudaDeviceProp {
    char name[256];
};

inline size_t emulated_bytes = 0; // in use

inline const char* cudaGetErrorString(cudaError_t) { return "out of memory"; }

inline cudaError_t cudaGetDeviceCount(int* n) {
    *n = 1;
    return cudaSuccess;
}

inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }

inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) {
    std::strcpy(p->name, "emulation");
    return cudaSuccess;
}

inline cudaError_t cudaMemGetInfo(size_t* left, size_t* all) {
    *all = size_t(1) << 32;
    *left = *all - std::min(*all, emulated_bytes);
    return cudaSuccess;
}

inline cudaError_t cudaMalloc(void** p, size_t n) {
    size_t* o = static_cast<size_t*>(std::aligned_alloc(256, (n + 256 + 255) / 256 * 256));
    if (!o) return cudaErrorMemoryAllocation;
    *o = n;
    emulated_bytes += n;
    *p = reinterpret_cast<char*>(o) + 256;
    std::memset(*p, 0xEE, n); // not zero, as on a GPU
    return cudaSuccess;
}

inline cudaError_t cudaFree(void* p) {
    size_t* o = reinterpret_cast<size_t*>(static_cast<char*>(p) - 256);
    emulated_bytes -= *o;
    std::free(o);
    return cudaSuccess;
}

inline cudaError_t cudaMallocHost(void** p, size_t n) {
    *p = std::malloc(n);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}

inline cudaError_t cudaFreeHost(void* p) {
    std::free(p);
    return cudaSuccess;
}

inline cudaError_t cudaMemcpy(void* to, const void* from, size_t n, int) {
    std::memcpy(to, from, n);
    return cudaSuccess;
}

inline cudaError_t cudaMemcpyAsync(void* to, const void* from, size_t n, int, cudaStream_t) {
    std::memcpy(to, from, n);
    return cudaSuccess;
}

inline cudaError_t cudaStreamCreate(cudaStream_t* s) {
    *s = nullptr;
    return cudaSuccess;
}

inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }

inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) {
    *e = nullptr;
    return cudaSuccess;
}

inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
