// Real experts of V4 times one row on the GPU, with exact sums, against the CPU. one FILE.part COUNT
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../../big/hy/src/grid.hpp"
#include "../../big/hy/src/model.hpp"
#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <thread>
#include <atomic>
#include <unistd.h>
namespace zd { uint32_t checksum(const uint8_t*, size_t); }
using namespace zd; using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count() * 1e3; }
static const char* SOURCE = R"(
#include <metal_stdlib>
using namespace metal;
#define ONES 0x01010101u
struct Lanes { uint4 o[8]; };
template <int L> inline Lanes spread(device const uint4* p) {
  Lanes r; uint4 v[7];
  for (int i = 0; i < L; i++) v[i] = p[i];
  if (L == 1) for (int k = 0; k < 8; k++) r.o[k] = (v[0] >> k) & ONES;
  else if (L == 2) for (int i = 0; i < 2; i++) for (int k = 0; k < 4; k++) r.o[2 * k + i] = (v[i] >> (2 * k)) & (ONES * 3);
  else if (L == 3) {
    for (int i = 0; i < 3; i++) { r.o[i] = v[i] & (ONES * 7); r.o[3 + i] = (v[i] >> 3) & (ONES * 7); }
    r.o[6] = ((v[0] >> 5) & (ONES * 6)) | ((v[2] >> 7) & ONES);
    r.o[7] = ((v[1] >> 5) & (ONES * 6)) | ((v[2] >> 6) & ONES);
  } else if (L == 4) for (int i = 0; i < 4; i++) { r.o[i] = v[i] & (ONES * 15); r.o[4 + i] = (v[i] >> 4) & (ONES * 15); }
  else if (L == 5) {
    for (int i = 0; i < 5; i++) r.o[i] = v[i] & (ONES * 31);
    r.o[5] = ((v[0] >> 3) & (ONES * 28)) | ((v[1] >> 6) & (ONES * 3));
    r.o[6] = ((v[2] >> 3) & (ONES * 28)) | ((v[3] >> 6) & (ONES * 3));
    r.o[7] = ((v[4] >> 3) & (ONES * 28)) | ((v[1] >> 4) & (ONES * 2)) | ((v[3] >> 5) & ONES);
  } else if (L == 6) {
    for (int i = 0; i < 6; i++) r.o[i] = v[i] & (ONES * 63);
    for (int k = 0; k < 2; k++) r.o[6 + k] = ((v[3 * k] >> 2) & (ONES * 48)) | ((v[3 * k + 1] >> 4) & (ONES * 12)) | ((v[3 * k + 2] >> 6) & (ONES * 3));
  } else {
    for (int i = 0; i < 7; i++) r.o[i] = v[i] & (ONES * 127);
    r.o[7] = ((v[0] >> 1) & (ONES * 64)) | ((v[1] >> 2) & (ONES * 32)) | ((v[2] >> 3) & (ONES * 16)) | ((v[3] >> 4) & (ONES * 8)) | ((v[4] >> 5) & (ONES * 4)) | ((v[5] >> 6) & (ONES * 2)) | ((v[6] >> 7) & ONES);
  }
  return r;
}
// y + 2^(B-1)
template <int B> inline Lanes lanes(device const uint4* p) {
  constexpr int L = B > 8 ? 6 : B - 1;
  const Lanes a = spread<L>(p);
  const uint4 f[12] = {a.o[7].wxyz, a.o[0], a.o[1], a.o[2], a.o[3], a.o[4], a.o[5], a.o[6], a.o[7], a.o[0].yzwx, a.o[1].yzwx, a.o[2].yzwx};
  Lanes r;
  for (int j = 0; j < 8; j++) {
    const uint4 g = f[j + 1], q = f[j] ^ f[j + 3] ^ f[j + 4];
    r.o[j] = ((g & 0xFEFEFEFEu) << 1) | (g & ONES) | ((q & ONES) << 1);
    if (B == 2) r.o[j] ^= ONES * 2;
    if (B == 8) r.o[j] ^= 0x80808080u;
  }
  return r;
}
struct Sums { int4 a[8]; };
// Times four inputs.
template <bool SIGNED> inline void dots(thread Sums& s, thread const Lanes& w, int4 e) {
  for (int j = 0; j < 8; j++) {
    const uint4 o = w.o[j];
    if (SIGNED) s.a[j] += (int4(o << 24) >> 24) * e.x + (int4(o << 16) >> 24) * e.y + (int4(o << 8) >> 24) * e.z + (int4(o) >> 24) * e.w;
    else s.a[j] += int4(o & 255) * e.x + int4((o >> 8) & 255) * e.y + int4((o >> 16) & 255) * e.z + int4(o >> 24) * e.w;
  }
}
struct Job { uint k, panels, grid; };
template <int B> inline void run(thread Sums& s, thread Sums& high, thread int& fix, int rest, device const uchar* group, device const uchar* p, uint n, uint tid, device const short4* x, uint first) {
  constexpr int L = B > 8 ? 6 : B - 1;
  for (uint i = tid; i < n; i += 32) {
    device const uint4* q = (device const uint4*)(p + size_t(i) * 16 * (B - 1));
    const int4 e = int4(x[first + group[i]]);
    const Lanes w = lanes<B>(q);
    dots<B == 8>(s, w, e);
    fix += rest * (e.x + e.y + e.z + e.w);
    if (B > 8) { const Lanes h = spread<(B > 8 ? B - 7 : 1)>(q + L); dots<false>(high, h, e); }
  }
}
kernel void grid(device const uchar* base [[buffer(0)]], constant Job& job [[buffer(1)]], device const short4* x [[buffer(2)]], device int* out [[buffer(3)]],
    uint panel [[threadgroup_position_in_grid]], uint tid [[thread_index_in_simdgroup]]) {
  device const uchar* p = base + size_t(((device const uint*)(base + job.grid))[panel]) * 16;
  Sums a = {}, b = {}, c = {}; int fix = 0;
  for (uint first = 0; first < job.k / 4; first += 256) {
    ushort count[16]; uint n = 0;
    for (int i = 0; i < 16; i++) { count[i] = ((device const ushort*)p)[i]; n += count[i]; }
    device const uchar* group = p + 32;
    p = group + (n + 15) / 16 * 16;
#define RUN(I, B, T, S) if (count[I]) { run<B>(S, c, fix, B == 8 ? T : -T * ((1 << B) - 1), group, p, count[I], tid, x, first); group += count[I]; p += size_t(count[I]) * 16 * (B - 1); }
    RUN(0, 2, 2, a) RUN(1, 3, 2, a) RUN(2, 4, 2, a) RUN(3, 5, 2, a) RUN(4, 6, 2, a) RUN(5, 7, 2, a) RUN(6, 8, 2, a)
    RUN(7, 2, 3, b) RUN(8, 3, 3, b) RUN(9, 4, 3, b) RUN(10, 5, 3, b) RUN(11, 6, 3, b) RUN(12, 7, 3, b) RUN(13, 9, 2, a) RUN(14, 11, 2, a) RUN(15, 13, 2, a)
  }
  fix = simd_sum(fix);
  for (int j = 0; j < 8; j++) {
    const int4 v = simd_sum(a.a[j] * 4 + b.a[j] * 6 + c.a[j] * 512) + fix;
    if (tid == 0) *(device int4*)(out + panel * 32 + 4 * j) = v;
  }
}
// Products of 16 bits: two halves of a word hold the bytes of two inputs each.
struct Half { short4 a[8]; };
template <int B> inline void add(thread Sums& s, thread const Lanes& w, short4 e) {
  for (int j = 0; j < 8; j++) {
    const uint4 o = w.o[j];
    const ushort4 lo = ushort4(o), hi = ushort4(o >> 16);
    if (B <= 5) { // below 32: four products and their sum stay within 16 bits
      s.a[j] += int4(short4(lo & 255) * e.x + short4(lo >> 8) * e.y + short4(hi & 255) * e.z + short4(hi >> 8) * e.w);
    } else if (B <= 7) {
      s.a[j] += int4(short4(lo & 255) * e.x + short4(lo >> 8) * e.y) + int4(short4(hi & 255) * e.z + short4(hi >> 8) * e.w);
    } else if (B == 8) {
      s.a[j] += int4((short4(lo << 8) >> 8) * e.x + (short4(lo) >> 8) * e.y) + int4((short4(hi << 8) >> 8) * e.z + (short4(hi) >> 8) * e.w);
    }
  }
}
template <int B> inline void run2(thread Sums& s, thread Sums& high, thread int& fix, int rest, device const uchar* group, device const uchar* p, uint n, uint tid, device const short4* x, uint first) {
  constexpr int L = B > 8 ? 6 : B - 1, W = B > 8 ? 7 : B;
  for (uint i = tid; i < n; i += 32) {
    device const uint4* q = (device const uint4*)(p + size_t(i) * 16 * (B - 1));
    const short4 e = x[first + group[i]];
    const Lanes w = lanes<B>(q);
    const short4 e1 = clamp(e, short4(-127), short4(127)), e2 = e - e1;
    add<W>(s, w, e1);
    if (any(e2 != 0)) add<W>(s, w, e2);
    fix += rest * (int(e.x) + e.y + e.z + e.w);
    if (B > 8) { const Lanes h = spread<(B > 8 ? B - 7 : 1)>(q + L); add<7>(high, h, e1); if (any(e2 != 0)) add<7>(high, h, e2); }
  }
}
kernel void grid2(device const uchar* base [[buffer(0)]], constant Job& job [[buffer(1)]], device const short4* x [[buffer(2)]], device int* out [[buffer(3)]],
    uint panel [[threadgroup_position_in_grid]], uint tid [[thread_index_in_simdgroup]]) {
  device const uchar* p = base + size_t(((device const uint*)(base + job.grid))[panel]) * 16;
  Sums a = {}, b = {}, c = {}; int fix = 0;
  for (uint first = 0; first < job.k / 4; first += 256) {
    ushort count[16]; uint n = 0;
    for (int i = 0; i < 16; i++) { count[i] = ((device const ushort*)p)[i]; n += count[i]; }
    device const uchar* group = p + 32;
    p = group + (n + 15) / 16 * 16;
#undef RUN
#define RUN(I, B, T, S) if (count[I]) { run2<B>(S, c, fix, B == 8 ? T : -T * ((1 << B) - 1), group, p, count[I], tid, x, first); group += count[I]; p += size_t(count[I]) * 16 * (B - 1); }
    RUN(0, 2, 2, a) RUN(1, 3, 2, a) RUN(2, 4, 2, a) RUN(3, 5, 2, a) RUN(4, 6, 2, a) RUN(5, 7, 2, a) RUN(6, 8, 2, a)
    RUN(7, 2, 3, b) RUN(8, 3, 3, b) RUN(9, 4, 3, b) RUN(10, 5, 3, b) RUN(11, 6, 3, b) RUN(12, 7, 3, b) RUN(13, 9, 2, a) RUN(14, 11, 2, a) RUN(15, 13, 2, a)
  }
  fix = simd_sum(fix);
  for (int j = 0; j < 8; j++) {
    const int4 v = simd_sum(a.a[j] * 4 + b.a[j] * 6 + c.a[j] * 512) + fix;
    if (tid == 0) *(device int4*)(out + panel * 32 + 4 * j) = v;
  }
}
// Third kernel. A thread does one word of each lane, so 8 columns of a block, and 8 blocks share a group of 32 threads. One product
// of 32 bits gives a sum of two products: (a + b 2^16)(y + x 2^16) = ay + 2^16 (ax + by) modulo 2^32.
template <int L> inline void spread1(thread const uint* v, thread uint* r) {
  if (L == 1) for (int k = 0; k < 8; k++) r[k] = (v[0] >> k) & ONES;
  else if (L == 2) for (int i = 0; i < 2; i++) for (int k = 0; k < 4; k++) r[2 * k + i] = (v[i] >> (2 * k)) & (ONES * 3);
  else if (L == 3) {
    for (int i = 0; i < 3; i++) { r[i] = v[i] & (ONES * 7); r[3 + i] = (v[i] >> 3) & (ONES * 7); }
    r[6] = ((v[0] >> 5) & (ONES * 6)) | ((v[2] >> 7) & ONES);
    r[7] = ((v[1] >> 5) & (ONES * 6)) | ((v[2] >> 6) & ONES);
  } else if (L == 4) for (int i = 0; i < 4; i++) { r[i] = v[i] & (ONES * 15); r[4 + i] = (v[i] >> 4) & (ONES * 15); }
  else if (L == 5) {
    for (int i = 0; i < 5; i++) r[i] = v[i] & (ONES * 31);
    r[5] = ((v[0] >> 3) & (ONES * 28)) | ((v[1] >> 6) & (ONES * 3));
    r[6] = ((v[2] >> 3) & (ONES * 28)) | ((v[3] >> 6) & (ONES * 3));
    r[7] = ((v[4] >> 3) & (ONES * 28)) | ((v[1] >> 4) & (ONES * 2)) | ((v[3] >> 5) & ONES);
  } else if (L == 6) {
    for (int i = 0; i < 6; i++) r[i] = v[i] & (ONES * 63);
    for (int k = 0; k < 2; k++) r[6 + k] = ((v[3 * k] >> 2) & (ONES * 48)) | ((v[3 * k + 1] >> 4) & (ONES * 12)) | ((v[3 * k + 2] >> 6) & (ONES * 3));
  } else {
    for (int i = 0; i < 7; i++) r[i] = v[i] & (ONES * 127);
    r[7] = ((v[0] >> 1) & (ONES * 64)) | ((v[1] >> 2) & (ONES * 32)) | ((v[2] >> 3) & (ONES * 16)) | ((v[3] >> 4) & (ONES * 8)) | ((v[4] >> 5) & (ONES * 4)) | ((v[5] >> 6) & (ONES * 2)) | ((v[6] >> 7) & ONES);
  }
}
struct Eight { int a[8]; };
template <int B, int EACH> inline void run3(thread Eight& s, thread Eight& high, thread int& fix, int rest, device const uchar* group, device const uchar* p, uint n, uint tid, device const short4* x, uint first) {
  constexpr int L = B > 8 ? 6 : B - 1;
  const uint c = tid & 3, before = (c + 3) & 3, after = (c + 1) & 3;
  uint sum[8] = {}; int open = 0;
  for (uint i = tid >> 2; i < n; i += 8) {
    device const uint* q = (device const uint*)(p + size_t(i) * 16 * (B - 1));
    const int4 e = int4(x[first + group[i]]);
    uint v[7], g[8];
    for (int l = 0; l < L; l++) v[l] = q[4 * l + c];
    spread1<L>(v, g);
    // The lowest bits of the lanes -1 and 8, 9, 10.
    const uint m = L == 1 ? q[before] >> 7 : L == 2 ? q[4 + before] >> 6 : L == 3 ? q[8 + before] >> 6 : L == 4 ? q[12 + before] >> 4 : L == 5 ? q[12 + before] >> 5 : L == 6 ? q[20 + before] >> 6 : q[24 + before] >> 7;
    const uint n0 = q[after], n1 = L == 1 ? n0 >> 1 : q[4 + after], n2 = L == 1 ? n0 >> 2 : L == 2 ? n0 >> 2 : q[8 + after];
    const uint f[12] = {m, g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], n0, n1, n2};
    const uint even = (uint(e.x) << 16) + uint(e.z), odd = (uint(e.y) << 16) + uint(e.w);
    for (int j = 0; j < 8; j++) {
      const uint w = g[j], z = f[j] ^ f[j + 3] ^ f[j + 4];
      uint y = ((w & 0xFEFEFEFEu) << 1) | (w & ONES) | ((z & ONES) << 1);
      if (B == 2) y ^= ONES * 2;
      if (B <= 6) sum[j] += (y & 0x00FF00FFu) * even + ((y >> 8) & 0x00FF00FFu) * odd;
      else if (B == 8) { y ^= 0x80808080u; s.a[j] += (int(y << 24) >> 24) * e.x + (int(y << 16) >> 24) * e.y + (int(y << 8) >> 24) * e.z + (int(y) >> 24) * e.w; }
      else s.a[j] += int(y & 255) * e.x + int((y >> 8) & 255) * e.y + int((y >> 16) & 255) * e.z + int(y >> 24) * e.w;
    }
    if (B <= 6 && ++open == EACH) { for (int j = 0; j < 8; j++) { s.a[j] += int(sum[j] + 0x8000u) >> 16; sum[j] = 0; } open = 0; }
    fix += rest * (e.x + e.y + e.z + e.w);
    if (B > 8) {
      constexpr int H = B > 8 ? B - 7 : 1;
      for (int l = 0; l < H; l++) v[l] = q[4 * (L + l) + c];
      spread1<H>(v, g);
      for (int j = 0; j < 8; j++) { const uint y = g[j]; high.a[j] += int(y & 255) * e.x + int((y >> 8) & 255) * e.y + int((y >> 16) & 255) * e.z + int(y >> 24) * e.w; }
    }
  }
  if (B <= 6) for (int j = 0; j < 8; j++) s.a[j] += int(sum[j] + 0x8000u) >> 16;
}
kernel void grid3(device const uchar* base [[buffer(0)]], constant Job& job [[buffer(1)]], device const short4* x [[buffer(2)]], device int* out [[buffer(3)]],
    uint panel [[threadgroup_position_in_grid]], uint tid [[thread_index_in_simdgroup]]) {
  device const uchar* p = base + size_t(((device const uint*)(base + job.grid))[panel]) * 16;
  Eight a = {}, b = {}, c = {}; int fix = 0;
  for (uint first = 0; first < job.k / 4; first += 256) {
    ushort count[16]; uint n = 0;
    for (int i = 0; i < 16; i++) { count[i] = ((device const ushort*)p)[i]; n += count[i]; }
    device const uchar* group = p + 32;
    p = group + (n + 15) / 16 * 16;
#undef RUN
#define RUN(I, B, T, S, EACH) if (count[I]) { run3<B, EACH>(S, c, fix, B == 8 ? T : -T * ((1 << B) - 1), group, p, count[I], tid, x, first); group += count[I]; p += size_t(count[I]) * 16 * (B - 1); }
    RUN(0, 2, 2, a, 10) RUN(1, 3, 2, a, 4) RUN(2, 4, 2, a, 2) RUN(3, 5, 2, a, 1) RUN(4, 6, 2, a, 1) RUN(5, 7, 2, a, 1) RUN(6, 8, 2, a, 1)
    RUN(7, 2, 3, b, 10) RUN(8, 3, 3, b, 4) RUN(9, 4, 3, b, 2) RUN(10, 5, 3, b, 1) RUN(11, 6, 3, b, 1) RUN(12, 7, 3, b, 1) RUN(13, 9, 2, a, 1) RUN(14, 11, 2, a, 1) RUN(15, 13, 2, a, 1)
  }
  fix = simd_sum(fix) / 4;
  for (int j = 0; j < 8; j++) {
    int v = a.a[j] * 4 + b.a[j] * 6 + c.a[j] * 512;
    v += simd_shuffle_xor(v, 4); v += simd_shuffle_xor(v, 8); v += simd_shuffle_xor(v, 16);
    if (tid < 4) out[panel * 32 + 4 * j + tid] = v + fix;
  }
}
kernel void empty(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i]++; }
)";
struct Job { uint32_t k, panels, grid; };
int main(int, char** arg) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError* e = nil;
        MTLCompileOptions* how = [MTLCompileOptions new];
        id<MTLLibrary> lib = [d newLibraryWithSource:@(SOURCE) options:how error:&e];
        if (!lib) { printf("%s\n", e.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> grid = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"grid"] error:&e], grid2 = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"grid2"] error:&e], grid3 = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"grid3"] error:&e], empty = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"empty"] error:&e];
        if (!grid) { printf("%s\n", e.localizedDescription.UTF8String); return 1; }
        printf("%s, width %lu, most threads %lu\n", d.name.UTF8String, grid.threadExecutionWidth, grid.maxTotalThreadsPerThreadgroup);
        id<MTLCommandQueue> q = [d newCommandQueue];
        // How long does a round take in which the GPU does nothing?
        { id<MTLBuffer> o = [d newBufferWithLength:16384 options:0]; id<MTLSharedEvent> ev = [d newSharedEvent]; uint64_t turn = 0;
          for (int how = 0; how < 3; how++) { std::vector<double> t; for (int i = 0; i < 300; i++) { const auto w = Clock::now(); id<MTLCommandBuffer> b = [q commandBufferWithUnretainedReferences]; id<MTLComputeCommandEncoder> c = [b computeCommandEncoder]; [c setComputePipelineState:empty]; [c setBuffer:o offset:0 atIndex:0]; [c dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; [c endEncoding];
              if (how) [b encodeSignalEvent:ev value:++turn]; [b commit]; if (!how) [b waitUntilCompleted]; else while (ev.signaledValue < turn) if (how == 1) sched_yield(); t.push_back(ms(w)); }
            std::sort(t.begin(), t.end()); printf("empty round %s: median %.3f ms, best %.3f, 95%% %.3f\n", how == 0 ? "wait" : how == 1 ? "event" : "spin", t[150], t[0], t[285]); } }
        const int fd = open(arg[1], O_RDONLY), count = atoi(arg[2]); fcntl(fd, F_NOCACHE, 1); Header h; if (pread(fd, &h, sizeof h, 0) != sizeof h) return 1;
        std::vector<ExpertFile> all(size_t(h.layers * (h.experts + 1))); if (pread(fd, all.data(), all.size() * 16, h.expert) != ssize_t(all.size() * 16)) return 1;
        const int D = int(h.dim), H = int(h.hidden); std::vector<uint8_t*> at; std::vector<id<MTLBuffer>> buffer; double bytes = 0;
        for (size_t i = 0; i < all.size() && int(at.size()) < count; i += 29) { const ExpertFile& x = all[i]; uint64_t v[2]; if (pread(fd, v, 16, x.at() + x.bytes / 2 / 16 * 16) != 16 || !(v[0] | v[1])) continue; const size_t n = (x.bytes + 16383) / 16384 * 16384;
            uint8_t* p = (uint8_t*)mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0); if (pread(fd, p, n, x.at()) < ssize_t(x.bytes) || checksum(p, x.bytes) != x.check) { munmap(p, n); continue; }
            at.push_back(p); buffer.push_back([d newBufferWithBytesNoCopy:p length:n options:MTLResourceStorageModeShared deallocator:nil]); bytes += x.bytes; }
        const int N = int(at.size()); printf("%d experts, %.1f MB each\n", N, bytes / N / 1e6);
        // Inputs: any numbers of 9 bits with few beyond 7.
        const size_t d0 = size_t(D); std::vector<int8_t> x(d0), rest(d0); std::vector<int32_t> sum(d0 / 4); id<MTLBuffer> X = [d newBufferWithLength:size_t(D) * 2 options:0], O = [d newBufferWithLength:size_t(N) * (2 * H + D) * 4 options:0]; uint32_t seed = 7; auto rnd = [&] { seed = seed * 1664525 + 1013904223; return seed >> 16; };
        for (int i = 0; i < D; i++) { const int v = i % 97 ? int(rnd() % 101) - 50 : int(rnd() % 401) - 200; x[size_t(i)] = int8_t(std::clamp(v, -128, 127)); rest[size_t(i)] = int8_t(v - x[size_t(i)]); sum[size_t(i / 4)] += v; ((int16_t*)X.contents)[i] = int16_t(v); }
        std::vector<int32_t> want(size_t(N) * size_t(2 * H + D)); const Row row{x.data(), rest.data(), sum.data()};
        for (int threads : {1, 4}) { double best = 1e9; for (int turn = 0; turn < 4; turn++) { std::atomic<int> next{0}; const auto w = Clock::now(); std::vector<std::thread> crew; for (int c = 0; c < threads; c++) crew.emplace_back([&] { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0); alignas(64) int32_t acc[32]; for (int i; (i = next++) < N;) { const Expert g(at[size_t(i)], D, H, h.kind == 3); for (int m = 0; m < 2; m++) for (int p = 0; p < g.t[m].panels; p++) { grid_dot(g.t[m], p, 1, &row, acc); memcpy(&want[size_t(i) * size_t(2 * H + D) + size_t(m * 2 * H + p * 32)], acc, 128); } } }); for (auto& c : crew) c.join(); best = std::min(best, ms(w)); }
            printf("CPU, %d threads: %.3f ms per expert, %.1f GB/s\n", threads, best / N, bytes / best / 1e6); }
        // Both at the same time: they take experts from one list until it is empty.
        for (int cpus : {0, 2, 3, 4}) { double best = 1e9; int share = 0; for (int turn = 0; turn < 10; turn++) { const int ALL = 4 * N; std::atomic<int> next{0}; std::atomic<int> gpus{0}; const auto w = Clock::now(); std::vector<std::thread> crew;
            for (int c = 0; c < cpus; c++) crew.emplace_back([&] { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0); alignas(64) int32_t acc[32]; for (int i; (i = next++) < ALL;) { const Expert g(at[size_t(i % N)], D, H, h.kind == 3); for (int m = 0; m < 2; m++) for (int p = 0; p < g.t[m].panels; p++) grid_dot(g.t[m], p, 1, &row, acc); } });
            std::vector<id<MTLCommandBuffer>> run; // two rounds are always on their way
            for (;;) { const int first = next.fetch_add(6); if (first >= ALL) break; id<MTLCommandBuffer> b = [q commandBufferWithUnretainedReferences]; id<MTLComputeCommandEncoder> c = [b computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; [c setComputePipelineState:grid3]; [c setBuffer:X offset:0 atIndex:2];
                for (int k = first; k < std::min(ALL, first + 6); k++) { const int i = k % N; const Expert g(at[size_t(i)], D, H, h.kind == 3); [c setBuffer:buffer[size_t(i)] offset:0 atIndex:0]; gpus++;
                    for (int m = 0; m < 2; m++) { const Job j{uint32_t(g.t[m].k), uint32_t(g.t[m].panels), uint32_t((const uint8_t*)g.t[m].grid - at[size_t(i)])}; [c setBytes:&j length:sizeof j atIndex:1]; [c setBuffer:O offset:(size_t(i) * size_t(2 * H + D) + size_t(m * 2 * H)) * 4 atIndex:3]; [c dispatchThreadgroups:MTLSizeMake(size_t(j.panels), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; } }
                [c endEncoding]; [b commit]; run.push_back(b); if (run.size() >= 2) [run[run.size() - 2] waitUntilCompleted]; }
            if (run.size()) [run.back() waitUntilCompleted];
            for (auto& c : crew) c.join(); if (const double t = ms(w) / ALL; t < best) best = t, share = gpus * 100 / ALL; }
            printf("GPU and %d CPU threads: %.3f ms per expert, %.1f GB/s, the GPU did %d%%\n", cpus, best, bytes / N / best / 1e6, share); }
        for (id<MTLComputePipelineState> kernel in @[grid, grid3]) for (int together : {N, 7}) { double best = 1e9, wall = 1e9; for (int turn = 0; turn < 12; turn++) { memset(O.contents, 0, O.length); double gpu = 0; const auto w = Clock::now();
            for (int first = 0; first < N; first += together) { id<MTLCommandBuffer> b = [q commandBufferWithUnretainedReferences]; id<MTLComputeCommandEncoder> c = [b computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; [c setComputePipelineState:kernel]; [c setBuffer:X offset:0 atIndex:2];
                for (int i = first; i < std::min(N, first + together); i++) { const Expert g(at[size_t(i)], D, H, h.kind == 3); [c setBuffer:buffer[size_t(i)] offset:0 atIndex:0];
                    for (int m = 0; m < 2; m++) { const Job j{uint32_t(g.t[m].k), uint32_t(g.t[m].panels), uint32_t((const uint8_t*)g.t[m].grid - at[size_t(i)])}; [c setBytes:&j length:sizeof j atIndex:1]; [c setBuffer:O offset:(size_t(i) * size_t(2 * H + D) + size_t(m * 2 * H)) * 4 atIndex:3]; [c dispatchThreadgroups:MTLSizeMake(size_t(j.panels), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; } }
                [c endEncoding]; [b commit]; [b waitUntilCompleted]; if (b.error) printf("%s\n", b.error.localizedDescription.UTF8String); gpu += (b.GPUEndTime - b.GPUStartTime) * 1e3; }
            best = std::min(best, gpu); wall = std::min(wall, ms(w)); }
            size_t wrong = 0; for (size_t i = 0; i < want.size(); i++) wrong += ((int32_t*)O.contents)[i] != want[i];
            printf("GPU %d, %d experts per round: %.3f ms per expert (with waiting %.3f), %.1f GB/s, %zu of %zu sums wrong\n", kernel == grid ? 1 : 3, together, best / N, wall / N, bytes / best / 1e6, wrong, want.size()); }
    }
}
