// Rounds matrices with error feedback over the inputs and a trellis over the outputs, many matrices at once.
//
// Weights are w = v/4 * a[input] * c[output] with v = (2y+1)*(2+s): centred integers y of b bits with step 1 or 1.5.
// b is 0 (all zero) or 2 to 13. More than 8 bits are rare: inputs of a very large size need them.
// b and s are chosen for blocks of 4 inputs x 32 outputs, so that error + lambda*bits is smallest. The low bits
// Q=y&1, P=y>>1&1 follow the trellis P[i] = Q[i-1]^Q[i+2]^Q[i+3] on the circle 0 4 .. 28 1 5 .. 31, so P costs nothing.
#include <cstdint>
#include <cuda_runtime.h>

constexpr int C = 32, ROWS = 64, KINDS = 19;

struct Job {
    float* W;       // [E][k][n], feedback of earlier blocks included
    const float* U; // [E][k][k], upper factor of the inverse covariance
    const float* a; // [E][k]
    const float* c; // [E][n]
    int16_t* q;     // [E][k][n]: v
    float* err;     // [E][ROWS][n]: for the feedback to later blocks
    uint8_t* kind;  // [E][k/4][n/32]: b | s<<4
    int E, k, n, first;
    float lambda, block; // cost of a bit in steps^2, bits of a block besides its weights
};

// The kinds of blocks: nothing, 2 to 13 bits with step 1, 2 to 7 bits with step 1.5.
__device__ __forceinline__ int bits(int m) { return m == 0 ? 0 : m < 13 ? m + 1 : m - 11; }

__device__ __forceinline__ int label(int s, int q) { return 2 * ((s >> 3 ^ s ^ q) & 1) + (s >> 2 & 1); }

// Expected squared error of a number at distance x from the edge of the range, in steps^2.
__device__ __forceinline__ float edge(float x, int b) {
    const float in = b == 2 ? .33f : .28f;
    return x < 0 ? in : fmaxf(in, (x + .5f) * (x + .5f));
}

__global__ void go(Job j) {
    const int P = j.n / C, e = blockIdx.x / P, p = blockIdx.x % P;
    const int id = threadIdx.x, lane = id & 31, wp = id >> 5, k = j.k, n = j.n;
    const int rows = min(ROWS, k - j.first);
    __shared__ float w[ROWS * C], cost[C * 4], unit[C], d[C], score[24];
    __shared__ int y[C], z[C * 4];
    const float *a = j.a + size_t(e) * k + j.first, *U = j.U + (size_t(e) * k + j.first) * k + j.first;
    const size_t at = (size_t(e) * k + j.first) * n + p * C;
    for (int i = id; i < rows * C; i += 256) w[i] = j.W[at + size_t(i / C) * n + i % C];
    if (id < C) unit[id] = j.c[size_t(e) * n + p * C + id];
    __syncthreads();
    for (int g = 0; g < rows; g += 4) {
        for (int m = 3 * wp; m < 3 * wp + 3; m++) {
            const int s = m > 12, b = bits(m);
            const float st = s ? 1.5f : 1.f, top = float(1 << max(b - 1, 0));
            float sum = 0;
            for (int r = 0; r < 4; r++) {
                const float t = fabsf(w[(g + r) * C + lane] / (a[g + r] * unit[lane])) / st;
                sum += b ? edge(t - top, b) : t * t;
            }
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
            if (!lane) score[m] = m >= KINDS ? 1e30f : sum * st * st + (b ? j.lambda * (128.f * (b - 1) + j.block) : 0.f);
        }
        __syncthreads();
        int m = 0;
        for (int i = 1; i < KINDS; i++)
            if (score[i] < score[m]) m = i;
        const int s = m > 12, b = bits(m), lo = -(1 << max(b - 1, 0)), hi = -lo - 1;
        const float st = s ? 1.5f : 1.f;
        if (!id) j.kind[(size_t(e) * (k / 4) + (j.first + g) / 4) * P + p] = uint8_t(b | s << 4);
        __syncthreads();
        for (int r = 0; r < 4; r++) {
            const int i = g + r;
            if (b) {
                if (id < 4 * C) {
                    const int l = id >> 5;
                    const float u = w[i * C + lane] / (a[i] * unit[lane] * st) - .5f;
                    int v = 4 * int(rintf((u - l) * .25f)) + l;
                    v = min(max(v, lo + ((l - lo) & 3)), hi - ((hi - l) & 3));
                    cost[lane * 4 + l] = (u - v) * (u - v);
                    z[lane * 4 + l] = v;
                }
                __syncthreads();
                const int state = lane & 15, start = 2 * wp + (lane >> 4), side = lane & 16;
                const int pa = state >> 1, pb = pa | 8, la = label(pa, state & 1), lb = label(pb, state & 1);
                float t = state == start ? 0.f : 1e9f;
                unsigned dec = 0;
                for (int o = 0; o < C; o++) {
                    const int col = 4 * (o & 7) + (o >> 3);
                    const float x = __shfl_sync(~0u, t, side | pa) + cost[col * 4 + la],
                                v = __shfl_sync(~0u, t, side | pb) + cost[col * 4 + lb];
                    const bool other = v < x;
                    t = other ? v : x;
                    dec |= unsigned(other) << o;
                }
                if (state == start) score[start] = t;
                __syncthreads();
                int win = 0;
                for (int o = 1; o < 16; o++)
                    if (score[o] < score[win]) win = o;
                if (wp == win >> 1) {
                    int now = win, mine = 0;
                    const int half = (win & 1) << 4;
                    for (int o = C - 1; o >= 0; o--) {
                        const int before = now >> 1 | int(__shfl_sync(~0u, dec, half | now) >> o & 1) << 3;
                        if (lane == o) mine = label(before, now & 1);
                        now = before;
                    }
                    const int col = 4 * (lane & 7) + (lane >> 3);
                    y[col] = z[col * 4 + mine];
                }
                __syncthreads();
            }
            if (id < C) {
                const int v = b ? (2 * y[id] + 1) * (2 + s) : 0;
                const float f = (w[i * C + id] - v * .25f * a[i] * unit[id]) / U[size_t(i) * k + i];
                d[id] = f;
                j.q[at + size_t(i) * n + id] = int16_t(v);
                j.err[(size_t(e) * ROWS + i) * n + p * C + id] = f;
            }
            __syncthreads();
            for (int t = id; t < (rows - i - 1) * C; t += 256) {
                const int l = i + 1 + t / C;
                w[l * C + t % C] -= U[size_t(i) * k + l] * d[t % C];
            }
            __syncthreads();
        }
    }
}

extern "C" int zg_round(Job* j) {
    go<<<j->E * (j->n / C), 256>>>(*j);
    return int(cudaGetLastError());
}
