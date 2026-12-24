// The rows of the table of n-grams with the code of qwen4.py, on a CPU: the same search as Code.search.
//   c++ -std=c++20 -O3 -march=native -shared -fPIC grams.cpp -o grams.so -lpthread
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {
constexpr int STEPS = 64, OLD = 128, NEW = 8, LANES = 16; // pairs of a row, states, ways into a state
struct Book {
    alignas(64) float a[NEW][OLD], b[NEW][OLD], size[NEW][OLD]; // [low bits][new state]
};

// Closed rings of 192 bits for one row of 128 numbers.
void row(const Book& t, const float* x, uint8_t* out) {
    alignas(64) float cost[OLD] = {}, from[NEW][OLD], best[OLD];
    alignas(64) int32_t low[OLD];
    static thread_local uint8_t back[2 * STEPS][OLD];
    for (int i = 0; i < 2 * STEPS; i++) {
        const float u = -2 * x[2 * (i % STEPS)], v = -2 * x[2 * (i % STEPS) + 1];
        for (int l = 0; l < NEW; l++)
            for (int s = 0; s < OLD; s++) from[l][s] = cost[(s * NEW + l) & (OLD - 1)];
        for (int s = 0; s < OLD; s++) best[s] = 1e30f, low[s] = 0;
        for (int l = 0; l < NEW; l++) {
            const float *a = t.a[l], *b = t.b[l], *z = t.size[l], *f = from[l];
            for (int s = 0; s < OLD; s++) {
                const float c = z[s] + u * a[s] + v * b[s] + f[s];
                const bool less = c < best[s];
                best[s] = less ? c : best[s];
                low[s] = less ? l : low[s];
            }
        }
        for (int s = 0; s < OLD; s++) cost[s] = best[s], back[i][s] = uint8_t(low[s]);
    }
    int state = int(std::min_element(cost, cost + OLD) - cost), code[2 * STEPS];
    for (int i = 2 * STEPS - 1; i >= 0; i--) {
        code[i] = state << 3 | back[i][state];
        state = code[i] & (OLD - 1);
    }
    uint32_t bits = 0;
    int have = 0;
    for (int i = 0; i < STEPS; i++) { // the pairs from the middle of both laps
        bits |= uint32_t(code[i < STEPS / 2 ? STEPS + i : i] & 7) << have;
        for (have += 3; have >= 8; have -= 8, bits >>= 8) *out++ = uint8_t(bits);
    }
}
} // namespace

// half: rows of 128 numbers in bfloat16. scale: of every row. book: [1024, 2].
extern "C" void encode(const uint16_t* half, const float* scale, int64_t n, const float* book, uint8_t* out, int threads) {
    Book t;
    for (int c = 0; c < NEW * OLD; c++) {
        const float a = book[2 * c], b = book[2 * c + 1];
        t.a[c % NEW][c / NEW] = a, t.b[c % NEW][c / NEW] = b, t.size[c % NEW][c / NEW] = a * a + b * b;
    }
    std::atomic<int64_t> next{0};
    std::vector<std::thread> team;
    for (int i = 0; i < threads; i++)
        team.emplace_back([&] {
            float x[2 * STEPS];
            for (int64_t a; (a = next.fetch_add(1024)) < n;)
                for (int64_t r = a; r < std::min(n, a + 1024); r++) {
                    for (int j = 0; j < 2 * STEPS; j++) {
                        const uint32_t w = uint32_t(half[r * 2 * STEPS + j]) << 16;
                        std::memcpy(x + j, &w, 4);
                        x[j] /= scale[r];
                    }
                    row(t, x, out + r * 24);
                }
        });
    for (auto& t : team) t.join();
}
