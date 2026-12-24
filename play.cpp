// Plays a buffer for experts: play ROUTES SCORES TOKENS LAYERS TOP EXPERTS. ROUTES: int32 [tokens][layers][top], numbers in the
// whole model. SCORES: float [1 + tokens][experts]: what one use adds, then the scores after every token. The expert with the
// lowest score leaves. Reads per token for rooms of 5, 10, 15, 20, 30 and 50 %, after the first eighth.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
using namespace std;
int main(int, char** v) {
    const size_t N = atoll(v[3]), L = atoll(v[4]), K = atoll(v[5]), A = atoll(v[6]);
    vector<int32_t> r(N * L * K);
    vector<float> s((N + 1) * A);
    FILE *f = fopen(v[1], "rb"), *g = fopen(v[2], "rb");
    if (!f || !g || fread(r.data(), 4, r.size(), f) != r.size() || fread(s.data(), 4, s.size(), g) != s.size()) return 1;
    const vector<double> room{.05, .1, .15, .2, .3, .5};
    vector<double> out(room.size());
    vector<thread> pool;
    for (size_t j = 0; j < room.size(); j++)
        pool.emplace_back([&, j] {
            const size_t C = size_t(room[j] * double(A));
            vector<char> in(A), now(A);
            vector<int> here, rank;
            size_t used = 0, reads = 0, tokens = 0;
            for (size_t t = 0; t < N; t++) {
                const float* score = t ? &s[t * A] : nullptr; // after token t - 1
                rank.clear();
                for (size_t e = 0; e < A; e++)
                    if (in[e]) rank.push_back(int(e));
                if (score) sort(rank.begin(), rank.end(), [&](int a, int b) { return score[a] < score[b]; });
                fill(now.begin(), now.end(), 0);
                size_t next = 0;
                const bool count = t * 8 >= N;
                tokens += count;
                for (size_t l = 0; l < L; l++) {
                    const int32_t* x = &r[(t * L + l) * K];
                    for (size_t i = 0; i < K; i++) now[size_t(x[i])] = 1;
                    for (size_t i = 0; i < K; i++) {
                        const size_t e = size_t(x[i]);
                        if (in[e]) continue;
                        reads += count;
                        if (used == C) {
                            while (next < rank.size() && (now[size_t(rank[next])] || !in[size_t(rank[next])])) next++;
                            if (next == rank.size()) continue; // no room at all: passes through
                            in[size_t(rank[next++])] = 0;
                        } else used++;
                        in[e] = 1;
                    }
                }
            }
            out[j] = double(reads) / double(tokens);
        });
    for (auto& t : pool) t.join();
    for (size_t j = 0; j < room.size(); j++) printf("%2.0f%%: %.1f  ", room[j] * 100, out[j]);
    puts("");
}
