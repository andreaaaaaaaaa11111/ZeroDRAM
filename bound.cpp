// The fewest reads that any rule could reach (it knows the future) against counts that fade: bound ROUTES LAYERS TOKENS TOP EXPERTS
// ROUTES holds bytes [layers][tokens][top], 255: none. One token per pass, as when a model writes.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>
using namespace std;
int main(int, char** v) {
    const int L = atoi(v[2]), N = atoi(v[3]), K = atoi(v[4]), E = atoi(v[5]), all = L * E;
    vector<uint8_t> r(size_t(L) * N * K);
    FILE* f = fopen(v[1], "rb");
    if (!f || fread(r.data(), 1, r.size(), f) != r.size()) return 1;
    vector<int> seq, at; // experts in the order of their use, the token of each use
    for (int t = 0; t < N; t++)
        for (int l = 0; l < L; l++)
            for (int i = 0; i < K; i++)
                if (const int e = r[(size_t(l) * N + t) * K + i]; e < E) seq.push_back(l * E + e), at.push_back(t);
    const int n = int(seq.size()), never = 1 << 30, warm = N / 4;
    vector<int> next(n), last(all, never);
    for (int i = n; i--;) next[i] = last[seq[i]], last[seq[i]] = i;
    for (const double share : {.05, .1, .2, .3, .5}) {
        const size_t room = size_t(share * all);
        // knows the future
        set<pair<int, int>> in;
        vector<int> key(all, -1);
        long best = 0;
        for (int i = 0; i < n; i++) {
            const int e = seq[i];
            if (key[e] >= 0) in.erase({key[e], e});
            else {
                best += at[i] >= warm;
                if (in.size() >= room) {
                    auto w = prev(in.end());
                    key[w->second] = -1;
                    in.erase(w);
                }
            }
            in.insert({key[e] = next[i], e});
        }
        printf("room for %2.0f%%: uses %.0f, best %.1f |", share * 100, double(n) / N, double(best) / (N - warm));
        for (const double half : {5., 10., 20., 40.}) {
            // counts that fade: log of the count at time 0, so the order does not change with time
            set<pair<double, int>> s;
            vector<double> c(all, -1e18);
            vector<char> here(all);
            long reads = 0;
            for (int i = 0; i < n; i++) {
                const int e = seq[i];
                const double now = at[i] / half;
                if (here[e]) s.erase({c[e], e});
                else {
                    reads += at[i] >= warm;
                    if (s.size() >= room) {
                        here[s.begin()->second] = 0;
                        s.erase(s.begin());
                    }
                }
                c[e] = now + log2(1 + exp2(max(c[e] - now, -60.)));
                here[e] = 1;
                s.insert({c[e], e});
            }
            printf(" half life %.0f: %.1f", half, double(reads) / (N - warm));
        }
        printf("\n");
    }
}
