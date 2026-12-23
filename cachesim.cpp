// How many experts must be read for a token, for several ways to choose what stays in memory.
// cachesim ROUTES LAYERS TOKENS TOP EXPERTS [tokens per pass]: ROUTES holds bytes [layers][tokens][top]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <queue>
#include <set>
#include <vector>
using namespace std;

int main(int, char** v) {
    const int L = atoi(v[2]), N = atoi(v[3]), K = atoi(v[4]), E = atoi(v[5]), P = v[6] ? atoi(v[6]) : 1;
    vector<uint8_t> r(size_t(L) * N * K);
    FILE* f = fopen(v[1], "rb");
    if (!f || fread(r.data(), 1, r.size(), f) != r.size()) return 1;
    // Accesses: the different experts of every layer for P tokens at once.
    vector<int> a;
    for (int t = 0; t + P <= N; t += P)
        for (int l = 0; l < L; l++) {
            set<int> s;
            for (int i = 0; i < P * K; i++) s.insert(r[(size_t(l) * N + t) * K + i]);
            for (int e : s) a.push_back(l * E + e);
        }
    const int all = L * E, tokens = N / P * P, warm = int(a.size() / 4);
    printf("%d tokens at once: %.1f different experts per token\n", P, double(a.size()) / tokens);
    vector<int> next(a.size());
    {
        vector<int> last(all, 1 << 30);
        for (int i = int(a.size()); i--;) {
            next[i] = last[a[i]];
            last[a[i]] = i;
        }
    }
    vector<long> uses(all);
    for (int x : a) uses[x]++;
    for (double share : {.05, .1, .2, .3, .4, .5, .6, .7, .8}) {
        const int room = int(share * all);
        const auto rate = [&](long miss) { return double(miss) / (tokens * .75); };
        double out[6];
        { // least recently used
            list<int> q;
            vector<list<int>::iterator> at(all, q.end());
            long miss = 0;
            for (int i = 0; i < int(a.size()); i++) {
                const int x = a[i];
                if (at[x] != q.end())
                    q.erase(at[x]);
                else {
                    miss += i >= warm;
                    if (int(q.size()) == room) {
                        at[q.back()] = q.end();
                        q.pop_back();
                    }
                }
                q.push_front(x);
                at[x] = q.begin();
            }
            out[0] = rate(miss);
        }
        for (int most : {3, 15}) { // as in the engine: a hand that goes round, credits
            vector<int> slot;
            vector<int> credit(all, -1);
            size_t hand = 0;
            long miss = 0;
            for (int i = 0; i < int(a.size()); i++) {
                const int x = a[i];
                if (credit[x] >= 0) {
                    credit[x] = min(credit[x] + 1, most);
                    continue;
                }
                miss += i >= warm;
                if (int(slot.size()) < room)
                    slot.push_back(x);
                else {
                    for (;; hand++) {
                        if (hand == slot.size()) hand = 0;
                        if (!credit[slot[hand]]) break;
                        credit[slot[hand]]--;
                    }
                    credit[slot[hand]] = -1;
                    slot[hand++] = x;
                }
                credit[x] = 1;
            }
            out[most == 3 ? 1 : 2] = rate(miss);
        }
        { // frequency that fades: value = decayed count
            const double half = 200. * a.size() / tokens * P; // accesses after which a use counts half
            vector<double> value(all, 0);
            vector<char> in(all, 0);
            set<pair<double, int>> q;
            double unit = 1, grow = pow(2., 1 / half);
            long miss = 0;
            for (int i = 0; i < int(a.size()); i++) {
                const int x = a[i];
                unit *= grow;
                if (in[x])
                    q.erase({value[x], x});
                else
                    miss += i >= warm;
                value[x] += unit;
                if (!in[x] && int(q.size()) == room) {
                    in[q.begin()->second] = 0;
                    q.erase(q.begin());
                }
                in[x] = 1;
                q.insert({value[x], x});
                if (unit > 1e200) {
                    for (auto& y : value) y /= unit;
                    set<pair<double, int>> z;
                    for (auto& y : q) z.insert({y.first / unit, y.second});
                    q.swap(z);
                    unit = 1;
                }
            }
            out[3] = rate(miss);
        }
        { // always the same ones, the best for these texts
            vector<long> s(uses);
            sort(s.rbegin(), s.rend());
            long hit = 0, sum = 0;
            for (int i = 0; i < all; i++) (i < room ? hit : sum) += s[i];
            out[4] = double(sum) / tokens;
        }
        { // the best possible: what is needed last goes
            vector<char> in(all, 0);
            priority_queue<pair<int, int>> q;
            vector<int> when(all, 0);
            int have = 0;
            long miss = 0;
            for (int i = 0; i < int(a.size()); i++) {
                const int x = a[i];
                if (!in[x]) {
                    miss += i >= warm;
                    if (have == room) {
                        for (;; q.pop()) {
                            const auto [w, y] = q.top();
                            if (in[y] && when[y] == w) {
                                in[y] = 0;
                                q.pop();
                                break;
                            }
                        }
                        have--;
                    }
                    in[x] = 1;
                    have++;
                }
                when[x] = next[i];
                q.push({next[i], x});
            }
            out[5] = rate(miss);
        }
        printf("room for %2.0f%%: read per token: LRU %6.1f  credits to 3 %6.1f  to 15 %6.1f  fading counts %6.1f  fixed %6.1f  "
               "best possible %6.1f\n",
               share * 100, out[0], out[1], out[2], out[3], out[4], out[5]);
    }
}
