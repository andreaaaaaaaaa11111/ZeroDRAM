// Which experts should stay in memory? Reads per token for counts that fade at several speeds, also two at once.
// policy ROUTES LAYERS TOKENS TOP EXPERTS TOKENS_PER_PASS [short]: ROUTES holds bytes [layers][tokens][top], 255: none.
// short: only counts with half lives of 8, 16 and 32 tokens
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <thread>
#include <vector>
using namespace std;

struct Use {
    int expert;
    float rows;
};

int main(int n, char** v) {
    const int L = atoi(v[2]), N = atoi(v[3]), K = atoi(v[4]), E = atoi(v[5]), P = atoi(v[6]), all = L * E;
    vector<uint8_t> r(size_t(L) * N * K);
    FILE* f = fopen(v[1], "rb");
    if (!f || fread(r.data(), 1, r.size(), f) != r.size()) return 1;
    vector<vector<Use>> pass;
    for (int t = 0; t + P <= N; t += P) {
        pass.emplace_back();
        for (int l = 0; l < L; l++) {
            vector<int> c(E);
            for (int i = 0; i < P * K; i++)
                if (const int e = r[(size_t(l) * N + t) * K + i]; e < E) c[e]++;
            for (int e = 0; e < E; e++)
                if (c[e]) pass.back().push_back({l * E + e, float(c[e])});
        }
    }
    struct Policy {
        string name;
        double fast, slow, weight; // half lives in tokens, weight of the slow one
        bool rows;
    };
    vector<Policy> all_{{"LRU", 0, 0, 0, false}};
    for (double h : {4, 8, 16, 32, 64, 128, 256}) all_.push_back({"half " + to_string(int(h)), h, 0, 0, true});
    if (n > 7) all_ = {all_[2], all_[3], all_[4]};
    else for (double h : {8, 16, 32})
        for (double w : {.1, .3, .6}) all_.push_back({"half " + to_string(int(h)) + " and 512 * " + to_string(w).substr(0, 3), h, 512, w, true});
    const vector<double> shares{.03, .05, .1, .15, .2, .3, .4, .5, .6, .7, .8};
    vector<vector<double>> out(all_.size(), vector<double>(shares.size()));
    vector<thread> pool;
    atomic<int> next{0};
    for (unsigned t = 0; t < max(1u, thread::hardware_concurrency() - 2); t++)
        pool.emplace_back([&] {
            for (int j; (j = next++) < int(all_.size() * shares.size());) {
                const Policy& p = all_[size_t(j) / shares.size()];
                const int room = int(shares[size_t(j) % shares.size()] * all);
                vector<double> a(all), b(all), value(all);
                vector<char> in(all);
                set<pair<double, int>> q;
                double ua = 1, ub = 1, clock = 0;
                long miss = 0, tokens = 0;
                // Both counts fade alike for all experts, so their order changes only with a use when there is one count. With
                // two the order is brought up to date for all experts from time to time.
                const auto worth = [&](int x) {
                    if (!p.fast) return a[x];
                    const double s = a[x] / ua / p.fast;
                    return p.slow ? s * (1 - p.weight) + b[x] / ub / p.slow * p.weight : a[x];
                };
                for (size_t i = 0; i < pass.size(); i++) {
                    if (p.fast) ua *= exp2(P / p.fast);
                    if (p.slow) ub *= exp2(P / p.slow);
                    if (ua > 1e100 || ub > 1e100) {
                        for (auto& x : a) x /= ua;
                        for (auto& x : b) x /= ub;
                        ua = ub = 1;
                        q.clear();
                        for (int x = 0; x < all; x++)
                            if (in[x]) q.insert({value[x] = worth(x), x});
                    } else if (p.slow && i % 4 == 0) {
                        q.clear();
                        for (int x = 0; x < all; x++)
                            if (in[x]) q.insert({value[x] = worth(x), x});
                    }
                    const bool count = i * 4 >= pass.size();
                    tokens += count * P;
                    for (const Use& u : pass[i]) {
                        const int x = u.expert;
                        if (in[x]) q.erase({value[x], x});
                        else miss += count;
                        if (!p.fast) a[x] = ++clock;
                        else a[x] += ua * u.rows, b[x] += ub * u.rows;
                        value[x] = worth(x);
                        if (!in[x] && int(q.size()) == room) {
                            in[q.begin()->second] = 0;
                            q.erase(q.begin());
                        }
                        in[x] = 1;
                        q.insert({value[x], x});
                    }
                }
                out[size_t(j) / shares.size()][size_t(j) % shares.size()] = double(miss) / double(tokens);
            }
        });
    for (auto& t : pool) t.join();
    printf("%d tokens at once, room for", P);
    for (double s : shares) printf(" %5.0f%%", s * 100);
    puts("");
    for (size_t i = 0; i < all_.size(); i++) {
        printf("%-26s", all_[i].name.c_str());
        for (double x : out[i]) printf(" %6.1f", x);
        puts("");
    }
}
