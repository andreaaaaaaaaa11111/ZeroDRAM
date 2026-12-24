// stay MODEL USES LIMIT_GB RULE...: which experts should stay in memory? USES: records of three floats, [0, tokens of a pass, -], [1, expert,
// rows] or [2, expert, its chances (softmax of the router), added for all rows],
// written by an engine whose src/uses.hpp notes them (ZD_USES=FILE). Simulates a buffer for many rules and prints the experts read per
// token, for each conversation. A conversation begins with a pass of several tokens.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>
using namespace std;
struct Pass { int tokens = 0; vector<vector<pair<int, float>>> layer, soft; };
int main(int c, char** v) {
    ifstream m(v[1], ios::binary); char h[320]; m.read(h, 320);
    const auto q = [&](int at) { int64_t x; memcpy(&x, h + at, 8); return x; };
    const int L = int(q(32)), N = int(q(256)) + (atoi(getenv("SHARED") ? getenv("SHARED") : "0"));
    struct E { int64_t place; uint32_t bytes, check; };
    vector<E> e(size_t(L * N)); m.seekg(q(304)); m.read((char*)e.data(), L * N * 16);
    ifstream f(v[2], ios::binary | ios::ate); const size_t n = size_t(f.tellg()) / 12; f.seekg(0); vector<float> r(n * 3); f.read((char*)r.data(), long(n * 12));
    vector<Pass> pass;
    for (size_t i = 0; i < n; i++) {
        const float* x = &r[i * 3];
        if (x[0] == 0) { pass.push_back({int(x[1]), vector<vector<pair<int, float>>>(size_t(L)), vector<vector<pair<int, float>>>(size_t(L))}); continue; }
        if (!pass.empty()) (x[0] == 1 ? pass.back().layer : pass.back().soft)[size_t(int(x[1]) / N)].push_back({int(x[1]), x[2]});
    }
    const double limit = atof(v[3]) * 1e9;
    double mean = 0; for (auto& x : e) mean += x.bytes; mean /= double(e.size());
    printf("%zu passes, %d layers of %d experts, %.2f MB each, room for %.0f\n", pass.size(), L, N, mean / 1e6, limit / mean);
    // near: half-life in tokens of the uses. mix: how much the chances of all experts count besides, to the power `bend`. power: a pass of n
    // tokens is as long as n^power. uses: weight of the real uses. near = 0: the best that is possible, it knows the future.
    struct Rule { double near, mix, bend, power, uses; };
    const auto run = [&](Rule u, vector<double>& out) {
        vector<double> a(e.size()); double ua = 1, used = 0; vector<char> in(e.size()); vector<int> held;
        vector<char> need(e.size());
        out.clear(); double reads = 0; int tokens = 0, talk = -1; vector<double> sum; vector<int> count;
        vector<vector<int>> times(u.near ? 0 : e.size()); vector<size_t> at(times.size());
        if (!u.near) for (size_t i = pass.size(); i--;) for (auto& l : pass[i].layer) for (auto [id, rows] : l) times[size_t(id)].push_back(int(i));
        int here = 0;
        const auto worth = [&](int i) {
            if (u.near) return a[size_t(i)];
            auto& t = times[size_t(i)];
            while (!t.empty() && t.back() <= here) t.pop_back();
            return t.empty() ? -1e9 : -double(t.back());
        };
        for (auto& p : pass) {
            here = int(&p - pass.data());
            if (u.near) ua *= exp2(pow(double(p.tokens), u.power) / u.near);
            if (p.tokens > 1) { talk++; sum.push_back(0); count.push_back(0); }
            if (ua > 1e100) { for (auto& x : a) x /= ua; ua = 1; }
            for (size_t y = 0; y < p.layer.size(); y++) {
                auto& l = p.layer[y];
                for (auto [id, rows] : l) { need[size_t(id)] = 1; a[size_t(id)] += ua * u.uses * rows; }
                if (u.mix) for (auto [id, x] : p.soft[y]) a[size_t(id)] += ua * u.mix * p.tokens * pow(x / p.tokens, u.bend);
                for (auto [id, rows] : l) if (!in[size_t(id)]) {
                    if (p.tokens == 1) sum.back()++;
                    while (used + e[size_t(id)].bytes > limit) {
                        size_t w = held.size();
                        for (size_t i = 0; i < held.size(); i++) if (!need[size_t(held[i])] && (w == held.size() || worth(held[i]) < worth(held[w]))) w = i;
                        if (w == held.size()) break;
                        used -= e[size_t(held[w])].bytes; in[size_t(held[w])] = 0; held[w] = held.back(); held.pop_back();
                    }
                    used += e[size_t(id)].bytes; in[size_t(id)] = 1; held.push_back(id);
                }
                for (auto [id, rows] : l) need[size_t(id)] = 0;
            }
            if (p.tokens == 1) count.back()++;
        }
        for (size_t i = 0; i < sum.size(); i++) { out.push_back(count[i] ? sum[i] / count[i] : 0); reads += sum[i]; tokens += count[i]; }
        out.push_back(reads / tokens);
    };
    vector<Rule> rules;
    for (int i = 4; i + 4 < c; i += 5) rules.push_back({atof(v[i]), atof(v[i + 1]), atof(v[i + 2]), atof(v[i + 3]), atof(v[i + 4])});
    vector<vector<double>> out(rules.size()); vector<thread> t; atomic<size_t> next{0};
    for (int k = 0; k < 6; k++) t.emplace_back([&] { for (size_t i; (i = next++) < rules.size();) run(rules[i], out[i]); });
    for (auto& x : t) x.join();
    for (size_t i = 0; i < rules.size(); i++) {
        printf("near %5.1f mix %5.2f bend %4.2f power %.1f uses %.2f | ", rules[i].near, rules[i].mix, rules[i].bend, rules[i].power, rules[i].uses);
        for (double x : out[i]) printf("%6.1f", x);
        printf("\n");
    }
}
