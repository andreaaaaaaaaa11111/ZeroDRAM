// ahead MODEL ROUTE LIMIT_GB [NAME=VALUE ...]: a pass of single tokens with a buffer for experts, simulated. ROUTE: records of 6 floats
// [pass, expert, 10 + layers ahead (margin of its score) or -1 (needed), -, margin, -].
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <string>
#include <vector>
using namespace std;
int main(int c, char** v) {
    map<string, double> o{{"cpu", .70}, {"before", .52}, {"each", .03}, {"disk", 1.87e6}, {"half", 10}, {"floor0", .3}, {"floor", .3}, {"depth", 3}, {"cost", .012}, {"order", 0}, {"from", 100}, {"cap", 99}, {"near", 0}, {"first", 0}, {"long", 200}, {"mix", 0}, {"prior", 0}, {"size", 0}};
    for (int i = 4; i < c; i++) { string s = v[i]; o[s.substr(0, s.find('='))] = atof(s.c_str() + s.find('=') + 1); }
    ifstream m(v[1], ios::binary); char h[320]; m.read(h, 320);
    const auto q = [&](int at) { int64_t x; memcpy(&x, h + at, 8); return x; };
    const int L = int(q(32)), N = int(q(256)) + (atoi(getenv("SHARED") ? getenv("SHARED") : "1"));
    struct E { int64_t place; uint32_t bytes, check; };
    vector<E> e(size_t(L * N)); m.seekg(q(304)); m.read((char*)e.data(), L * N * 16);
    vector<double> prior(e.size());
    for (size_t i = 0; i < e.size(); i++) prior[i] = (e[i].place & 16383) ? exp2(double((e[i].place & 16383) - 16383) / 1024) : 1e-6;
    ifstream f(v[2], ios::binary | ios::ate); const size_t n = size_t(f.tellg()) / 24; f.seekg(0); vector<float> r(n * 6); f.read((char*)r.data(), long(n * 24));
    struct Pass { vector<vector<int>> need; vector<vector<pair<float, int>>> say[5]; };
    map<int, Pass> pass;
    for (size_t i = 0; i < n; i++) {
        const float* x = &r[i * 6];
        Pass& p = pass[int(x[0])];
        if (p.need.empty()) { p.need.resize(size_t(L)); for (auto& s : p.say) s.resize(size_t(L)); }
        const int id = int(x[1]), l = id / N;
        if (x[2] < 0) p.need[size_t(l)].push_back(id);
        else if (x[2] >= 10) p.say[int(x[2]) - 10][size_t(l)].push_back({x[4], id});
    }
    // chance of being needed: a logistic curve of the margin for every distance, learned from outcomes of those that are absent
    const int D = 5, B = 40;
    vector<double> yes(D * B), all(D * B);
    const auto bucket = [&](float g) { return clamp(int((g + 1) * 20), 0, B - 1); };
    // the buffer
    const double limit = atof(v[3]) * 1e9;
    vector<char> in(e.size()); vector<double> use(e.size()), ready(e.size(), 1e18); double unit = 1, unit2 = 1, used = 0; vector<double> use2(e.size());

    vector<int> rank(e.size());
    vector<int> usual(e.size()); for (size_t i = 0; i < e.size(); i++) usual[i] = int(i);
    sort(usual.begin(), usual.end(), [&](int a, int b) { return prior[size_t(a)] / e[size_t(a)].bytes > prior[size_t(b)] / e[size_t(b)].bytes; });
    vector<int> held; // experts in the buffer
    const double blend = o["mix"], priors = o["prior"], sized = o["size"];
    const auto worth = [&](int i) { return (use[size_t(i)] / unit + blend * use2[size_t(i)] / unit2 + priors * prior[size_t(i)]) / (sized > 0 ? pow(double(e[size_t(i)].bytes) / 1e6, sized) : 1.); };
    const auto evict = [&]() {
        size_t w = 0;
        for (size_t i = 1; i < held.size(); i++) {
            const int a = held[i], b = held[w];
            if (rank[size_t(a)] != rank[size_t(b)] ? rank[size_t(a)] < rank[size_t(b)] : worth(a) < worth(b)) w = i;
        }
        const int id = held[w]; held[w] = held.back(); held.pop_back(); in[size_t(id)] = 0; used -= e[size_t(id)].bytes; return id;
    };
    const auto put = [&](int id) { while (used + e[size_t(id)].bytes > limit) evict(); used += e[size_t(id)].bytes; in[size_t(id)] = 1; held.push_back(id); };
    for (int id : usual) { if (used + 4e6 > limit) break; if (e[size_t(id)].bytes) put(id); }
    double t = 0, begin = 0, idle = 0, waited = 0; int passes = 0; long reads = 0, wanted = 0, wasted = 0;
    double disk = 0; int coming = -1; // the read that is on its way ends at `disk`
    struct Hope { double p; int layer, id; };
    vector<Hope> later;
    const auto next = [&](double now) { // starts the best read
        while (!later.empty()) {
            size_t b = 0;
            for (size_t i = 1; i < later.size(); i++) {
                const Hope &x = later[i], &y = later[b];
                const bool better = o["order"] == 0 ? (x.layer != y.layer ? x.layer < y.layer : x.p > y.p) : o["order"] == 1 ? x.p > y.p : x.p / (x.layer + o["near"]) > y.p / (y.layer + o["near"]);
                if (better) b = i;
            }
            const int id = later[b].id; later[b] = later.back(); later.pop_back();
            if (in[size_t(id)]) continue;
            put(id); reads++; coming = id; disk = max(disk, now) + e[size_t(id)].bytes / o["disk"]; ready[size_t(id)] = disk;
            return true;
        }
        return false;
    };
    const auto work = [&](double until) { // the disk works until then
        while (disk < until) { if (!next(disk < t ? t : disk)) { idle += until - max(disk, t); break; } }
    };
    int k = 0; const int from = int(o["from"]);
    for (auto& [number, p] : pass) {
        if (p.say[0][1].empty()) continue; // a pass with many tokens
        if (k++ == from) begin = t, reads = 0, wanted = 0, wasted = 0, waited = 0, idle = 0;
        if (k > from) passes++;
        unit *= exp2(1 / o["half"]); unit2 *= exp2(1 / o["long"]);
        for (int l = 0; l < L; l++) {
            // forecasts
            const int depth = int(o["depth"]);
            later.clear(); fill(rank.begin(), rank.end(), 0);
            double cost = 0;
            for (int d = int(o["first"]); d < depth && l + d < L; d++) {
                cost += o["cost"];
                for (auto [g, id] : p.say[d][size_t(l + d)]) {
                    const int b = d * B + bucket(g);
                    const double chance = (yes[size_t(b)] + 1. / (1 + exp(-(g - .1) * 12)) * 4) / (all[size_t(b)] + 4);
                    if (chance < (d ? o["floor"] : o["floor0"])) continue;
                    rank[size_t(id)] = 1;
                    if (!in[size_t(id)]) later.push_back({chance, d + 1, id});
                }
            }
            t += cost;
            work(t + o["before"]); t += o["before"];
            // what came out
            const auto& need = p.need[size_t(l)];
            for (int d = 0; d < D && d <= l; d++)
                for (auto [g, id] : p.say[d][size_t(l)]) if (!in[size_t(id)] || true) {
                    const int b = d * B + bucket(g);
                    if (use[size_t(id)] / unit > 1.5) continue; // the usual ones are in memory
                    all[size_t(b)] = all[size_t(b)] * .998 + 1; yes[size_t(b)] = yes[size_t(b)] * .998 + (find(need.begin(), need.end(), id) != need.end());
                }
            later.erase(remove_if(later.begin(), later.end(), [&](const Hope& x) { return x.id / N <= l; }), later.end());
            double end = t + o["cpu"] - o["before"];
            for (int id : need) rank[size_t(id)] = 2, use[size_t(id)] += unit, use2[size_t(id)] += unit2;
            for (int id : need) {
                if (k > from) wanted++;
                if (in[size_t(id)]) { if (ready[size_t(id)] < 1e17) end = max(end, ready[size_t(id)] + o["each"]); continue; }
                put(id); reads++; disk = max(disk, t) + e[size_t(id)].bytes / o["disk"]; ready[size_t(id)] = disk;
                end = max(end, disk + o["each"]);
            }
            waited += end - (t + o["cpu"] - o["before"]);
            work(end); t = end;
        }
    }
    printf("%6.2f ms a token, reads %.1f, waited %.2f ms, disk idle %.2f ms", (t - begin) / passes, double(reads) / passes, waited / passes, idle / passes);
    printf(" | held %zu experts\n", held.size());
}
