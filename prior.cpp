// Does it help to know how often experts are used in general, and how large they are, when one must leave the memory?
// prior ROUTES NUMBERS LAYERS TOKENS TOP EXPERTS: ROUTES holds bytes [layers][tokens][top], 255: none. NUMBERS: float
// [layers][experts] share of the tokens that use an expert, then its bytes. Prints megabytes read per token, one token
// at a time. An expert is worth (uses that fade + n0 * share) / bytes^power.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
using namespace std;

int main(int, char** v) {
    const int L = atoi(v[3]), N = atoi(v[4]), K = atoi(v[5]), E = atoi(v[6]), all = L * E;
    vector<uint8_t> r(size_t(L) * N * K);
    vector<float> share(all), size(all);
    FILE* f = fopen(v[1], "rb");
    if (!f || fread(r.data(), 1, r.size(), f) != r.size()) return 1;
    f = fopen(v[2], "rb");
    if (!f || fread(share.data(), 4, all, f) != size_t(all) || fread(size.data(), 4, all, f) != size_t(all)) return 1;
    double sum = 0;
    for (float x : size) sum += x;
    struct Policy { float half, n0, power; };
    vector<Policy> p;
    for (float h : {10.f, 20.f, 40.f})
        for (float n0 : {0.f, 1.f, 3.f, 10.f, 30.f})
            for (float w : {0.f, 1.f}) p.push_back({h, n0, w});
    p.push_back({10, .001f, 0});
    p.push_back({10, 1e6f, 1});
    const vector<double> part{.1, .2, .3, .4, .6, .8};
    vector<vector<double>> out(p.size(), vector<double>(part.size())), cold = out;
    atomic<int> next{0};
    vector<thread> pool;
    for (unsigned t = 0; t < thread::hardware_concurrency(); t++)
        pool.emplace_back([&] {
            for (int j; (j = next++) < int(p.size() * part.size());) {
                const Policy& o = p[size_t(j) / part.size()];
                const double room = part[size_t(j) % part.size()] * sum;
                vector<float> a(all), prior(all), over(all), worth(all);
                vector<uint8_t> in(all);
                for (int i = 0; i < all; i++) prior[i] = o.n0 * share[i], over[i] = 1 / pow(size[i] / 1.5e6f, o.power);
                double used = 0, read = 0, early = 0;
                // At first the memory is filled with those that are used most.
                vector<int> order(all);
                for (int i = 0; i < all; i++) order[i] = i;
                sort(order.begin(), order.end(), [&](int x, int y) { return share[x] / size[x] > share[y] / size[y]; });
                for (int x : order) {
                    if (used + size[x] > room) break;
                    used += size[x], in[x] = 1;
                }
                float unit = 1;
                const float grow = exp2(1 / o.half);
                for (int t = 0; t < N; t++) {
                    unit *= grow;
                    if (unit > 1e15f) {
                        for (float& x : a) x /= unit;
                        unit = 1;
                    }
                    for (int l = 0; l < L; l++)
                        for (int k = 0; k < K; k++) {
                            const int e = r[(size_t(l) * N + t) * K + k];
                            if (e >= E) continue;
                            const int x = l * E + e;
                            a[x] += unit;
                            if (in[x]) continue;
                            (t * 8 >= N ? read : early) += size[x];
                            while (used + size[x] > room) {
                                const float u = 1 / unit;
                                for (int i = 0; i < all; i++) worth[i] = in[i] ? (a[i] * u + prior[i]) * over[i] : 1e30f;
                                const int w = int(min_element(worth.begin(), worth.end()) - worth.begin());
                                in[w] = 0;
                                used -= size[w];
                            }
                            in[x] = 1;
                            used += size[x];
                        }
                }
                out[size_t(j) / part.size()][size_t(j) % part.size()] = read / (N - N / 8.) / 1e6;
                cold[size_t(j) / part.size()][size_t(j) % part.size()] = early / (N / 8.) / 1e6;
            }
        });
    for (auto& t : pool) t.join();
    printf("half life, n0, power of the size | MB per token with room for");
    for (double s : part) printf(" %.0f%%", s * 100);
    puts("");
    for (size_t i = 0; i < p.size(); i++) {
        printf("%4.0f %8.3f %2.0f |", p[i].half, p[i].n0, p[i].power);
        for (double x : out[i]) printf(" %6.1f", x);
        printf(" |");
        for (double x : cold[i]) printf(" %6.1f", x);
        puts("");
    }
}
