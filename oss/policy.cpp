// policy ROUTES ROOM POLICY..: reads per token with one memory for all layers. gpt-oss: 24 layers, 32 experts, 4 of them
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
using namespace std;
static const int E = 32, K = 4, L = 24, N = L * E;
int main(int argc, char** argv) {
    vector<unsigned char> r; FILE* g = fopen(argv[1], "rb"); fseek(g, 0, SEEK_END); r.resize(size_t(ftell(g))); rewind(g); if (fread(r.data(), 1, r.size(), g) != r.size()) return 1; fclose(g);
    const int n = int(r.size()) / (L * K), room = atoi(argv[2]);
    const auto pick = [&](int l, int t, int i) { return int(r[(size_t(l) * n + t) * K + i]); };
    vector<vector<int>> when(N);
    for (int l = 0; l < L; l++) for (int t = 0; t < n; t++) for (int i = 0; i < K; i++) when[l * E + pick(l, t, i)].push_back(t);
    printf("%5d", room);
    for (int a = 3; a < argc; a++) {
        const string p = argv[a]; vector<double> x; for (size_t i = p.find(':'); i != string::npos; i = p.find(':', i + 1)) x.push_back(atof(p.c_str() + i + 1));
        const string name = p.substr(0, p.find(':'));
        vector<char> in(N, 0); vector<double> v(N, 0), w(N, 0); vector<int> last(N, -1); vector<size_t> nx(N, 0); vector<int> held; double reads = 0; int counted = 0;
        const double d = x.size() ? pow(.5, 1 / x[0]) : 1, d2 = x.size() > 1 && x[1] > 0 ? pow(.5, 1 / x[1]) : 1, mix = x.size() > 2 ? x[2] : 0;
        for (int t = 0; t < n; t++) {
            if (t >= n / 8) counted++;
            for (int l = 0; l < L; l++) {
                const auto value = [&](int k) -> double {
                    if (name == "best") { auto& u = when[k]; const int now = k / E <= l ? t : t - 1; while (nx[k] < u.size() && u[nx[k]] <= now) nx[k]++; return nx[k] < u.size() ? -(u[nx[k]] + (k / E) / double(L)) : -1e9; }
                    if (name == "lru") return last[k];
                    if (name == "turn") { // chance in the next token, but nearer layers count more
                        const double f = v[k] * (1 - d), q = min(.95, .01 + f); return -(((k / E - l + L - 1) % L + 1) / double(L) + (1 / q - 1)); }
                    return v[k] + mix * w[k] + 1e-9 * last[k];
                };
                for (int i = 0; i < K; i++) {
                    const int k = l * E + pick(l, t, i); if (in[k]) continue;
                    if (t >= n / 8) reads++;
                    if (int(held.size()) >= room) {
                        int o = -1; double least = 1e300;
                        for (int j = 0; j < int(held.size()); j++) { const int h = held[j]; bool now = false; for (int c = 0; c < K; c++) now |= h == l * E + pick(l, t, c); if (now) continue;
                            const double u = value(h); if (u < least) least = u, o = j; }
                        in[held[o]] = 0; held[o] = k;
                    } else held.push_back(k);
                    in[k] = 1;
                }
                for (int i = 0; i < K; i++) { const int k = l * E + pick(l, t, i); last[k] = t; }
                for (int e = 0; e < E; e++) { const int k = l * E + e; bool now = false; for (int c = 0; c < K; c++) now |= pick(l, t, c) == e; v[k] = v[k] * d + now; w[k] = w[k] * d2 + now; }
            }
        }
        printf("  %s %.1f", p.c_str(), reads / counted); fflush(stdout);
    }
    puts("");
}
