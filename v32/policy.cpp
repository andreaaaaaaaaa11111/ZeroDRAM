// policy FOLDER ROOM POLICY...   Which experts should stay in memory? Reads per token with one memory for all layers.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using namespace std;
static const int E = 256, T = 7, L = 43;
template <class X> vector<X> load(const string& f) {
    vector<X> v; FILE* g = fopen(f.c_str(), "rb"); if (!g) return v;
    fseek(g, 0, SEEK_END); v.resize(size_t(ftell(g)) / sizeof(X)); rewind(g);
    if (fread(v.data(), sizeof(X), v.size(), g) != v.size()) v.clear(); fclose(g); return v;
}
int main(int argc, char** argv) {
    const string at = argv[1]; const int room = atoi(argv[2]), SKIP = 128;
    vector<vector<float>> score(L); vector<vector<int>> pick(L);
    int n = 0;
    for (int l = 0; l < L; l++) score[l] = load<float>(at + "/" + to_string(l) + ".score"), pick[l] = load<int>(at + "/" + to_string(l) + ".pick"), n = int(pick[l].size()) / T;
    const bool have = !score[5].empty();
    // next use of every expert after token t, for the best possible choice
    const int N = L * E;
    vector<vector<int>> when(N);
    for (int l = 0; l < L; l++) for (int t = 0; t < n; t++) for (int i = 0; i < T - 1; i++) if (const int e = pick[l][t * T + i]; e >= 0 && e < E) when[l * E + e].push_back(t);
    for (int a = 3; a < argc; a++) {
        const string p = argv[a]; // name:number:number..
        vector<double> x; for (size_t i = p.find(':'); i != string::npos; i = p.find(':', i + 1)) x.push_back(atof(p.c_str() + i + 1));
        const string name = p.substr(0, p.find(':'));
        vector<char> in(N, 0); vector<double> v(N, 0), w(N, 0); vector<int> last(N, -1); vector<size_t> nx(N, 0);
        vector<int> held; double reads = 0, uses = 0;
        const double d = x.size() ? pow(.5, 1 / x[0]) : 1, d2 = x.size() > 1 && x[1] > 0 ? pow(.5, 1 / x[1]) : 1, mix = x.size() > 2 ? x[2] : 0, width = x.size() > 3 ? x[3] : 1;
        for (int t = 0; t < n; t++) {
            for (int l = 0; l < L; l++) {
                const int* q = &pick[l][t * T];
                const auto value = [&](int k) -> double {
                    if (name == "best") { auto& u = when[k]; while (nx[k] < u.size() && u[nx[k]] <= (k / E < l || k / E == l ? t : t - 1)) nx[k]++; return nx[k] < u.size() ? -u[nx[k]] - (k / E) / 100. : -1e9; }
                    if (name == "lru") return last[k];
                    if (name == "ahead") { // knows what the next x[1] layers take, right with the chance x[2]
                        const int far = int(x[1]), gap = (k / E - l + L - 1) % L + 1; const double f = v[k] * (1 - d);
                        const double p = .02 + .88 * min(1., f), wait = gap / double(L);
                        if (gap <= far) {
                            const int tt = k / E > l ? t : t + 1; bool yes = false;
                            if (tt < n) for (int c = 0; c < T - 1; c++) yes |= pick[k / E][tt * T + c] == k % E;
                            const double sure = x.size() > 2 ? x[2] : 1; // of ten forecasts so many are right
                            const unsigned h = unsigned(k * 2654435761u + tt * 40503u); if ((h >> 7) % 1000 >= sure * 1000) yes = (h >> 17) % 1000 < f * 1000;
                            const double q = yes ? max(sure, p) : p * (1 - sure);
                            return -(wait + (1 - q) / p);
                        }
                        return -(wait + (1 / p - 1));
                    }
                    if (name == "phase" || name == "dens") { // half-life, weight of the cycle, smallest chance
                        const double c = x.size() > 1 ? x[1] : 1, low = x.size() > 2 ? x[2] : .02, up = x.size() > 3 ? x[3] : .9;
                        const double f = v[k] * (1 - d), p = low + (up - low) * min(1., f);
                        const double wait = ((k / E - l + L - 1) % L + 1) / double(L);
                        if (name == "dens") return p / (wait + c);
                        return -(wait * c + (1 / p - 1));
                    }
                    return v[k] + mix * w[k] + 1e-9 * last[k];
                };
                for (int i = 0; i < T - 1; i++) {
                    if (q[i] < 0 || q[i] >= E) continue;
                    const int k = l * E + q[i];
                    if (t >= SKIP) uses++;
                    v[k] += 1; last[k] = t * L + l;
                    if (name == "two") w[k] += 1;
                    if (in[k]) continue;
                    if (t >= SKIP) reads++;
                    if (int(held.size()) < room) { held.push_back(k); in[k] = 1; continue; }
                    size_t worst = 0; double least = 1e300;
                    for (size_t j = 0; j < held.size(); j++) {
                        const int h = held[j]; bool now = false;
                        if (h / E == l) for (int c = 0; c < T - 1; c++) now |= q[c] == h % E;
                        if (now) continue;
                        if (const double z = value(h); z < least) least = z, worst = j;
                    }
                    in[held[worst]] = 0; held[worst] = k; in[k] = 1;
                }
                if (have && !score[l].empty() && (name == "soft" || name == "both")) { // those that were nearly chosen count, too
                    const float* s = &score[l][size_t(t) * E]; float top[E]; copy_n(s, E, top);
                    nth_element(top, top + T - 2, top + E, greater<float>()); const float edge = top[T - 2];
                    double sum = 0, sq = 0; for (int e = 0; e < E; e++) sum += s[e], sq += s[e] * s[e];
                    const double dev = sqrt(max(1e-12, sq / E - sum / E * sum / E)) * width;
                    for (int e = 0; e < E; e++) w[l * E + e] += 1 / (1 + exp(-(s[e] - edge) / dev));
                }
            }
            for (int k = 0; k < N; k++) v[k] *= d, w[k] *= d2;
        }
        printf("room %d %-28s reads %.1f of %.1f\n", room, p.c_str(), reads / (n - SKIP), uses / (n - SKIP)); fflush(stdout);
    }
}
