// two FOLDER USUAL RAM CARD HALF MARGIN PLUS NORMAL MOVES HALF2: reads per token when a card holds the experts that are used most
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
using namespace std;
static const int E = 256, T = 7, L = 43, N = L * E;
template <class X> vector<X> load(const string& f) {
    vector<X> v; FILE* g = fopen(f.c_str(), "rb"); if (!g) return v;
    fseek(g, 0, SEEK_END); v.resize(size_t(ftell(g)) / sizeof(X)); rewind(g);
    if (fread(v.data(), sizeof(X), v.size(), g) != v.size()) v.clear(); fclose(g); return v;
}
int main(int argc, char** argv) {
    const string at = argv[1]; const vector<float> usual = load<float>(argv[2]);
    const int R = atoi(argv[3]), C = atoi(argv[4]);
    const double half = atof(argv[5]), margin = atof(argv[6]), plus = atof(argv[7]), normal = atof(argv[8]); const int moves = atoi(argv[9]);
    const double half2 = argc > 10 ? atof(argv[10]) : half;
    vector<vector<int>> pick(L); int n = 0;
    for (int l = 0; l < L; l++) pick[l] = load<int>(at + "/" + to_string(l) + ".pick"), n = int(pick[l].size()) / T;
    vector<char> in(N, 0); vector<double> v(N, 0), w(N, 0);
    vector<int> order(N); for (int i = 0; i < N; i++) order[i] = i;
    sort(order.begin(), order.end(), [&](int a, int b) { return usual[a] > usual[b]; });
    vector<int> ram; for (int i = 0; i < R + C && i < N; i++) { in[order[i]] = i < C ? 2 : 1; if (i >= C) ram.push_back(order[i]); }
    const double d = pow(.5, 1 / half), d2 = pow(.5, 1 / half2);
    double reads = 0, uses = 0, there = 0, lifts = 0; int budget = 0; const int SKIP = 128;
    for (int t = 0; t < n; t++) {
        for (int l = 0; l < L; l++) {
            const int* q = &pick[l][t * T];
            for (int i = 0; i < T - 1; i++) {
                const int e = q[i]; if (e < 0 || e >= E) continue; const int k = l * E + e;
                if (t >= SKIP) uses++, there += in[k] == 2;
                v[k] += 1; w[k] += 1;
                if (in[k]) continue;
                if (t >= SKIP) reads++;
                if (int(ram.size()) < R) { ram.push_back(k); in[k] = 1; continue; }
                int bad = -1; size_t where = 0;
                for (size_t j = 0; j < ram.size(); j++) { const int o = ram[j]; if (o / E == l && find(q, q + T, o % E) != q + T) continue; if (bad < 0 || v[o] < v[bad]) bad = o, where = j; }
                if (bad < 0) { ram.push_back(k); in[k] = 1; continue; }
                in[bad] = 0; in[k] = 1; ram[where] = k;
            }
        }
        for (int k = 0; k < N; k++) v[k] *= d, w[k] *= d2;
        budget = min(budget + moves, 32);
        const auto value = [&](int k) { return w[k] / d2 + normal * usual[k]; };
        while (budget > 0 && C) {
            int up = -1, down = -1; size_t where = 0;
            for (size_t j = 0; j < ram.size(); j++) if (up < 0 || value(ram[j]) > value(up)) up = ram[j], where = j;
            for (int k = 0; k < N; k++) if (in[k] == 2 && (down < 0 || value(k) < value(down))) down = k;
            if (up < 0 || value(up) < margin * value(down) + plus) break;
            in[down] = 0; in[up] = 2; ram.erase(ram.begin() + long(where)); budget--; if (t >= SKIP) lifts++;
            // the free frame gets the most usual absent one, as the engine does while it waits
        }
    }
    printf("ram %d card %d half %g/%g margin %g+%g normal %g moves %d: %.1f reads per token, %.0f%% of %.0f uses on the card, %.2f lifts\n", R, C, half, half2, margin, plus, normal, moves, reads / (n - SKIP), 100 * there / uses, uses / (n - SKIP), lifts / (n - SKIP));
}
