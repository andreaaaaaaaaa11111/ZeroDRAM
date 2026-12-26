// tiers FOLDER TABLE RAM_MB CARD_MB [NAME=VALUE ...]: what the disk has to read per token if the memory of the computer holds the
// experts of the last tokens and a GPU those that are used most over a longer time. In bytes, experts have different sizes.
// FOLDER: LAYER.pick of a real text (trace.py). TABLE: shares and sizes of all experts (table.py).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    const string at = argv[1]; const vector<float> table = load<float>(argv[2]); // N shares, N sizes in MB
    const double RAM = atof(argv[3]), CARD = atof(argv[4]);
    double half = 8, half2 = 128, margin = 2, plus = .1, normal = 16, moves = 4, most = 32, skip = 128, until = 1e9, own = 0, rows = 1;
    for (int i = 5; i < argc; i++) {
        const auto is = [&](const char* n, double& x) { const size_t k = strlen(n); if (!strncmp(argv[i], n, k) && argv[i][k] == '=') x = atof(argv[i] + k + 1); };
        is("half", half); is("half2", half2); is("margin", margin); is("plus", plus); is("normal", normal); is("moves", moves); is("most", most); is("skip", skip); is("until", until); is("own", own); is("rows", rows);
    }
    const float *usual = table.data(), *size = usual + N;
    vector<vector<int>> pick(L); int n = 0;
    for (int l = 0; l < L; l++) pick[l] = load<int>(at + "/" + to_string(l) + ".pick"), n = int(min(until, double(pick[l].size() / T)));
    vector<char> in(N, 0); vector<double> v(N, 0), w(N, 0);
    vector<int> order(N); for (int i = 0; i < N; i++) order[i] = i;
    sort(order.begin(), order.end(), [&](int a, int b) { return usual[a] > usual[b]; });
    double ram = 0, card = 0;
    for (int i : order) if (card + size[i] <= CARD) in[i] = 2, card += size[i]; else break;
    for (int i : order) if (!in[i]) { if (ram + size[i] <= RAM) in[i] = 1, ram += size[i]; else break; }
    const double d = pow(.5, 1 / half), d2 = pow(.5, 1 / half2);
    double reads = 0, mb = 0, uses = 0, there = 0, lifts = 0, budget = 0; int held = 0, far = 0;
    const int R = int(rows); vector<int> now(N, -1); // passes of R tokens: every layer takes the experts of all of them at once
    n -= n % R;
    for (int t = 0; t < n; t += R) {
        const bool count = t >= skip;
        for (int l = 0; l < L; l++) {
            const int* q = &pick[l][size_t(t) * T];
            for (int i = 0; i < R * T; i++) if (i % T < T - 1 && q[i] >= 0 && q[i] < E) now[l * E + q[i]] = t;
            for (int i = 0; i < R * T; i++) {
                if (i % T == T - 1) continue;
                const int e = q[i]; if (e < 0 || e >= E) continue; const int k = l * E + e;
                if (count) uses++, there += in[k] == 2;
                v[k] += 1; w[k] += 1;
                if (in[k]) continue;
                if (count) reads++, mb += size[k];
                in[k] = 1; ram += size[k];
                while (ram > RAM) {
                    int bad = -1; double least = 1e300;
                    for (int o = 0; o < N; o++) if (in[o] == 1 && v[o] < least && now[o] != t) bad = o, least = v[o];
                    if (bad < 0) break;
                    in[bad] = 0; ram -= size[bad];
                }
            }
        }
        for (int k = 0; k < N; k++) v[k] *= pow(d, R), w[k] *= pow(d2, R);
        budget = min(budget + moves, most);
        const auto value = [&](int k) { return w[k] / d2 + normal * usual[k]; };
        while (budget > 0 && CARD > 0) {
            int up = -1;
            for (int k = 0; k < N; k++) if (in[k] == 1 && (up < 0 || value(k) > value(up))) up = k;
            if (up < 0) break;
            bool ok = true;
            while (card + size[up] > CARD) {
                int down = -1;
                for (int k = 0; k < N; k++) if (in[k] == 2 && (down < 0 || value(k) < value(down))) down = k;
                if (down < 0 || value(up) < margin * value(down) + plus) { ok = false; break; }
                card -= size[down];
                if (own && ram - size[up] + size[down] <= RAM) in[down] = 1, ram += size[down]; else in[down] = 0; // own: it comes back to the computer
            }
            if (!ok) break;
            in[up] = 2; ram -= size[up]; card += size[up]; budget--; if (count) lifts++;
        }
    }
    for (int k = 0; k < N; k++) held += in[k] == 1, far += in[k] == 2;
    printf("ram %.0f card %.0f half %g/%g margin %g+%g normal %g moves %g own %g rows %g: %.1f reads, %.0f MB per token, %.0f%% of %.0f uses on the card, %.2f moves, %d + %d experts, %d tokens\n",
           RAM, CARD, half, half2, margin, plus, normal, moves, own, rows, reads / (n - skip), mb / (n - skip), 100 * there / uses, uses / (n - skip), lifts / (n - skip), held, far, n - int(skip));
}
