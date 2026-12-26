import sys
sys.path.insert(0, '/private/tmp/claude-501/s/054643510231/scratchpad/t/prof')
p = 'src/decoder.hpp'
s = open(p).read()
a = """    void crowd() {
        chore.clear();
"""
assert s.count(a) == 1
s = s.replace(a, """    void crowd() {
        tap();
        chore.clear();
""")
b = "    // Many rows: every thread takes some rows of an expert."
assert s.count(b) == 1
s = s.replace(b, """    // Lab: writes what the experts of this layer get.
    void tap() {
        static const char* const folder = std::getenv("ZD_TAP");
        if (!folder || job.empty()) return;
        const int all = int(m.h.experts) + m.shared, layer = job.front().expert / all;
        const auto put = [&](char kind, const void* x, size_t bytes) {
            const std::string name = std::string(folder) + "/" + kind + std::to_string(layer);
            FILE* f = std::fopen(name.c_str(), "ab");
            std::fwrite(x, 1, bytes, f);
            std::fclose(f);
        };
        put('c', plain, size_t(n) * size_t(D));
        std::vector<float> s;
        for (int r = 0; r < n; r++) {
            s.push_back(scale[size_t(r)]);
            s.push_back(float(m.isa->bias - shift[size_t(r)]));
        }
        put('s', s.data(), s.size() * 4);
        struct Use {
            int row, expert;
            float share;
        };
        std::vector<Use> u;
        for (const Job& j : job)
            for (int k = 0; k < j.count; k++) {
                const User& w = user[size_t(j.first + k)];
                u.push_back({w.row, j.expert % all, w.share});
            }
        put('u', u.data(), u.size() * sizeof(Use));
        const int count[2] = {n, int(u.size())};
        put('n', count, 8);
    }

""" + b)
open(p, 'w').write(s)
p = 'build.sh'
s = open(p).read()
s = s.replace('for f in card engine', 'for f in light card engine').replace('kind=(-dynamiclib ', 'link=(-framework Accelerate) kind=(-dynamiclib ')
open(p, 'w').write(s)
