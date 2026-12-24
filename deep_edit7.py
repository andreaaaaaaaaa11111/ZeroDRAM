"""Command line, server and scheduler for files of kind 3. Run once in the worktree deep."""
import sys
sys.path.insert(0, '/private/tmp/claude-501/s/054643510231/scratchpad/big/page')
from sub import sub

sub('src/host.hpp',
    ("extern const char* const KIND_NAME[3];", "extern const char* const KIND_NAME[4];"),
    ("double weights(const Header&);", "double weights(const zd_model&);"))
sub('src/host.cpp',
    ("""const char* const KIND_NAME[3] = {"exact", "compact", "large"};""",
     """const char* const KIND_NAME[4] = {"exact", "compact", "large", "deep"};"""),
    ("""double weights(const Header& h) {
    const double heads""", """double weights(const zd_model& m) {
    const Header& h = m.h;
    if (m.shape) {
        double n = double(h.dim) * double(h.vocab) * 2;
        for (const DeepLayer& l : m.deep) {
            for (const Matrix& w : l.m) n += double(w.t.k) * double(w.t.panels) * R;
            n += double(h.dim) * (3 * double(h.hidden) * double(h.experts + 1) + 2 * 4 * 24);
        }
        return n;
    }
    const double heads"""),
    ("""n("weights", int64_t(weights(h)))""", """n("weights", int64_t(weights(m)))"""),
    ("""n("experts", h.experts) + "," + n("top", h.top) +
           ",\\"share\\":\"""", """n("experts", h.experts + m.shared) + "," + n("top", h.top + m.shared) +
           ",\\"share\\":\""""),
)
sub('src/server.cpp',
    ("""            const Header& x = h->model->h;
            std::string o(size_t(x.layers * x.experts), '\\0');
""", """            const zd_model& m = *h->model;
            std::string o(size_t(m.h.layers * (m.h.experts + m.shared)), '\\0');
"""),
)
sub('src/main.cpp',
    ("""double(h.bytes) * 8 / weights(h), weights(h) / 1e6,""", """double(h.bytes) * 8 / weights(*m), weights(*m) / 1e6,"""),
    ("""        std::printf("%lld experts in every layer, a token uses %s%lld of them\\n", (long long)h.experts,
                    m->skip > 0 ? "up to " : "", (long long)h.top);
""", """        std::printf("%lld experts in every layer, a token uses %s%lld of them%s\\n", (long long)h.experts,
                    m->skip > 0 ? "up to " : "", (long long)h.top, m->shared ? ", and one that all tokens share" : "");
"""),
)
sub('src/scheduler.cpp',
    ("""                      most = !s->answer->o.guess || deep < 1
""", """                      most = !s->answer->o.guess || deep < 1 || m->shape // files of kind 3 cannot take rows back
"""),
)
