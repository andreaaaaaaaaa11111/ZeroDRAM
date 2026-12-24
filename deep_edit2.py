"""Opening of files of kind 3 and their sessions. Run once in the worktree deep, after deep_edit.py."""
import sys
sys.path.insert(0, '/private/tmp/claude-501/s/054643510231/scratchpad/big/page')
from sub import sub

sub('src/engine.cpp',
    ('#include "decoder.hpp"\n', '#include "deep.hpp"\n'),
    ("""    const size_t wide = size_t(h.head ? h.head : HD), D = size_t(h.dim),
                 K = std::max({D, size_t(h.hidden), size_t(h.heads) * wide}), P = size_t(h.positions + 63) / 32 * 32,
                 Q = h.kind ? 1 : size_t(h.heads / h.kv);
""", """    // The attention of kind 3 needs nothing from here.
    const bool deep = h.kind == 3;
    const size_t wide = deep ? 0 : size_t(h.head ? h.head : HD), D = size_t(h.dim),
                 K = deep ? size_t(GROUPS * 4) : std::max({D, size_t(h.hidden), size_t(h.heads) * wide}),
                 P = deep ? size_t(R) : size_t(h.positions + 63) / 32 * 32, Q = h.kind ? 1 : size_t(h.heads / h.kv);
"""),
    ("""        m->refs.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    kv = Map(""", """        m->refs.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (m->shape) {
        past.reset(new Past(m->shape.get()));
        m->refs.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    kv = Map("""),
    ("""        (*m->card)->close(cache);
    }
    zd_close(m);
""", """        (*m->card)->close(cache);
    }
    past.reset();
    zd_close(m);
"""),
    ("""    if (m->card) return size_t((*m->card)->bytes(n));
""", """    if (m->card) return size_t((*m->card)->bytes(n));
    if (past) return past->bytes();
"""),
    ("""    const bool large = h.kind == 2;
    need(!std::memcmp(h.magic, "ZDARBOR", 8) && (large ? h.version == 6 || h.version == 7 : h.version == 5) &&
             h.kind >= 0 && h.kind <= 2 &&
""", """    const bool deep4 = h.kind == 3, large = h.kind >= 2;
    need(!std::memcmp(h.magic, "ZDARBOR", 8) && h.kind >= 0 && h.kind <= 3 &&
             (deep4 ? h.version == 8 : large ? h.version == 6 || h.version == 7 : h.version == 5) &&
"""),
    ("""             h.hidden <= GROUPS * 4 && h.hidden % R == 0 && h.kv > 0 && h.kv <= h.heads && h.heads % h.kv == 0 &&
             h.heads <= 8 * h.kv && h.heads <= 128 && (hd == HD || hd == WIDE) && h.heads * hd <= GROUPS * 4 &&
             (large || h.heads * HD == h.dim)""", """             h.hidden <= GROUPS * 4 && h.hidden % R == 0 && h.kv > 0 && h.kv <= h.heads && h.heads % h.kv == 0 &&
             h.heads <= 128 &&
             (deep4 ? hd == Past::WIDE && h.kv == 1
                    : h.heads <= 8 * h.kv && (hd == HD || hd == WIDE) && h.heads * hd <= GROUPS * 4) &&
             (large || h.heads * HD == h.dim)"""),
    ("""    skip = h.share;
    const int64_t turns""", """    skip = h.share;
    if (deep4) {
        std::memcpy(&d, top + sizeof h, sizeof d);
        need(h.experts && h.experts <= 256 && d.parts == DeepLayerFile::PARTS && h.heads % d.parts == 0 &&
                 h.heads / d.parts * hd <= GROUPS * 4 && d.query > 0 && d.query <= h.dim && d.query % R == 0 &&
                 d.rank > 0 && d.rank % R == 0 && d.parts * d.rank <= GROUPS * 4 && d.choice > 0 &&
                 d.choice <= h.positions && d.limit > 0 && d.limit < 1e4f && d.scale > 0 && d.scale < 1e4f,
             "unsupported geometry");
        shared = 1;
        flags &= ~ZD_DISK; // conversations always stay in memory
    }
    const int64_t turns"""),
    ("""                  K = std::max({h.dim, h.hidden, A}), E = h.experts;
""", """                  K = deep4 ? GROUPS * 4 : std::max({h.dim, h.hidden, A}), E = h.experts,
                  each1 = E + shared; // experts of a layer
"""),
    ("""    vectors = size_t(compact ?""", """    vectors = size_t(deep4 ? 0 : compact ?"""),
    ("""                  row = 4 * (h.dim + std::max(W, h.hidden)) + K,
                  own = compact ? longest""", """                  row = deep4 ? 4 * (6 * h.dim + d.query + 9 * Past::WIDE + 2 * h.heads + A + h.heads * Past::INDEX +
                                     d.parts * d.rank) + K
                              : 4 * (h.dim + std::max(W, h.hidden)) + K,
                  own = deep4 ? 0
                        : compact ? longest"""),
    ("""                       rows * h.dim + FEW * h.top * (7 * h.hidden + 4 * h.dim) + rows * 4 * (E + 2 * h.top)
""", """                       rows * h.dim + FEW * (h.top + shared) * (7 * h.hidden + 4 * h.dim) +
                       rows * 4 * (E + 2 * (h.top + shared))
"""),
    ("""    inside(h.layer, h.layers * int64_t(sizeof(LayerFile)), 64);
    if (compact) {
        floats(h.cos, (128 + (h.positions + 127) / 128) * hd / 2);
        floats(h.sin, (128 + (h.positions + 127) / 128) * hd / 2);
""", """    if (deep4)
        inside(d.layer, h.layers * int64_t(sizeof(DeepLayerFile)), 64);
    else
        inside(h.layer, h.layers * int64_t(sizeof(LayerFile)), 64);
    if (compact) {
        const int64_t turned = (128 + (h.positions + 127) / 128) * (deep4 ? Deep::PAIRS : hd / 2);
        floats(h.cos, turned);
        floats(h.sin, turned);
        if (deep4) {
            floats(d.cos, turned);
            floats(d.sin, turned);
        }
"""),
    ("""        inside(h.expert, h.layers * E * int64_t(sizeof(ExpertFile)), 64);
        expert = at<ExpertFile>(h.expert);
        for (int64_t i = 0; i < h.layers * E; i++) {
            const ExpertFile& y = expert[i];
            need(y.at() >= h.far && (h.version > 6""", """        inside(h.expert, h.layers * each1 * int64_t(sizeof(ExpertFile)), 64);
        expert = at<ExpertFile>(h.expert);
        for (int64_t i = 0; i < h.layers * each1; i++) {
            const ExpertFile& y = expert[i];
            need(y.at() >= h.far && (h.version > 6"""),
    ("""    for (int64_t i = 0; i < h.layers; i++) {
        const LayerFile& y = at<LayerFile>(h.layer)[i];
""", """    for (int64_t i = 0; deep4 && i < h.layers; i++) {
        const DeepLayerFile& y = at<DeepLayerFile>(d.layer)[i];
        need(!y.ratio || y.ratio == 4 || y.ratio == 128, DAMAGED);
        const bool two = y.ratio == 4;
        const int64_t D = h.dim, Q = d.query, V = Past::WIDE, I = Past::INDEX, both = two ? 2 : 1;
        const auto columns = [](int64_t n) { return (n + R - 1) / R * R; };
        DeepLayer o{};
        o.ratio = y.ratio;
        o.m[0] = matrix(y.m[0], D, columns(Q + V + (y.ratio ? 2 * both * V : 0) + (two ? h.heads + 4 * I : 0)), 0, lead);
        o.m[1] = matrix(y.m[1], Q, A + (two ? h.heads * I : 0), 0, lead);
        for (int g = 0; g < d.parts; g++) o.m[2 + g] = matrix(y.m[2 + g], A / d.parts, d.rank, 0, lead);
        o.m[2 + d.parts] = matrix(y.m[2 + d.parts], d.parts * d.rank, D, 0, lead);
        o.m[3 + d.parts] = matrix(y.m[3 + d.parts], D, E, 0, lead);
        int64_t spot = y.half;
        const auto half = [&](int64_t n) {
            const int64_t o = std::exchange(spot, spot + 2 * n);
            inside(o, 2 * n, 2);
            numbers(at<float16_t>(o), n);
            return at<float16_t>(o);
        };
        const auto full = [&](int64_t n) {
            const int64_t o = std::exchange(spot, spot + 4 * n);
            inside(o, 4 * n, 4);
            numbers(at<float>(o), n);
            return at<float>(o);
        };
        for (auto& v : o.mix) v = half(Deep::BRANCHES * D * Deep::MIX);
        for (auto* v : {&o.n1, &o.z1, &o.n2, &o.z2}) *v = half(D);
        for (auto* v : {&o.qn, &o.zq}) *v = half(Q);
        for (auto* v : {&o.ao, &o.zo}) *v = half(A);
        o.kn = half(V);
        if (y.ratio) {
            o.cn = half(V);
            o.place = half(y.ratio * both * V);
        }
        if (two) {
            o.icn = half(I);
            o.iplace = half(y.ratio * both * I);
        }
        spot = y.whole;
        for (auto& v : o.base) v = full(Deep::MIX);
        o.sink = full(h.heads);
        if (y.hash) {
            inside(y.hash, h.vocab * h.top, 1);
            o.hash = at<uint8_t>(y.hash);
            for (int64_t j = 0; j < h.vocab * h.top; j++) need(o.hash[j] < E, DAMAGED);
        } else
            o.bias = full(E);
        deep.push_back(o);
    }
    for (int64_t i = 0; !deep4 && i < h.layers; i++) {
        const LayerFile& y = at<LayerFile>(h.layer)[i];
"""),
    ("""        usual = most;
    }
""", """        usual = most;
    }
    if (deep4) {
        shape.reset(new PastShape(*this));
        segment = shape->bytes;
    }
"""),
    ("""    for (auto& y : l)
        for (auto& w : y.m)
            if (w.t.panels) all.push_back(&w);
    const size_t each = E ? 3 : 4; // matrices of a layer
    const auto begin = [&](size_t i) {
        return !i ? HEAD : i == all.size() ? h.small : i % each == 1 ? l[i / each].front : all[i]->start(0);
    };
""", """    for (auto& y : l)
        for (auto& w : y.m)
            if (w.t.panels) all.push_back(&w);
    for (auto& y : deep)
        for (auto& w : y.m) all.push_back(&w);
    const size_t each = deep4 ? size_t(DeepLayerFile::COUNT) : E ? 3 : 4; // matrices of a layer
    const auto begin = [&](size_t i) {
        return !i                      ? HEAD
               : i == all.size()       ? h.small
               : i % each == 1 && !deep4 ? l[i / each].front
                                       : all[i]->start(0);
    };
"""),
    ("""        buffer = Store::least(size_t(largest), threads);
        least += int64_t(buffer);
""", """        buffer = Store::least(size_t(largest), threads);
        // The buffer lends memory to conversations. Those of kind 3 have no other place.
        if (shape)
            buffer += size_t(talks) * (size_t(longest / R + 1) * shape->bytes +
                                       size_t(longest / Past::EVERY + 2) * shape->mark);
        least += int64_t(buffer);
"""),
    ("""        if (E) ways = Map(size_t(h.layers * h.dim * 4));
""", """        if (E && !deep4) ways = Map(size_t(h.layers * h.dim * 4));
"""),
    ("""        while (batch < (E ? 4 * SEGMENT : SEGMENT / 4)) {""",
     """        while (batch < (deep4 ? SEGMENT : E ? 4 * SEGMENT : SEGMENT / 4)) {"""),
    ("""        store.reset(new Store(copy, base, expert, int(h.layers * E), int(E), whole ? 0 : buffer,
""", """        store.reset(new Store(copy, base, expert, int(h.layers * each1), int(each1), whole ? 0 : buffer,
"""),
    ("""    const int64_t top = int64_t(sizeof(ExpertHead)) + 2 * M + 4 * P;
""", """    const int64_t top = int64_t(sizeof(ExpertHead)) + (shared ? 4 : 2) * M + 4 * P;
"""),
    ("""    const Expert x(p, D, M);
""", """    const Expert x(p, D, M, shared > 0);
"""),
    ("""        if (!std::isfinite(float(x.mean[i]))) return false;
""", """        if (!std::isfinite(float(x.mean[i])) || (x.size && !std::isfinite(float(x.size[i])))) return false;
"""),
    ("""            need(m->h.kind == 2, "only files of large models can use a GPU");
""", """            need(m->h.kind != 3, "this model does not run on a GPU yet");
            need(m->h.kind == 2, "only files of large models can use a GPU");
"""),
    ("""        if (flags & ZD_DISK) {
            need(Cipher::usable()""", """        if (m->flags & ZD_DISK) {
            need(Cipher::usable()"""),
    ("""            Lease z(s->m);
            Decoder d(*s->m, *z);
            if (domain == ZD_PROMPT && n > 1)
                d.prompt(*s, ids, n, hidden, cancel);
            else
                d.append(*s, ids, n, hidden, cancel);
        }
""", """            Lease z(s->m);
            if (s->past)
                Deep(*s->m, *z).append(*s, ids, n, hidden, cancel);
            else {
                Decoder d(*s->m, *z);
                if (domain == ZD_PROMPT && n > 1)
                    d.prompt(*s, ids, n, hidden, cancel);
                else
                    d.append(*s, ids, n, hidden, cancel);
            }
        }
"""),
    ("""                need(e - i <= v[i].session->limit - v[i].session->n, "the session is full");
""", """                need(e - i <= v[i].session->limit - v[i].session->n, "the session is full");
                need(!parent || parent[i] == -2 || !v[i].session->past, "this model cannot try several ways at once");
"""),
    ("""            Lease z(m);
            Decoder d(*m, *z);
            d.lanes(v, parent, n);
""", """            Lease z(m);
            if (m->shape)
                Deep(*m, *z).lanes(v, n);
            else
                Decoder(*m, *z).lanes(v, parent, n);
"""),
    ("""        o->start = s->start;
        if (s->m->card) {
""", """        o->start = s->start;
        if (s->past) { // the records are shared
            *o->past = *s->past;
            o->n = s->n;
            c = o.release();
            return;
        }
        if (s->m->card) {
"""),
    ("""int zd_unfold(const zd_model* m, int l, int i, int16_t* o) {
    return guard([&] {
        need(l >= -1 && l < m->h.layers && i >= 0 && !m->feed &&
                 (l < 0 ? i < 1 + (m->first.t.panels > 0) : i < 4 + 2 * m->h.experts),
             "invalid matrix, or a model with a memory limit");
        const int e = int(l * m->h.experts) + (i - 4) / 2;
        const Tree t = l < 0   ? (i ? m->first : m->table).t
                       : i < 4 ? m->l[size_t(l)].m[i].t
                               : Expert(m->store->take(e), int(m->h.dim), int(m->h.hidden)).t[i & 1];
""", """int zd_unfold(const zd_model* m, int l, int i, int16_t* o) {
    return guard([&] {
        const bool deep = m->shape != nullptr;
        const int first = deep ? DeepLayerFile::COUNT : 4, E = int(m->h.experts) + m->shared; // then the experts
        need(l >= -1 && l < m->h.layers && i >= 0 && !m->feed &&
                 (l < 0 ? i < 1 + (m->first.t.panels > 0) : i < first + 2 * E),
             "invalid matrix, or a model with a memory limit");
        const int e = l * E + (i - first) / 2;
        const Tree t = l < 0       ? (i ? m->first : m->table).t
                       : i < first ? (deep ? m->deep[size_t(l)].m : m->l[size_t(l)].m)[i].t
                                   : Expert(m->store->take(e), int(m->h.dim), int(m->h.hidden), deep).t[i & 1];
"""),
)
sub('src/session.hpp',
    ('#include "model.hpp"\n', '#include "past.hpp"\n'),
    ("""    // During a pass: the records of even and odd layers.""",
     """    std::unique_ptr<zd::Past> past; // files of kind 3: the cache is there
    // During a pass: the records of even and odd layers."""),
)
sub('src/model.hpp',
    ("""struct Lease;""", """struct Lease;""") if False else ("""    int shared = 0;                 // experts that every token uses, after the others of a layer
""", """    int shared = 0;                 // experts that every token uses, after the others of a layer
    std::unique_ptr<zd::PastShape> shape; // of their conversations
"""),
)
sub('src/past.hpp',
    ("""    std::vector<PastPlace> layer;
    size_t bytes = 0, sums = 0;
""", """    std::vector<PastPlace> layer;
    size_t bytes = 0, sums = 0; // of a block. sums: floats
    size_t mark = 0;            // bytes of a copy of them
"""),
    ("""        bytes = (bytes + size_t(PAGE) - 1) / size_t(PAGE) * size_t(PAGE);
    }
""", """        const auto whole = [](size_t n) { return (n + size_t(PAGE) - 1) / size_t(PAGE) * size_t(PAGE); };
        bytes = whole(bytes);
        mark = whole(sums * 4);
    }
"""),
    ("""    // 32 tokens in all layers. The memory comes from the buffer for experts if there is a limit.
""", """    // 32 tokens in all layers, or a copy of the sums. The memory comes from the buffer for experts if there is a limit.
"""),
    ("""    struct Mark {
        int at;
        std::shared_ptr<const std::vector<float>> sums;
    };
""", """    struct Mark {
        int at;
        std::shared_ptr<Block> sums;

        float* p() const { return reinterpret_cast<float*>(sums->data.p); }
    };
"""),
    ("""    size_t bytes() const { return block.size() * shape->bytes + (mark.size() + 1) * shape->sums * 4; }
""", """    size_t bytes() const { return block.size() * shape->bytes + (mark.size() + 1) * shape->mark; }
"""),
    ("""    // Remembers the sums as they are now.
    void remember() {
        if (!mark.empty() && mark.back().at >= done) return;
        mark.push_back({done, std::make_shared<const std::vector<float>>(sums)});
    }

""", ""),
    ("""            sums = *mark.back().sums;
""", """            std::copy_n(mark.back().p(), sums.size(), sums.data());
"""),
)
sub('src/deep.hpp',
    ("""        std::vector<float> sums; // take the place of those of the session when the pass is over
        std::vector<Past::Mark> due;
        std::vector<std::vector<float>> mark;
    };
""", """        std::vector<float> sums; // take the place of those of the session when the pass is over
        std::vector<Past::Mark> due;
    };
"""),
    ("""q.mark[due].data() + shift""", """q.due[due].p() + shift"""),
    ("""            past.grow(past.done + e - r, m.feed ? m.store.get() : nullptr);
            Part p{s, r, e - r, past.sums, {}, {}};
""", """            Store* const lender = m.feed ? m.store.get() : nullptr;
            past.grow(past.done + e - r, lender);
            Part p{s, r, e - r, past.sums, {}};
"""),
    ("""                if (i % Past::EVERY == 0 || i == prompt) p.due.push_back({i, nullptr});
            p.mark.assign(p.due.size(), std::vector<float>(past.sums.size()));
""", """                if (i % Past::EVERY == 0 || i == prompt)
                    p.due.push_back({i, std::make_shared<Past::Block>(m.shape->mark, lender)});
"""),
    ("""            for (size_t i = 0; i < p.due.size(); i++) {
                p.due[i].sums = std::make_shared<const std::vector<float>>(std::move(p.mark[i]));
                past.mark.push_back(p.due[i]);
            }
""", """            past.mark.insert(past.mark.end(), p.due.begin(), p.due.end());
"""),
)
