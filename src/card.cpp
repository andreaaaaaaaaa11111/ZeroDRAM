// See card.hpp.
#include "card.hpp"
#include "experts.hpp"
#include <cstdlib>
#include <dlfcn.h>
using namespace zd;

namespace {
// The library for NVIDIA GPUs lies beside this one. It is another file, because it needs the driver of the GPU.
template <class F> F* driver(const char* name) {
    std::string path;
    if (const char* p = std::getenv("ZERODRAM_CUDA"))
        path = p;
    else {
        Dl_info here;
        need(dladdr(reinterpret_cast<void*>(helper), &here) && here.dli_fname, "cannot find the library for the GPU");
        path = here.dli_fname;
        const size_t end = path.rfind('/');
        path = (end == std::string::npos ? "./" : path.substr(0, end + 1)) + "libzerodram_cuda.so";
    }
    void* p = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!p) fail(("cannot use a GPU: " + std::string(dlerror())).c_str());
    F* f = reinterpret_cast<F*>(dlsym(p, name)); // The library stays, because it cannot be unloaded safely.
    need(f, "this library for the GPU is another version");
    return f;
}
} // namespace

std::unique_ptr<Aide> zd::helper(const zd_model& m, int number, int64_t memory) {
    const Header& h = m.h;
    const ExpertFile* e = m.at<ExpertFile>(h.expert);
    std::vector<uint32_t> bytes;
    for (int64_t i = 0; i < h.layers * (h.experts + m.shared); i++) bytes.push_back(uint32_t(e[i].room()));
    const AideModel o{int(h.dim), int(h.hidden), int(bytes.size()), h.kind == 3, m.d.limit, bytes.data(), memory};
    Aide* a = nullptr;
    sure(driver<decltype(zd_aide)>("zd_aide")(&o, number, &a));
    return std::unique_ptr<Aide>(a);
}

Card::Card(zd_model& model, int number, int64_t memory) : m(model), pool(std::clamp(m.threads, 1, 8)) {
    const Header& h = m.h;
    const auto start = driver<decltype(zd_gpu)>("zd_gpu");
    const int G = int(h.kv), S = m.hd / 4;
    const auto matrix = [](const Matrix& w) {
        return GpuMatrix{w.t.grid, w.t.k, w.t.panels, w.unit, w.base};
    };
    GpuModel o{};
    o.layers = int(h.layers);
    o.dim = int(h.dim);
    o.hidden = int(h.hidden);
    o.kv = G;
    o.heads = int(h.heads);
    o.head = m.hd;
    o.vocab = int(h.vocab);
    o.experts = int(h.experts);
    o.top = int(h.top);
    o.eps = h.eps;
    o.share = m.skip;
    o.from = HEAD;
    o.to = h.small;
    std::vector<GpuLayer> layer(m.l.size());
    std::vector<float> vectors(m.l.size() * (m.vectors / 2)), limit, fine;
    std::vector<int32_t> up;
    std::vector<float16_t> front(m.vectors / 2);
    for (size_t l = 0; l < layer.size(); l++) {
        const Layer& y = m.l[l];
        for (int i = 0; i < 4; i++) layer[l].m[i] = matrix(y.m[i]);
        m.read(y.front, m.vectors, front.data());
        float* v = vectors.data() + l * front.size();
        for (size_t i = 0; i < front.size(); i++) v[i] = float(front[i]);
        layer[l].vectors = v;
        for (const Slot& s : y.slot)
            for (const Stream* c : {s.k, s.v})
                for (int i = 0; i < S; i++) {
                    limit.push_back(c[i / 16].limit[i % 16]);
                    fine.push_back(c[i / 16].fine[i % 16]);
                    up.push_back(8 - c[i / 16].bits[i % 16]);
                }
    }
    for (size_t l = 0, n = size_t(2 * G * S); l < layer.size(); l++) {
        layer[l].limit = limit.data() + l * n;
        layer[l].fine = fine.data() + l * n;
        layer[l].up = up.data() + l * n;
    }
    o.layer = layer.data();
    o.table = matrix(m.table);
    o.names = m.table.lead;
    o.cos = m.at<float>(h.cos);
    o.sin = m.at<float>(h.sin);
    o.turns = int(128 + (h.positions + 127) / 128);
    if (h.experts) {
        const ExpertFile* e = m.at<ExpertFile>(h.expert);
        for (int64_t i = 0; i < h.layers * h.experts; i++) bytes.push_back(uint32_t(e[i].room()));
        o.bytes = bytes.data();
    }
    o.memory = memory;
    o.positions = int(std::min<int64_t>(m.talks * h.positions, 1 << 17));
    o.self = this;
    o.read = [](void* self, int64_t at, size_t n, uint8_t* to) { static_cast<Card*>(self)->m.read(at, n, to); };
    o.fetch = [](void* self, int e, uint8_t* to) { static_cast<Card*>(self)->fetch(e, to); };
    o.plan = [](void* self, const int* e, int n) { static_cast<Card*>(self)->m.store->plan(e, nullptr, n); };
    sure(start(&o, number, &gpu));
    tokens.resize(size_t(h.vocab));
    for (int64_t i = 0; i < h.vocab; i++) tokens[m.where[i]] = uint32_t(i);
}

Card::~Card() { delete gpu; }

// One thread copies less than a third of what the GPU can receive in the same time.
void Card::fetch(int e, uint8_t* to) {
    constexpr size_t PART = 1 << 17;
    const size_t n = bytes[size_t(e)];
    const uint8_t* p = m.store->take(e);
    pool.run(int((n + PART - 1) / PART), [&](int i, int) {
        const size_t at = size_t(i) * PART;
        std::memcpy(to + at, p + at, std::min(PART, n - at));
    });
    m.store->drop(e);
}
