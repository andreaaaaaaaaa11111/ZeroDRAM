"""Changes to the decoder and the model for files of kind 3. Run once in the worktree deep."""
import sys
sys.path.insert(0, '/private/tmp/claude-501/s/054643510231/scratchpad/big/page')
from sub import sub

sub('src/decoder.hpp',
    ("void sure(int); // of the GPU, see card.hpp\n\n", ""),
    ("    const float root;          // 1/sqrt(hd)\n",
     "    const float root;          // 1/sqrt(hd)\n"
     "    const int slots;           // most experts of a token\n"
     "    const float limit;         // files of kind 3: of the gates and of what they multiply\n"),
    ("          root(1.f / std::sqrt(float(hd))) {}\n",
     "          root(1.f / std::sqrt(float(hd))),\n"
     "          slots(int(m.h.top) + m.shared),\n"
     "          limit(m.d.limit) {}\n"),
    ("""    // 16 hidden units from the 32 columns of a panel: silu(gate)*up-mean.
    static void gate(const float* y, const float16_t* mean, float* o, Extent& e) {
        for (int g = 0; g < 16; g += 4) {
            const F u = vld1q_f32(y + g);
            F t = vmulq_f32(vmulq_f32(u, sigmoid(u)), vld1q_f32(y + 16 + g));
""", """    // 16 hidden units from the 32 columns of a panel: silu(gate)*up*size-mean. In files of kind 3 the gates and what
    // they multiply have a limit.
    void gate(const float* y, const float16_t* mean, const float16_t* size, float* o, Extent& e) const {
        for (int g = 0; g < 16; g += 4) {
            F u = vld1q_f32(y + g), v = vld1q_f32(y + 16 + g);
            if (size) {
                const F most = vdupq_n_f32(limit);
                u = vminq_f32(u, most);
                v = vmulq_f32(vmaxq_f32(vminq_f32(v, most), vnegq_f32(most)), load(size + g));
            }
            F t = vmulq_f32(vmulq_f32(u, sigmoid(u)), v);
"""),
    ("""        rows([&](int r, int c, Arena&) { choose(score + size_t(r) * size_t(E), c, pick + r * K, share + r * K); });
        // The rows of every expert.
""", """        rows([&](int r, int c, Arena&) { choose(score + size_t(r) * size_t(E), c, pick + r * K, share + r * K); });
        mixture(l, E, pick, share, more);
    }

    // Adds the results of these experts to x. E: experts of a layer in the file. more: working space.
    void mixture(int l, int E, const int* pick, const float* share, uint8_t* more) {
        const int K = slots;
        // The rows of every expert.
"""),
    ("                if (good) chunk(Expert(j.at, D, M), u, c, a);", "                if (good) chunk(expert(j.at), u, c, a);"),
    ("""    // The results of an expert for c rows, into a.sent.
""", """    Expert expert(const uint8_t* p) const { return {p, D, M, m.shared > 0}; }

    // The results of an expert for c rows, into a.sent.
"""),
    ("            for (int i = 0; i < c; i++) gate(a.row + i * R, e.mean + p * 16, a.units + i * M + p * 16, v[i]);",
     "            for (int i = 0; i < c; i++)\n"
     "                gate(a.row + i * R, e.mean + p * 16, e.size ? e.size + p * 16 : nullptr, a.units + i * M + p * 16, v[i]);"),
    ("        const int K = int(m.h.top), N = n * K, P1 = 2 * M / R,", "        const int K = slots, N = n * K, P1 = 2 * M / R,"),
    ("""                        const Expert e(at, D, M);
                        Row in[FEW];""", """                        const Expert e = expert(at);
                        Row in[FEW];"""),
    ("""                                gate(a.row + k * R, e.mean + p * 16, units + size_t(j.first + k) * size_t(M) + p * 16, unused);
""", """                                gate(a.row + k * R, e.mean + p * 16, e.size ? e.size + p * 16 : nullptr,
                                     units + size_t(j.first + k) * size_t(M) + p * 16, unused);
"""),
    ("""                    const Expert e(at, D, M);
                    for (int p = (part - T1) * A2;""", """                    const Expert e = expert(at);
                    for (int p = (part - T1) * A2;"""),
    ("                    gate(a.row + i * R, f.zd ? f.zd + p * 16 : nullptr, w + size_t(r + i) * size_t(M) + p * 16, v[i]);",
     "                    gate(a.row + i * R, f.zd ? f.zd + p * 16 : nullptr, nullptr, w + size_t(r + i) * size_t(M) + p * 16, v[i]);"),
    ("""        const size_t E = size_t(m.h.experts), K = size_t(m.h.top);
        return E ? N * (E + 2 * K) * 4""", """        const size_t E = size_t(m.h.experts), K = size_t(slots);
        return E ? N * (E + 2 * K) * 4"""),
)
sub('src/model.hpp',
    ("""// is plain, 1 is coded. docs/format.md describes the format.
""", """// is plain, 1 is coded. Kind 3 is the same as kind 2 with the layers of DeepSeek V4, see DeepFile. docs/format.md
// describes the format.
"""),
    ("""// Lies before a panel of a layer, kind 1.
""", """// Files of kind 3: what follows the header.
struct DeepFile {
    int64_t layer;      // [layers] DeepLayerFile
    int64_t mixer;      // the last mixing of the four branches: [4 dim][4] in half precision
    float base[4];      // and what is added there
    int64_t cos, sin;   // like those of the header, for layers with older vectors
    int32_t query;      // inputs of the second matrix
    int32_t parts;      // of what the attention returns, each with a matrix of its own
    int32_t rank;       // outputs of each
    int32_t choice;     // a query sees so many of the older vectors
    float limit, scale; // of the gates of the experts, and the sum of the shares
    int32_t rest[4];
};

struct DeepLayerFile {
    static constexpr int PARTS = 8, COUNT = PARTS + 4;
    MatrixFile m[COUNT]; // see DeepLayer
    int64_t half;        // vectors in half precision
    int64_t whole;       // and with 32 bits
    int64_t hash;        // the experts of every token [vocab][top], or 0
    int32_t ratio, rest; // tokens of an older vector: 0, 4 or 128
};

// Lies before a panel of a layer, kind 1.
"""),
    ("""              sizeof(ExpertFile) == 16 && sizeof(ExpertHead) == 16);
""", """              sizeof(ExpertFile) == 16 && sizeof(ExpertHead) == 16 && sizeof(DeepFile) == 88 &&
              sizeof(DeepLayerFile) == 224);
"""),
    ("""// The place of every token in the table.
struct Index {""", """// A layer of DeepSeek V4. The state of a token has four branches, and a small function of the whole state says how they
// are mixed before a block and where its result goes. Matrices: 0: from the input of the attention to a compressed query,
// the vector that is key and value at once, and what makes the older vectors and their index. 1: from the compressed query
// to the queries and those for the index. 2 to 9: the results of 8 heads each. 10: from these to the state. 11: the
// router.
struct DeepLayer {
    Matrix m[DeepLayerFile::COUNT];
    int ratio;
    // Weights of the mixing [4 dim][24] for both blocks, scales and what is subtracted for the inputs of the products.
    const float16_t *mix[2], *n1, *z1, *n2, *z2, *qn, *zq, *ao, *zo, *kn;
    // Older vectors: scale, what is added to the weights of the tokens [ratio][..], and the same for the index.
    const float16_t *cn, *place, *icn, *iplace;
    const float *base[2], *sink, *bias; // of the mixing, the score of an empty vector [heads], of the choice of experts
    const uint8_t* hash;
};

// The place of every token in the table.
struct Index {"""),
    ("""struct Expert {
    const ExpertHead* h;
    const float16_t* mean;
    Tree t[2]; // gate/up, down

    Expert(const uint8_t* p, int dim, int hidden)
        : h(reinterpret_cast<const ExpertHead*>(p)), mean(reinterpret_cast<const float16_t*>(h + 1)) {
        const uint32_t* at = reinterpret_cast<const uint32_t*>(mean + hidden);
""", """struct Expert {
    const ExpertHead* h;
    const float16_t *mean, *size; // of the hidden units. size: only in files of kind 3
    Tree t[2];                    // gate/up, down

    Expert(const uint8_t* p, int dim, int hidden, bool sized)
        : h(reinterpret_cast<const ExpertHead*>(p)),
          mean(reinterpret_cast<const float16_t*>(h + 1)),
          size(sized ? mean + hidden : nullptr) {
        const uint32_t* at = reinterpret_cast<const uint32_t*>(mean + (sized ? 2 : 1) * hidden);
"""),
    ("""    std::vector<zd::Layer> l;
""", """    std::vector<zd::Layer> l;
    zd::DeepFile d{};               // files of kind 3, with their layers
    std::vector<zd::DeepLayer> deep;
    int shared = 0;                 // experts that every token uses, after the others of a layer
"""),
)
