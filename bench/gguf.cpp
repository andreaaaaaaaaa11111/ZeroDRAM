// What gguf.py needs from llama.cpp.
#include "llama.h"
#include <vector>

struct Model {
    llama_model* m;
    llama_context* c;
};

extern "C" {
int gguf_quantize(const char* in, const char* out, int type) {
    auto p = llama_model_quantize_default_params();
    p.ftype = llama_ftype(type);
    p.allow_requantize = true;
    return int(llama_model_quantize(in, out, &p));
}

Model* gguf_open(const char* path, int context, int threads) {
    llama_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
    auto p = llama_model_default_params();
    p.n_gpu_layers = 0;
    auto* m = llama_model_load_from_file(path, p);
    if (!m) return nullptr;
    auto q = llama_context_default_params();
    q.n_ctx = uint32_t(context);
    q.n_batch = q.n_ubatch = 256;
    q.n_threads = q.n_threads_batch = threads;
    q.offload_kqv = false;
    auto* c = llama_init_from_model(m, q);
    return c ? new Model{m, c} : nullptr;
}

// Scores of all tokens after each of n tokens, at most 256, that follow `from` earlier ones. 0 starts a new text.
int gguf_scores(Model* o, const int32_t* tokens, int n, int from, float* out) {
    if (!from) llama_kv_self_clear(o->c);
    llama_batch b = llama_batch_init(n, 0, 1);
    b.n_tokens = n;
    for (int i = 0; i < n; i++) {
        b.token[i] = tokens[i];
        b.pos[i] = from + i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = 1;
    }
    const int bad = llama_decode(o->c, b);
    const int v = llama_vocab_n_tokens(llama_model_get_vocab(o->m));
    for (int i = 0; !bad && i < n; i++) std::copy_n(llama_get_logits_ith(o->c, i), v, out + size_t(i) * size_t(v));
    llama_batch_free(b);
    return bad;
}

void gguf_close(Model* o) {
    llama_free(o->c);
    llama_model_free(o->m);
    delete o;
}
}
