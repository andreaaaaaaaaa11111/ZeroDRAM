/* ZeroDRAM: CPU inference for small INT8 language models. C ABI.
   Every function that can fail returns nonzero or NULL and leaves a message in zd_error() for the calling thread.
   A failed or cancelled call never changes a session: rows are committed after the last write. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct zd_model zd_model;
typedef struct zd_session zd_session;
enum { ZD_NEON = 1, ZD_SCALAR = 2, ZD_FAULT = 4 }; /* test hooks: force a kernel tier, fail once in layer 1 */
/* Quantisation domain of the activations. The two give different, individually reproducible, results.
   ZD_ROW:    every token has its own scale. Results do not depend on how a prompt is split into calls.
   ZD_PROMPT: one scale for the whole prompt, as in the original ONNX graph. Only for an empty session. */
enum { ZD_ROW = 0, ZD_PROMPT = 1 };
const char* zd_error(void);
zd_model* zd_open(const char* pack, int threads, int flags); /* threads used by one call */
void zd_close(zd_model*);                                    /* sessions keep the weights alive */
int zd_info(const zd_model*, int64_t out[10]); /* layers, dim, hidden, kv heads, heads, vocab, positions, bytes, kind, cache bytes of 32 tokens */
const char* zd_tier(const zd_model*);
zd_session* zd_session_open(zd_model*, int capacity);
void zd_session_close(zd_session*);
zd_session* zd_fork(const zd_session*); /* copy-on-write on macOS, a copy elsewhere */
int zd_length(const zd_session*);
int zd_truncate(zd_session*, int n);
/* Append n tokens. hidden receives the normalised state of the last one. cancel may be NULL. */
int zd_append(zd_session*, const int64_t* ids, int n, int domain, float* hidden, const int32_t* cancel);
/* Independent single-token steps that share one pass over the weights. Lanes of one session are adjacent and
   take consecutive positions. Row i equals what sequential one-token appends would return, bit for bit. */
typedef struct { zd_session* session; int64_t token; float* hidden; } zd_lane;
int zd_run(const zd_lane*, int n); /* 1 <= n <= 256 */
/* The k best tokens of each row, equal to a full evaluation of all scores followed by a sort (ties: lower id). */
int zd_select(zd_model*, const float* hidden, int rows, int k, uint32_t* ids, float* scores);
int zd_scores(zd_model*, const float* hidden, float* scores); /* the full evaluation, for tests and calibration */
int zd_export_kv(const zd_session*, int layer, int value, float* out); /* [kv heads][length][64] */
int zd_unfold(const zd_model*, int layer, int matrix, int16_t* out); /* matrix 0..3, layer -1: token table */
/* Used by the converter and the compressor only, see src/round.cpp and src/pack.cpp. */
void zd_round(float* w, int k, int n, const float* u, const float* v, const float* a, const float* c, int threads, int16_t* q);
int64_t zd_pack(const int16_t* w, int k, int n, int flags, int top, const uint8_t* lengths, const uint8_t* classes, int64_t base, uint8_t* out, void* dir, int64_t* counts);
int zd_stats(zd_model*, int64_t out[8]); /* mapped, scratch bytes, scratch sets, selections, exact scores */
#ifdef __cplusplus
}
#endif
