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
/* Flags of zd_open. ZD_DISK: sessions keep the finished parts of their cache in an unnamed temporary file (in TMPDIR), encrypted
   with a key that exists only in memory. The others are test hooks: force a kernel tier, fail once in layer 1. */
enum { ZD_NEON = 1, ZD_SCALAR = 2, ZD_FAULT = 4, ZD_DISK = 8 };
/* Quantisation domain of the activations. The two give different, individually reproducible, results.
   ZD_ROW:    every token has its own scale. Results do not depend on how a prompt is split into calls.
   ZD_PROMPT: one scale for the whole prompt, as in the original ONNX graph. Only for an empty session. */
enum { ZD_ROW = 0, ZD_PROMPT = 1 };
const char* zd_error(void);
/* threads: used by one call. memory: 0 maps the file, so the system manages and shares its pages. Otherwise a limit in bytes for
   weights and working space, with one conversation of up to 2048 tokens at a time: weights that do not fit are read again in
   every pass. Same results. Below the smallest possible limit, see zd_stats, that one is used. Caches count only with ZD_DISK. */
zd_model* zd_open(const char* file, int threads, int flags, int64_t memory);
void zd_close(zd_model*);                                    /* sessions keep the weights alive */
int zd_info(const zd_model*, int64_t out[10]); /* layers, dim, hidden, kv heads, heads, vocab, positions, bytes, kind, usual cache bytes of 32 tokens */
const char* zd_tier(const zd_model*);
zd_session* zd_session_open(zd_model*, int capacity);
void zd_session_close(zd_session*);
zd_session* zd_fork(const zd_session*); /* copy-on-write on macOS, a copy elsewhere */
int zd_length(const zd_session*);
int64_t zd_guess(const zd_model*, const int64_t* tokens, int64_t n, float* chance); /* a likely next token from the table in the file, -1: none */
int64_t zd_size(const zd_session*); /* bytes of its cache */
int zd_truncate(zd_session*, int n);
/* Append n tokens. hidden receives the normalised state of the last one. cancel may be NULL. */
int zd_append(zd_session*, const int64_t* ids, int n, int domain, float* hidden, const int32_t* cancel);
/* Independent single-token steps that share one pass over the weights. Lanes of one session are adjacent and
   take consecutive positions. Row i equals what sequential one-token appends would return, bit for bit.
   hidden may be NULL for a token whose state is not needed. */
typedef struct { zd_session* session; int64_t token; float* hidden; } zd_lane;
int zd_run(const zd_lane*, int n); /* 1 <= n <= 256 */
/* The k best tokens of each row, equal to a full evaluation of all scores followed by a sort (ties: lower id).
   exact 0: scores from the integer pass, for sampling. They are reproducible and about 1e-3 from the full evaluation. */
int zd_select(zd_model*, const float* hidden, int rows, int k, int exact, uint32_t* ids, float* scores);
int zd_scores(zd_model*, const float* hidden, float* scores); /* the full evaluation, for tests and calibration */
/* Text. The tokenizer is a part of the weight file. These return the length of the result, or -1; nothing is written if the
   length exceeds the capacity. special: strings such as <|im_end|> in the text become the token of that name. */
int64_t zd_encode(const zd_model*, const char* text, int64_t bytes, int special, int64_t* ids, int64_t capacity);
int64_t zd_decode(const zd_model*, const int64_t* ids, int64_t n, char* text, int64_t capacity); /* special tokens give no text */
/* The prompt for the next answer after n messages. roles: system, user or assistant. */
int64_t zd_chat(const zd_model*, const char* const* roles, const char* const* texts, int n, int64_t* ids, int64_t capacity);
const char* zd_note(const zd_model*); /* JSON: origin and licence of the weights */
int zd_export_kv(const zd_session*, int layer, int value, float* out); /* [kv heads][length][64] */
int zd_names(const zd_model*, uint32_t* token, float* scale); /* of the columns of the token table */
int zd_unfold(const zd_model*, int layer, int matrix, int16_t* out); /* matrix 0..3, layer -1: token table */
/* Used by the converter and the compressor only, see src/round.cpp and src/pack.cpp. */
void zd_round(float* w, int k, int n, const float* u, const float* a, const float* c, int threads, int16_t* q);
int64_t zd_pack(const int16_t* w, int k, int n, int flags, int top, const uint8_t* lengths, const uint8_t* classes, const uint8_t* side, int lead, int64_t base, uint8_t* out, void* dir, int64_t* counts);
/* file, reserved scratch bytes, scratch sets, selections, exact scores, and with a memory limit: weights in memory, workspace of
   ZD_DISK, the smallest possible limit */
int zd_stats(zd_model*, int64_t out[8]);
#ifdef __cplusplus
}
#endif
