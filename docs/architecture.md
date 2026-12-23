# How it works

The program runs a Llama-type model on the CPU. Three things take memory: the weights, the conversations and the working space.
Each has its own answer here.

## 1. Weights: multiplied while they are packed

A weight file is a sequence of blocks of 4 inputs × 32 outputs ([format.md](format.md)). A block is decoded into registers and
multiplied at once, so for the next token no unpacked copy of a matrix ever exists. For prompts and for many conversations at once a
pass has many rows. Then every thread unpacks one panel of 32 columns (49 KB for 135M), multiplies it with all rows and forgets it. The
working space therefore depends on the number of rows, not on the size of a layer: a layer of a model with 1.7 billion parameters
would need 58 MB in unpacked form, one panel of it 262 KB.

There are three kernel tiers: scalar, NEON with dot products, and SME2. All arithmetic on activations is integer until a fixed FP32
step at the end of each product, so the three tiers, any number of threads, any split of a prompt, and any company in a batch give
the same bits.

Without a limit the file is mapped. The system then owns those pages: it shares them between processes and drops them when memory
is short, because they can be read again from the file.

## 2. Weights that do not fit: read again in every pass

With `--memory`, as many pieces of the file as the limit allows are held in memory. The rest is read again for every token. A pass
uses the weights strictly in file order, so there is nothing to predict. Three threads read pieces of at most 512 KB ahead into
three slots (four if the limit leaves room), and a slot is free again as soon as its last block was multiplied. The reads bypass the
cache of the system, so the memory does not reappear somewhere else. The size of a piece matters: on the machine that we measured,
pieces of 256 KB made the disk five times slower.

Every pass reads the whole rest of the file. This is why the size of the file matters twice, and why several conversations should share
a pass (see 5): one read of the weights then gives one token to each of them. A prompt is processed with 128 to 512 tokens per pass,
depending on the limit.

## 3. Conversations: small and outside memory

*Exact files* keep keys and values in FP32, as the original does: 46,080 bytes per token.

*Compact files* store them with 2 to 8 bits. Every group of 4 dimensions has its own width, chosen by what an error there does to the
output. Each row has one half precision scale. 32 positions form one record. Attention decodes at most 128 positions at a time into
a small buffer that is used at once, so a long conversation is never unpacked as a whole. A token needs 7,920 bytes, 5.8 times less.

With `--memory` these records leave memory too. When 32 positions are complete they go to a temporary file. A pass then has at
most two layers of the conversation in memory: the one in use and the next one, which a helper thread reads ahead. Only the last,
incomplete panel (253 KB) stays.

**Privacy of that file.** It has no name: it is created with access for its owner only and unlinked at once, so it disappears with
the process, also after a crash. Its content is encrypted with AES-128 in counter mode. The key comes from the random source of
the system, exists only in the memory of the process, and is never stored. Every record gets its own counter range and a range is
never used twice, also not after a conversation was shortened and continued. This protects what is left on the disk. It does not
protect against somebody who can read the memory of the running process, and it does not detect changes to the file.

## 4. Failures leave nothing behind

A call changes a session only at its very end. If it is cancelled, runs out of disk space, meets a number that is not finite, or
throws, the session is still exactly what it was before. `tests/test_engine.py` tries this with random histories, compared with
the same history in memory, and with a disk that is full.

## 5. Several conversations, one pass

The server has one thread that owns all sessions. Every pass carries the next token of each conversation, guesses for the tokens
after it, and pieces of new prompts, so long prompts do not stop the other answers. Because results do not depend on the company in
a pass, the text of an answer does not depend on who else is served, and the same seed gives the same answer at any load.

**Guesses.** A pass with ten tokens reads the weights once, like a pass with one. So it pays to guess the next tokens and to put them
into the same pass. The model checks them: a guess is used only if it is the token that would have been chosen anyway. This changes
the speed, never the text. There are two sources:

* *The text itself.* If the last three tokens already occurred in the conversation, the tokens that followed them there are tried
  again. This costs nothing and helps where text repeats, such as quotes, code or tables.
* *A draft model* (`--draft`), a smaller model with the same tokens, which writes ahead. With sampling, two models usually disagree
  even if their probabilities are almost equal, because each one rolls its own dice. Here the random number of a token depends only
  on the seed and on its position, so the draft model chooses with the same number as the large one and agrees more often.

How many tokens are tried follows from two running estimates: how often guesses of each kind were right, and how long passes with 1,
2, 4, 8, .. tokens take on this machine at this moment. A pass whose weights come from the disk takes almost the same time with 1
and with 17 tokens, so there the guesses are long. With weights in the cache of the system they are shorter, or none.

If there is a memory limit, both models share it. What is left after the smallest needs of both goes to the draft model first,
because it reads its weights once per guessed token and the large model only once per pass.

**Reuse.** A new prompt that starts like an earlier one continues from its cache. Only requests with the same `user` field use each
other's cache, so a client cannot find out from the speed whether another `user` asked the same. Requests without that field
count as one user.

## 6. Selection of the token

Only the best token matters, not 49,152 exact scores. An integer pass over the packed table bounds every score, and about 1.4 scores
are computed exactly. The result is proven to be equal to the full evaluation: [selection.md](selection.md).

## Source files

| file | content |
|---|---|
| `include/zerodram.h` | the C interface |
| `src/engine.cpp`, `model.hpp`, `session.hpp` | opening and checking files, the pass over the layers, sessions |
| `src/feed.hpp` | reading pieces of the file ahead |
| `src/kernels.hpp`, `neon.cpp`, `sme.cpp`, `math.hpp`, `lanes.hpp` | decoding and products, attention, softmax, sigmoid |
| `src/head.cpp` | token selection |
| `src/cipher.cpp`, `sha.hpp`, `map.hpp`, `pool.hpp` | encryption, checksum, pages, threads |
| `src/text.cpp`, `unicode.inc` | tokenizer |
| `src/scheduler.cpp`, `server.cpp`, `json.hpp`, `main.cpp` | shared passes, HTTP, the program |
| `src/round.cpp`, `pack.cpp` | used by the converter and the compressor only |
| `python/zerodram/` | bindings, converter, compressor |
