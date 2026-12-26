# How it works

The program runs language models of the Llama and Qwen type. Three things take memory: the weights, the conversations and the working
space. Each has its own answer here. Models with experts, and GPUs, have a page of their own: [large.md](large.md).

## 1. Weights: multiplied while they are packed

A weight file is a sequence of blocks of 4 inputs × 32 outputs ([format.md](format.md)). For the next token, and for up to eight
tokens at once, a block is decoded into registers and multiplied right away, so an unpacked copy of a matrix never exists. For
prompts and for many conversations at once a pass has more rows. Then every thread unpacks one panel of 32 columns (49 KB for
135M), multiplies it with all rows and forgets it. The working space therefore depends on the number of rows, not on the size of a
layer: a layer of a model with 1.7 billion parameters would need 58 MB in unpacked form, one panel of it 262 KB.

There are kernels for several kinds of processors: portable ones, NEON with dot products, SME2 for the matrix unit of newer Apple
chips, and for x86-64 AVX2, AVX-VNNI and AVX-512. The program takes the best ones that the processor has. All arithmetic on
activations is integer until a fixed FP32 step at the end of each product, so all of them, any number of threads, any split of a
prompt, and any company in a batch give the same bits. Everything else is written once, with the vector instructions of 64-bit ARM;
for x86-64 the header `x86.hpp` makes these from its own.

Without a limit the file is mapped. The system then owns those pages: it shares them between processes and drops them when memory
is short, because they can be read again from the file.

## 2. Weights that do not fit: read again in every pass

With `--memory`, as many pieces of the file as the limit allows are held in memory. The rest is read again for every pass. A pass
uses the weights strictly in file order, so there is nothing to predict. Three threads read pieces of at most 512 KB ahead into
three slots (four if the limit leaves room), and a slot is free again as soon as its last block was multiplied. The reads bypass the
cache of the system, so the memory does not reappear somewhere else. The size of a piece matters: on the machine that we measured, a
pass took a quarter longer with pieces of 256 KB, and the disk was not faster with larger ones. Neighbours that stay in memory become
one piece, so the threads meet once for a matrix, and not after every 512 KB.

Every pass reads the whole rest of the file. This is why the size of the file matters twice, and why several tokens should share a
pass (see 5): one read of the weights then gives a token to each conversation, or several tokens to one. A prompt is processed with
128 to 1024 tokens per pass, depending on the limit.

## 3. Conversations: small and outside memory

A model remembers a conversation as keys and values, two sets of numbers for every token and layer. In FP32, as the original keeps
them, this is 46,080 bytes per token for the 135M model.

*Exact files* must not lose a bit. But every number of this cache is an integer, the sum that a matrix product gave, times a scale
that its row shares. So the engine stores the integers and the scale: 32 positions form a record, and every block of 4 dimensions ×
32 positions gets the number of bits that its largest integer needs, about 15 on average. That is less than half of FP32, and the numbers
that come back are the same bit for bit.

*Compact files* store 2 to 8 bits. Every group of 4 dimensions has its own width, chosen by what an error there does to the output.
Each row has one half precision scale. A token needs 7,920 bytes, 5.8 times less than FP32.

Attention decodes a small part of the cache at a time into a buffer that is used at once, so a long conversation is never unpacked
as a whole.

With `--memory` the records leave memory too, those of models with experts only when the limit has no more room for them. When 32
positions are complete they go to a temporary file. A pass then has at
most two layers of the conversation in memory: the one in use and the next one, which a helper thread reads ahead. Only the last,
incomplete records stay.

**Privacy of that file.** It has no name: it is created with access for its owner only and unlinked at once, so it disappears with
the process, also after a crash. Its content is encrypted with AES-128 in counter mode. The key comes from the random source of
the system, exists only in the memory of the process, and is never stored. Every record gets its own counter range and a range is
never used twice, also not after a conversation was shortened and continued. This protects what is left on the disk. It does not
protect against somebody who can read the memory of the running process, and it does not detect changes to the file.

## 4. Failures leave nothing behind

A call changes a session only at its very end. If it is cancelled, runs out of disk space, meets a number that is not finite, or
throws, the session is still exactly what it was before. `tests/test_engine.py` tries this with random histories, compared with
the same history in memory, and with a disk that is full.

## 5. Many tokens, one pass

The server has one thread that owns all sessions. Every pass carries the next token of each conversation, guesses for the tokens
after it, and pieces of new prompts, so long prompts do not stop the other answers. Because results do not depend on the company in
a pass, the text of an answer does not depend on who else is served, and the same seed gives the same answer at any load.

**Guesses.** A pass with ten tokens reads the weights once, like a pass with one. So it pays to guess the next tokens and to put them
into the same pass. The model checks them: a guess is used only if it is the token that would have been chosen anyway. This changes
the speed, never the text. There are three sources:

* *The text itself.* If the last tokens already occurred in the conversation, the tokens that followed them there are tried again. This
  costs nothing and helps where text repeats, such as quotes, code or tables.
* *A table in the weight file*, made once from about a million tokens that the model wrote itself (`python -m zerodram guesses`). It
  knows up to four tokens that often follow one, two or three tokens in the language of this model. With the smallest limit it is
  not loaded: a question reads 4 or 8 KB from the file, so it costs no memory. If the limit leaves room for it, it stays in memory,
  because there it saves more time than the same amount of weights.
* *A draft model* (`--draft`), a smaller model with the same tokens, which writes ahead. With sampling, two models usually disagree
  even if their probabilities are almost equal, because each one rolls its own dice. Here the random number of a token depends only
  on the seed and on its position, so the draft model chooses with the same number as the large one and agrees more often.

Every guess has a chance to be right: from the length of the repeated text, from the table, or from the draft model, corrected by
how often the guesses of that source were right lately in this conversation. The scheduler also measures how long passes with 1, 2, 4,
8, .. tokens and the choice of a token take on this machine at this moment. From all this it takes the number of guesses that gives
the most tokens per second. A pass whose weights come from the disk takes almost the same time with 1 and with 8 tokens, so there
are more guesses. With weights in the cache of the system there are one or two, or none. The next token is then only looked up
for the rows that are needed, or probably will be, because it takes more than a quarter of the time of a pass.

**Alternatives.** Often two or three tokens are about equally likely, so the guesses need not be one line of text. They form a
tree: after the last token and after every guess the scheduler considers a copy and the tokens of the table, and takes the most
likely ones of the whole tree. The chance of a guess is the product of the chances on the way to it, and the table is only asked
where its answer can still matter. One pass computes the whole tree (`zd_run_tree`). Every row sees the conversation and the
guesses on its own way, with the numbers of a pass that has only this way: in compact files the integer softmax and the weights of
the values skip the other rows, in exact files the additions happen in the order of the text. The new keys and values wait outside
of the cache. When the tokens are chosen, `zd_keep` appends those of the way that was right, without another pass. With the same
number of rows this gives about a tenth more tokens per pass than one line. SpecInfer and Sequoia check trees of guesses from a
draft model in a similar way. Here no second model is needed, and the results are those of one pass per token, bit for bit.

The recurrences of hybrid models have one memory for the whole text, which cannot show a tree. But what the last tokens add to it
is kept token by token until 32 of them are complete, so a few can be taken back without computing anything again. There the guesses
form a line of up to five, which ends where the next 32 tokens are complete. DeepSeek V4 has no guesses.

If there is a memory limit, both models share it. What is left after the smallest needs of both goes to the draft model first,
because it reads its weights once per guessed token and the large model only once per pass. The draft model writes only where this
promises more tokens per second than the other guesses. For the 360M model the 135M model never paid in our measurements: it
saves passes, but it needs memory that the large model could use. It is meant for models that are much larger than their draft.

**Reuse.** A new prompt that starts like an earlier one continues from its cache. Only requests with the same `user` field use each
other's cache, so a client cannot find out from the speed whether another `user` asked the same. Requests without that field
count as one user.

## 6. Selection of the token

Only the best token matters, not 49,152 exact scores. An integer pass over the packed table bounds every score, and about 1.4 scores
are computed exactly. The result is proven to be equal to the full evaluation: [selection.md](selection.md).

## 7. Cores of different speed

A pass has some hundred steps, and a step ends when all its blocks are done. Processors with fast and slow cores make this hard:
if every step waited for every thread, the slowest core, or a program that takes a core away, would set the speed. Ten threads
were often slower than four.

So the caller waits for blocks, not for threads. A thread that comes late finds nothing to do, and nobody waited for it. Every
thread also compares its time per block with that of the caller, and a slow one leaves the last blocks of a step to the others.
Without a memory limit the engine takes all cores but two, from four to eight threads (`--threads` changes this), and also with
other busy programs eight are faster than four here. With a memory limit that makes it read weights again, four threads are enough:
the disk decides, and every thread needs its own workspace.

Long prompts for models with experts had another place where threads waited. Each takes up to 256 rows of an expert, and the results
have to be added in the order of the experts, as sums of floating-point numbers depend on the order. When every thread waited for its
turn, one on a slow core kept the others from working for three quarters of the time. Now results that come too early are put aside, in
memory that the attention has used just before, and whoever finishes the missing one adds all that follow it. With eight threads,
Qwen3-30B-A3B reads 4,096 tokens in a third less time, and the sums are the same.

After a long text, the attention takes much of the time of the next token: with 4,096 tokens in the cache a query of every head is
compared with 4,096 keys, and as many values are added. In files with a compact cache these are sums of integers, which can be added
in any order, so all threads share one head: each takes some blocks of 128 positions. The products of a block, 16 rows of digits
with 64 columns at a time, are what the matrix unit of Apple chips is made for; it does them about eight times as fast as the
instructions of a core. The powers of the softmax are shared as well. Only their sum, whose order matters, belongs to one thread. This
way Qwen3-30B-A3B writes a token after 4,096 others in 28 ms instead of 35, with the same bits.

## Source files

| file | content |
|---|---|
| `include/zerodram.h` | the C interface |
| `src/engine.cpp`, `model.hpp`, `session.hpp` | opening and checking files, the pass over the layers, sessions |
| `src/feed.hpp` | reading pieces of the file ahead |
| `src/kernels.hpp`, `neon.cpp`, `sme.cpp`, `avx.cpp`, `math.hpp`, `lanes.hpp` | decoding and products, attention, softmax, sigmoid |
| `src/port.hpp`, `x86.hpp` | what depends on the processor |
| `src/grid.cpp`, `experts.cpp`, `uses.hpp` | weight blocks of large models, experts: reading, foreseeing, making room |
| `src/cuda.cu`, `gpu.hpp`, `card.cpp` | the engine for NVIDIA GPUs, and a helper that computes only experts: a library that is loaded only when it is needed |
| `src/exact.cpp` | the cache of exact files |
| `src/head.cpp` | token selection |
| `src/cipher.cpp`, `sha.hpp`, `map.hpp`, `pool.hpp` | encryption, checksum, pages, threads |
| `src/system.cpp` | what the system says about memory: of the process, and whether other programs need some |
| `src/text.cpp`, `unicode.inc` | tokenizer |
| `src/scheduler.cpp`, `host.cpp`, `main.cpp` | shared passes and guesses, opening models with their limits, the program |
| `src/server.cpp`, `json.hpp`, `page.inc` | HTTP, the chat page ([server.md](server.md)) |
| `src/library.cpp`, `source.cpp`, `child.cpp` | the models that can be downloaded, files of which only a part is here |
| `src/round.cpp`, `pack.cpp` | used by the converter and the compressor only |
| `python/zerodram/` | bindings, converter, compressor, table of likely tokens, writer of large files |
| `large/` | the compressor for large models, for a GPU |
