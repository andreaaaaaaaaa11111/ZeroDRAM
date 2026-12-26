# Weight file

Files of small models have format 5, files of large ones format 7, or 6 if they come from version 2.0. DeepSeek V4 has format 8,
Qwen4 has format 9, and gpt-oss has format 10. The first part is about all of them, and the sections [large models](#large-models), [DeepSeek V4](#deepseek-v4) and
[Qwen4](#qwen4) say what is different there.

One file holds everything: weights, tokenizer, chat format, origin and licence, and optionally a table of likely next tokens. It
is written by `python -m zerodram` and read by `src/engine.cpp`. All numbers are little endian. Offsets count from the start of the
file.

| position | content |
|---|---|
| 0 | header, `Header` in `src/model.hpp`, 248 bytes (large models: 320), then zeros up to 4,096 |
| 4,096 | the token table, then the layers. A layer has its vectors first, then its four matrices in the order of their use |
| `small` | everything else: directories, last norm, rotary tables, prefix codes, tokenizer, JSON note |
| `guess` | the table of likely next tokens, if there is one. Always the last item |

The large part comes first and in the order of use, so a pass over the layers reads it as one stream. The numbers that belong to a
panel (scales, biases, token numbers) lie directly before its blocks, so they are read, used and forgotten together. Only the part
from `small` to the end stays in memory: 0.4 MB for SmolLM2-135M in coded storage, without the table of likely tokens and without
the rotary table of exact files, which are read when they are needed.

`digest` is the SHA-256 of the file with these 32 bytes set to zero; that of large models is described below. It is checked whenever a
file is opened (about 50 ms for 65 MB). Every offset, count and group number is checked as well, so a damaged file that has a valid digest gives an error or
wrong numbers, not an access outside the file. `tests/test_files.py` damages files at random to try this.

## Kinds

**exact** (`kind` 0): the INT8 weights and scales of the ONNX file, not one integer changed.

**compact** (`kind` 1): integers made by the compressor, with scale and bias per column in half precision.

**large** (`kind` 2): the same idea for models with billions of parameters, see [below](#large-models).

## Panels and blocks

A matrix is cut into panels of 32 columns (outputs), and a panel into blocks of 4 inputs × 32 columns. A block uses the number of
bits that its largest weight needs. This follows the weights closely, and 4 × 32 is also what the dot product instructions eat, so
a block is multiplied right after it was decoded.

**Plain storage** (`storage` 0) sorts the blocks of a panel by width. A block of `b` bits is `b` vectors of 16 bytes. No branch
depends on the data. This is the fast storage.

**Coded storage** (`storage` 1) stores the two highest magnitude bits of the four weights of a column as one symbol of a prefix
code with at most 11 bits. The sign and the lower bits stay plain. A block belongs to one of 15 classes, which tell the number
of plain bits and one of four codes. Eight bit streams per panel are decoded at the same time. This is the small storage: 16%
(exact files) to 21% (compact files) smaller, slower for single tokens, nearly the same speed for prompts.

Both storages hold the same integers, so all results are identical. `python -m zerodram repack` turns one into the other. In large files
only the experts can be coded, see [below](#large-models).

**Trellis** (compact files): bit 1 of every weight is the parity of bit 0 of three neighbours in the panel, so it is not stored.
See [compression.md](compression.md).

**Wide weights** (compact files): the few blocks with weights beyond 8 bits have a second block, `w = lo + 128 hi`.

## Likely next tokens

An optional table made by `python -m zerodram guesses` from text that the model wrote itself. The engine only uses it to guess: every
guess is checked by the model, so the table changes the speed and never an answer.

It consists of pages of 4,096 bytes. The first one holds the number of pages, the bits of a token number and the number of entries.
The others hold 64 sets of 16 entries. An entry belongs to the last one, two or three tokens and has 32 bits: the token (16 or 20
bits), 3 bits for the chance that it is right, and a check of the context. Up to four tokens can follow the same context, each with
an entry of its own. The hash of the last two tokens selects the page for contexts of two and of three tokens, so one read of 4 KB
answers both, and a second one is for the last token alone. Tokens after the longest context count most: those after shorter ones
share what is left of the chance. `python/zerodram/guesses.py` writes the table and `zd_model::likely` reads it.

## Tokenizer

`src/text.hpp` describes the section: special tokens, single bytes, then the merges by rank as pairs of token numbers, and the
default system message. The byte-level BPE type with the text rules of GPT-2 (SmolLM2) or of Qwen is known, and the chat format
that both share. A section for other chats names the texts around the messages of the system, the user and the assistant, and two
beginnings of an answer if the model leaves the choice whether it writes thoughts. DeepSeek needs that. In a chat with Qwen4 the
beginning of the whole text depends on this choice, too.

The vocabulary of Qwen4 is one of the kind that has no list of merges: always the pair is joined whose result has the lowest number, and
a word that is a token stays whole. For its tokens this is the same as merges in the order of their numbers, except for 201 tokens that no
merge reaches. The section has these as whole words. We compared 1.1 million tokens with the original: real texts, every character of
Unicode and every token.

## Large models

Format 7 is for models of the Qwen3 type, with and without experts, and format 10, described at the end of this section, for relatives such as gpt-oss. The numbers are for Qwen3-30B-A3B: 48 layers with 128 experts
each, of which a token uses 8.

| position | content |
|---|---|
| 0 | header |
| 4,096 | the table for the output, then the layers: vectors, queries/keys/values, attention output, and either the two matrices of the hidden units or the router of the experts |
| `small` | directories, norms, rotary tables, tokenizer, JSON note, and the place of every expert |
| `far` | what never has to be in memory: the token table of the input, if it is another one, then the experts |

An expert starts at a multiple of 16,384 bytes, the page size of Apple chips, and holds everything that it needs: units of its scales,
the means of its hidden units, a directory, and the panels of its two matrices. So one read brings one expert.

**Checks.** `digest` covers the file up to `far` only, so a file of many gigabytes opens in a fraction of a second. It is the SHA-256 of
the header, with the 32 bytes set to zero, and of the CRC-32C (4 bytes each) of every mebibyte that follows; the first of these begins
after the header. Many CPUs have instructions for CRC-32C but none for SHA-256. Every expert, and every panel of the first token table,
has a CRC-32C of its own, which is checked whenever it is read. All numbers of an expert that
say where something lies are checked too. A damaged expert ends the pass with an error, and the conversation stays as it was.

**How often an expert is used.** Because experts start at multiples of 16,384, the lowest 14 bits of their places are free. Format 7 has
there how many tokens of the samples used the expert, on a logarithmic scale: `16383 + 1024·log2(share of the tokens)`, 0 if it is not
known. The engine reads the popular ones ahead when it has nothing else to do. In format 6 these bits are zero.

**Blocks.** At one or two bits per weight every bit has to work. A block of 4 inputs × 32 columns therefore has a width *and* a step:

* A weight is `t·(2y + 1)` in units of a quarter of the step of the matrix. `y` has 2 to 8 bits, rarely 9, 11 or 13, and `t` is 2 or 3.
  The values lie symmetrically around zero, but zero is not among them: with so few values it would waste one.
* Bit 1 of `y` is the parity of bit 0 of three neighbours, as in compact files, and is not stored. So the smallest block takes one bit per
  weight.
* A block can also be zero as a whole. Then nothing is stored, not even its number. In a file with one bit per weight this is a
  third of the blocks and more.

The inputs of a panel come in sections of 1,024. A section starts with the number of its blocks of each of the 16 kinds, then come the
numbers of the groups, one byte each, then the blocks, sorted by kind. This directory costs 0.06 bits per weight. `src/grid.hpp` has
the details.

**Packed experts** (`storage` 1, from ZeroDRAM 3.2 on). Every expert is packed once more, without any loss: `python -m zerodram repack`
turns a file into the other storage, both ways, and compares every expert. The engine unpacks the first parts of an expert while the others
are on their way from the disk, and computes with the same bytes as with storage 0. What is saved: a block has the width that its largest
weight needs, but most of its weights are smaller.

* The highest bits of two or four weights are one symbol of a prefix code with at most 11 bits. Every kind of block has its own codes, for each
  matrix of each expert. The bits below are nearly random and stay as they are, as do blocks with one or two bits per weight and those with weights
  beyond 8 bits. The kinds of the blocks have a code that knows the kind of the same inputs in the panel before.
* A packed expert is a head with the lengths and the CRC-32C of its parts, what lies before the panels, the lengths of the codes, the
  parts, and 512 zeros. A part has the panels of about two million weights and can be unpacked alone.
* The parts come twice: first all but the last bits of the weights, then the last bits, which are a third of the packed expert. No code makes
  these smaller. But an expert can be used without them: every weight is then one of the two in the middle of its four possible values,
  and the errors have no direction, see `zd_rough`. That is why they come last.
* In the table of the experts, bits 43 to 55 of a place say how many units of 16,384 bytes the unpacked expert needs, and the 8 bits above them
  how many of 256 parts of the packed one come before the last bits.

**Weak experts.** The results of the experts of a token are added with shares that sum to one. The header can name a smallest
share. An expert with less is not asked, so it is not read either. The shares of the others stay as they are. `--skip` can
raise this limit for a run.

**Lengths of the tokens.** The engine picks a token without computing all products: it bounds each of them with the length of
the column of that token ([selection.md](selection.md)). The lengths are stored as float16. In a table with fine steps the columns of
frequent tokens can be longer than float16 allows, so the record of a table names a unit for them, a power of two. It is 1 in
all smaller files.

**Numbers of a layer.** Inputs of every product are shifted and scaled per input (float16), quantised to 8 bits with one range per
row, and multiplied in integers. Results get a scale and a bias per column. The keys and values of a conversation have 2 to 8 bits per
group of 4 dimensions, and each row has one scale for its keys and one for its values.

**Format 10** is for models whose layers differ from those of Qwen3, such as gpt-oss. The last four bytes of the header, zero in other files,
are two numbers of 16 bits. The first one has a bit for every difference:

| bit | name in `src/model.hpp` | meaning |
| --- | --- | --- |
| 0 | `RAW` | queries and keys are not normalised, and the layers have no vectors for that |
| 1 | `BOUNDED` | a hidden unit is `g·sigmoid(1.702·g)·(u + 1)`, with `g` at most 7 and `u` between -7 and 7 |
| 2 | `FOURS` | the weights of the experts are those of the original, with 4 bits |
| 3 | `SINKS` | in the attention of every head a vector of zeros takes part, with a score of its own (float16, after the other vectors of a layer) |

The second one is a number of tokens: the first layer and every second one after it see only the last ones, the others see all.

`FOURS`: a weight is 0, 1, 2, 3, 4, 6, 8 or 12 times a power of two, with a sign. The power is the same for 32 inputs of a column, from 0 to 10
above the smallest one of that column, which is in its scale. A panel has 528 bytes for every 32 inputs: 16 with the powers, 4 bits each, and then
the weights, 4 inputs × 32 columns after another. The codes are those of the format MXFP4, in which OpenAI has published gpt-oss, so such an
expert does not lose a single bit. `src/fours.hpp` has the order. Packing makes them hardly smaller, so there is no storage 1 for them.

`python/zerodram/large.py` writes these files from numpy arrays. It needs the finished integers: choosing them is the work of the
compressor, see [large.md](large.md).

## DeepSeek V4

Format 8, files of kind 3, is for DeepSeek-V4-Flash: 43 layers with 256 experts each, of which a token uses 6, and one more expert in
each layer for all tokens. Blocks, products, experts and checks are those of the large models. The rest follows the network:

* The header goes on after its 320 bytes with `DeepFile` (`src/model.hpp`): the weights that join the four branches of the state at
  the end, rotary tables for the layers with older vectors, and the sizes of the attention.
* A layer has twelve matrices: from the state to a short query, to the vector that is key and value at once, and to what makes the older
  vectors; from the short query to all queries; eight for the results of eight heads each, and one that joins these; and the router.
* Its vectors come in two groups. In half precision: the weights that mix the branches before both blocks, the scales and shifts of the
  inputs, the scales of the keys, and in layers with older vectors what is added to the weights of their tokens. With 32 bits: the
  constants of the mixing, the score of an empty vector for every head, and the biases of the router.
* The first three layers have no biases, but a table with the six experts of every token.
* The experts follow by layer, 257 each. The last one of a layer is the one that all tokens use, and the engine loads it when it opens the file.
* An expert has scales for its hidden units, because it clamps them before it multiplies the two halves.

Tokens are numbered by how often they occur, as in all files, so these tables are in that order, too.

## Qwen4

Format 9, files of kind 4, is for Qwen4-35B-A3B: 40 layers with 256 experts each, of which a token uses 8, and one more expert in each
layer for all tokens. Three of four layers have a recurrence, the others an attention. Blocks, products, experts and checks are those of
the large models. The rest follows the network:

* The header goes on after its 320 bytes with `HybridFile` (`src/model.hpp`): which layers have an attention, the sizes of their parts,
  the gate after the last layer, and the table of n-grams.
* A layer has up to eight matrices: from the n-grams to keys for the four branches of the state and to values, in one layer only; two for the
  gate before the recurrence or attention; one to all of its inputs, and one from its results back to the state; two for the gate before the
  experts; and the router. The last column of the router is the score of the expert that all tokens use.
* Its vectors have half precision. For both gates: scales and shifts of the inputs, and the weights of the sum of the branches. Then the scales
  of the results, and either the convolution and the decay of the recurrence, or the scales of queries and keys of the attention and its index.
* The experts follow by layer, 257 each, with the one that all tokens use at the end of its layer.
* The table of n-grams comes last. It has 160 million rows, and a token needs 16 of them, for the last two and three tokens. It never has to be
  in memory: a page of 4,096 bytes has 170 rows and a CRC-32C, and 16 small reads bring what a token needs. A row of 128 numbers is a ring of
  192 bits. Every two numbers are one of 1,024 pairs that a book in the file lists. Ten bits say which one, and those for the next pair begin
  three bits later, so neighbours share seven bits. The encoder finds the ring with the smallest error by dynamic programming. A row takes 24
  bytes in place of 256.

## Lighter copies, and files next to a model

A copy that this program has made lighter ([large.md](large.md#lighter-copies)) is a file like any other. At byte 3072, which is empty in
other files, it says what it was made of:

| bytes | type | meaning |
| --- | --- | --- |
| 0 | 8 characters | `ZDLIGHT1` |
| 8 | int64 | bytes of the original |
| 16 | 32 bytes | its SHA-256 |
| 48 | int64 | the size that was asked for |
| 56 | 16 × float32 | how much each kind of texts has counted: it, en, eu, ru, zh, ar, code, math, and room for others |
| 120 | float32 | an estimate of the harm: 1 is that of a step that is 1.5 times as large everywhere |

While it is being made its name is `NAME.zdram.light`, and a note at its end says how far it is.

`NAME.zdram.part` is a file that has not arrived completely, see [server.md](server.md#a-part-of-a-model-is-enough).

`NAME.zdram.uses` says how often this computer has used every expert. It can be deleted at any time.

| bytes | type | meaning |
| --- | --- | --- |
| 0 | 8 characters | `ZDUSES01` |
| 8 | int64 | bytes of the model: notes for another file are not used |
| 16 | int64 | number of experts, layer by layer |
| 24 | float64 | tokens that were counted. An old one counts half after 30,000 others |
| 32 | float32 each | how many of them have used every expert |
