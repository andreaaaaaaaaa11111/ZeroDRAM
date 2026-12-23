# Weight file, format 4

One file holds everything: weights, tokenizer, chat format, origin. It is written by `python -m zerodram` and read by
`src/engine.cpp`. All numbers are little endian. Offsets count from the start of the file.

| part | content |
|---|---|
| 0 | header, `Header` in `src/model.hpp`, 280 bytes, padded to 4,096 |
| 4,096 | the token table, then the four matrices of every layer in the order of their use |
| `small` | everything else: directories, scales, biases, norms, rotary tables, prefix codes, tokenizer, JSON note |

The big part comes first and in the order of use, so it can be read as one stream. The rest is about 1.7 MB for
SmolLM2-135M and always stays in memory.

`digest` is the SHA-256 of the file with these 32 bytes set to zero. It is checked whenever a file is opened (about 50 ms for
65 MB). Every offset, count and group number is checked as well, so a damaged file that has a valid digest gives an error or
wrong numbers, not an access outside the file. `tests/test_files.py` damages files at random to try this.

## Kinds

**exact** (`kind` 0): the INT8 weights and scales of the ONNX file, not one integer changed.
**compact** (`kind` 1): integers made by the compressor, with scale and bias per column in half precision.

## Panels and blocks

A matrix is cut into panels of 32 columns (outputs) and a panel into blocks of 4 inputs × 32 columns. A block uses the number of
bits that its largest weight needs. This follows the weights closely, and 4 × 32 is also what the dot product instructions eat, so
a block is multiplied right after it was decoded.

**Plain storage** (`storage` 0) sorts the blocks of a panel by width. A block of `b` bits is `b` vectors of 16 bytes. No branch
depends on the data. This is the fast storage.

**Coded storage** (`storage` 1) stores the two highest magnitude bits of the four weights of a column as one symbol of a prefix
code with at most 11 bits. The sign and the lower bits stay plain. A block belongs to one of 15 classes, which tell the number
of plain bits and one of four codes. Eight bit streams per panel are decoded at the same time. This is the small storage: 16%
(exact files) to 21% (compact files) smaller, slower for single tokens, nearly the same speed for prompts.

Both storages hold the same integers, so all results are identical.

**Trellis** (compact files): bit 1 of every weight is the parity of bit 0 of three neighbours in the panel, so it is not stored.
See [compression.md](compression.md).

**Wide weights** (compact files): the few blocks with weights beyond 8 bits have a second block, `w = lo + 128 hi`.

## Tokenizer

`src/text.hpp` describes the section: special tokens, single bytes, then the merges by rank as pairs of token numbers, and the
default system message. Only the byte-level BPE type and the chat format of SmolLM2 are known.
