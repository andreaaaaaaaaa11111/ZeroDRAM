# Large models

A model with 30 billion parameters takes 61 GB as it is published. This page describes how it runs in a few gigabytes, on a CPU or
on a GPU. The numbers are for Qwen3-30B-A3B-Instruct-2507, the measurements are in [results.md](results.md#large-models).

## Why it fits

**Few parameters work at a time.** 29 of the 30.5 billion parameters belong to 6,144 *experts*: small networks, 128 in each of the 48
layers. For every token a layer asks at most 8 of them. So a token needs fewer than 384 experts, 1.8 billion parameters, and not 30.
The rest can stay on the disk.

**Experts bear rough weights.** An expert sees only one token in sixteen, and its result is one of eight that are added. An error in it
counts less than one in a weight that every token uses. So the experts get 2.7 bits per weight on average, the
attention 5.1, the router 8.4. All of this comes from one rule: a weight gets a step in proportion to the
harm that its error does to the answers.

**Zeros and a trellis.** At such rates the usual ways of rounding waste a lot. Here a block of 4 inputs × 32 outputs can be left out as a
whole, the values lie symmetrically around zero without zero itself, and the bits of 32 neighbours are chosen together
([format.md](format.md#large-models)).

**Weak experts are not asked.** The eight results are added with shares that sum to one, and often the last ones count for little. An
expert with a share below 0.07 is left out, which saves one read in ten. The original model with this rule answers as many
exam questions correctly as without it. The rule is part of the file, and all weights are fitted to it. With `--skip` a user can
raise the limit: at 0.10 a token needs 4.7 experts per layer instead of 7.2, for a model that is a little less exact.

## Experts on demand

With a memory limit, what every token needs stays in memory first: attention, routers, the table for the output, together 855 MB.
What is left is a buffer for experts.

* **Who stays?** Every use of an expert counts, and old uses count less. The expert with the smallest number makes room. Real texts keep
  using the same experts: with room for a fifth of all experts, 260 of the 335 that a token needs are already there, with
  room for half of them 325. If a pass has many tokens, as for a prompt, old uses fade more slowly, because such a pass uses most
  experts.
* **Reading ahead.** The router of a layer needs only the state before that layer, and this state changes slowly. So the routers of the
  next three layers are asked early, with the state of now. For the next layer they name nine of ten experts correctly, three layers ahead
  eight of ten. These are read while the processor still works on the layers before, the surest first, and those that will hardly
  count are not read early at all. A wrong guess costs a read, never a wrong result: the real router decides.
* **A head start.** While nobody asks anything, the engine fills the free part of the buffer with the experts that most texts need,
  the most used per byte first. The file says which ones these are. Five eighths of all experts, chosen like that, cover 77% of the
  uses, so the first answer of a new process is not slower than the later ones.
* **Conversations come first.** A pass reads all of a conversation, but only a few experts. So every 32 tokens take their memory from the
  experts that are used least. Only when these have the least that they can work with, the rest of a conversation goes to the
  encrypted temporary file, as always with small models.
* **Long prompts borrow.** A pass with thousands of tokens needs up to 180 MB for their numbers, a pass with a single one nearly
  nothing. So this part of the limit holds experts, too. A long prompt gets it at once, and gives it back with the first new token.
* **Reads bypass the cache of the system.** The memory of an expert that leaves goes to the next one, nothing is copied or moved. An
  expert is large (1.6 MB), so one or two reads at a time already use all that a disk gives.
* **The limit is what the computer misses**, not only what the system counts for the process. Every place in the buffer is a mapping of its
  own, because macOS keeps the pages of a mapping that is given back in part, without telling anybody.
* **Other programs come first.** A system without free memory packs what its programs use rarely, or moves it to the disk. For
  experts this is useless: they hardly get smaller, and reading them again is faster than unpacking them. So when the system starts to
  take pages away, the buffer gives back four times as much, and more if that was not enough. After ten seconds without such signs it
  grows in small steps, up to the limit. If the system takes pages again, the next attempt comes later.
* **Every expert is checked** with a CRC-32C when it comes from the disk.

The answers do not depend on the limit. Every limit, any number of threads, every processor and the GPU give the same bits.

Without `--memory`, a file that is larger than half of the memory of the computer gets a limit of that half. `--memory 0` maps the file
and leaves everything to the system.

## On a GPU

`--gpu` runs all products and the conversations on an NVIDIA GPU. The library for it (`src/cuda.cu`) is built if `nvcc` is there. The
weights stay packed in its memory and are unpacked in the registers of the GPU while they are multiplied. `--gpu-memory` limits what
it takes, and here too the experts that are used least make room. They come again from the memory of the computer or, with `--memory`,
from the disk.

The arithmetic is the same as on the CPU: integers until one fixed step at the end of every product, and single precision without
shortcuts for the rest. So a conversation can start on a GPU and go on with a CPU, and the tests compare both bit for bit.

## How the file is made

[compression.md](compression.md) describes the method for small models. For large ones:

1. **One layer at a time.** The states of all sample texts stay on the GPU. A layer is loaded, compressed and applied, then the next one
   follows. So a GPU with 80 GB compresses a model of any depth, this one in 30 minutes.
2. **What is good for the answers.** One pass through the original, forward and backward, measures how strongly the answers react to
   every output of every matrix. 384 texts are enough for this.
3. **Every expert is fitted to the tokens that it gets.** Experts that are rarely asked have few samples. What is missing comes from an
   average over the layer.
4. **The student sees its own errors.** Each layer is fitted to the states that the compressed layers before it really give, and shares
   the correction of their errors.
5. **Tuning.** At the end the whole numbers stay as they are, and about 45 million others (scales and biases of the columns, scales of
   the inputs) are trained on new texts so that the answers get closer to those of the original.

**The sample texts matter more than anything else.** An expert has 4.7 million weights and sees a few thousand tokens of the samples, so the
fit suits these tokens much better than others. Three things helped, and at the same size:

* *More kinds of text.* The first files were made with six kinds: encyclopedia, web pages, programs, mathematics, chats, and web
  pages in other languages. They looked good on new texts of these kinds, but answered far fewer exam questions correctly. The
  final samples have fifteen kinds, also questions from other exams, books, and conversations. The error on exam questions fell by a third.
* *More text.* Four times as many tokens lowered it by another 15%, and that on other new texts by a quarter.
* *Enough of every language.* The model has experts that work for one language only, and an expert that the samples hardly use gets few
  bits. With 3% of Chinese among the samples, the answers in Chinese were eight times as far from the original as those in Russian or
  English. Now a third of the samples is in other languages than English, from more than thirty of them, and a tenth in Chinese.

So a compressed model should be judged with texts and tasks that are *not* among its samples. The questions of MMLU in
[results.md](results.md#large-models) are such a task. Questions of other exams are among the samples.

What did not help: leaving every text out of its own fit (the errors of the samples are then honest, but the model is not better),
stronger ties to the original weights, other weights for rare tokens.

The programs for this need a large GPU. They are in [large/](../large/README.md).

## DeepSeek V4 Flash

DeepSeek-V4-Flash-0731 has 284 billion parameters, nine times as many as the model above. Its published weights take 167 GB, most of them
with 4 bits already. The file for ZeroDRAM has 114 GB. What is said above holds for it, too: the experts stay on the disk, the
routers of the next layers are asked early, and the limit changes the speed and not the answer. The rest is different enough to need a
decoder of its own (`src/deep.hpp`):

* **A token needs 3% of the model.** Each of the 43 layers has 256 experts and asks six of them, so a token needs 258 of 11,008. One more
  expert per layer works for all tokens and stays in memory with the attention, the routers and the tables, together 3.3 GB.
* **The experts are large**: 25 million parameters, 10 MB in the file. With a limit of 8 GB the buffer holds about 430 of them,
  less than two tokens need, so the disk decides the speed.
* **A conversation takes little memory.** A token leaves one vector of 512 bytes per layer for all heads, and it is key and value at
  once. The first two layers see only the last 128 tokens. In the others an older token is seen as a part of a group: of 4 tokens in every
  second layer, of 128 in the rest. If there are more than 512 groups of 4, an index chooses the best 512 for each token. A conversation
  needs 26 KB per token, half as much as with Qwen3-30B-A3B.
* **Four states instead of one** go through the layers. Every block takes a mixture of them, gives its result back to all four, and mixes
  them anew. The weights of these mixtures depend on the token.
* **The first three layers choose by table**: the token alone says which experts work, without a router. So their experts can be read as
  soon as the token is known.
* **Thoughts** are a choice: `--think` or `reasoning_effort`, or "think" in the chat page.

The compressor (`large/deepseek.py`) keeps the states of 1.1 million tokens for the original and for the compressed model in main memory,
73 GB, and works on one layer at a time: an A100 with 80 GB needs 1.8 hours. The original weights have only 4 bits, so what is
rounded here was rounded before. This version runs on the CPU, not on a GPU yet.
