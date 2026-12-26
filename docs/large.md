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

* **Who stays?** Every use of an expert counts, and eight tokens later only half as much. The expert with the smallest number makes
  room. So the buffer follows a new subject within a sentence. Real texts keep using the same experts: with a limit of 4 GB, 284 of
  the 345 that a token of Qwen3-30B-A3B needs are already there, with 8 GB 338. A pass with many tokens, as for a prompt, uses most
  experts, so old uses fade by less than its number of tokens.
* **Reading ahead.** The router of a layer needs only the state before that layer, and this state changes slowly. So the routers of the
  next three layers are asked early, with the state of now. For the next layer they name nine of ten experts correctly, three layers ahead
  eight of ten. These are read while the processor still works on the layers before, the surest first, and those that will hardly
  count are not read early at all. A wrong guess costs a read, never a wrong result: the real router decides. The states of Qwen4
  change faster. The forecasts learn while they are used: every layer remembers by how much its last ones were wrong, corrects the
  next ones, and reads only those experts early that are sure enough. With 4 GB Qwen4 so reads 14% less, in the same time. The experts of
  gpt-oss are eight times as large, so the disk decides its speed. There it reads 10.7 instead of 16 experts per token with 6 GB, and a
  token takes 69 instead of 84 ms.
* **A head start.** While nobody asks anything, the engine fills the free part of the buffer with the experts that most texts need,
  the most used per byte first. The file says which ones these are. Five eighths of all experts, chosen like that, cover 77% of the
  uses, so the first answer of a new process is not slower than the later ones.
* **What this computer uses.** The program also remembers how often it has used every expert itself, in a small file next to the model
  (`MODEL.uses`, one number for each expert, no text, readable only for you). After some hundred tokens this counts more than what
  the model says, and old uses fade: after 30,000 tokens they count half. So the experts for your subjects are the ones that come first
  after the start, and the ones that stay if only a part of the model is on the disk. With 8 GB and Qwen4 the first answer to an
  Italian text began after 0.96 instead of 1.30 seconds, to a program after 0.95 instead of 1.31, and to an English one after 0.81 instead of
  0.83. With 5 GB there is no room for a head start, and it makes no difference.
* **Conversations come first.** A pass reads all of a conversation, but only a few experts. So every 32 tokens take their memory from the
  experts that are used least. Only when these have the least that they can work with, the rest of a conversation goes to the
  encrypted temporary file, as always with small models. DeepSeek V4 and Qwen4 change their states with every token, so they keep them
  in memory. There is always room for one conversation of 8,192 tokens, and longer ones or more of them take it from the experts. So a small
  limit also decides how long a conversation can be: with Qwen4 12,384 tokens with 2 GB, 52,576 with 2.5, and all 65,536 with 3. The
  server keeps the states of conversations that wait for the next question, too, but in no more than an eighth of this memory.
* **Long prompts borrow.** A pass with thousands of tokens needs up to 180 MB for their numbers, a pass with a single one nearly
  nothing. So this part of the limit holds experts, too. A long prompt gets it at once, and gives it back with the first new token.
* **On a Mac the buffer consists of pages of the file.** The engine tells the system which experts to read and which ones to forget, and
  nothing is copied. macOS keeps more than a third of its memory for pages of files. If a program needs more than the rest, its pages
  are packed, and packed experts do not get smaller. Pages of the file avoid that. On Linux the reads bypass the cache of the system, and the memory of an expert that leaves goes to the next one.
  An expert is large (1.6 MB), so one or two reads at a time already use all that a disk gives.
* **The limit counts everything.** A Mac does not count pages of a file for a process, so the Activity Monitor shows less than
  the engine takes. The numbers of the program and all tables here contain them.
* **A program that reads large files does not push the experts out.** macOS makes room for a backup or a download with pages that nobody
  has used for a second or two, and most experts are used less often. So the engine asks the system to hold them while it works. Next to
  a program that read 2 GB per second, Qwen3-30B-A3B with a limit of 8 GB wrote 16 to 31 tokens per second, and version 2.1 wrote 2.2 to 2.4.
* **A program that needs memory gets it.** If macOS says that memory is short, the engine first holds only half as many experts, so
  that the system can take the others, and then gives back an eighth of the buffer per second until that is enough. It takes the memory
  again when nobody uses it, or in small steps after ten quiet seconds, and later if the signs come back. Five minutes after the last
  answer it does not hold any. On Linux the sign is that memory of the program was moved to the disk: then the buffer gives back four
  times as much.
* **Every expert is checked** with a CRC-32C when it comes from the disk.

The answers do not depend on the limit. Every limit, any number of threads, every processor and the GPU give the same bits.

### The group in memory

With `--prefer` this is different. Most of the time that a token takes with a small limit is spent waiting for a few experts, and often others are
nearly as good and already there. So a token takes the group that is in memory, and another expert is read only if its score is
higher by a margin: `--prefer 1` means one standard deviation of the scores in this layer. The better ones that a token went without
are read when the disk has nothing else to do, so the group follows the subject. A prompt is always read with the best experts.

| model | margin | time per token | experts read | divergence | same first choice |
| --- | --- | --- | --- | --- | --- |
| Qwen3-30B-A3B | none | 48 ms | 39 | 0.000 | 100% |
| Qwen3-30B-A3B | 0.5 | 37 ms | 34 | 0.008 | 96% |
| Qwen3-30B-A3B | 1 | 32 ms | 28 | 0.022 | 94% |
| Qwen3-30B-A3B | 1.5 | 31 ms | 24 | 0.046 | 91% |
| Qwen4-35B-A3B | none | 56 ms | 62 | 0.000 | 100% |
| Qwen4-35B-A3B | 0.5 | 42 ms | 52 | 0.028 | 92% |
| Qwen4-35B-A3B | 1 | 39 ms | 49 | 0.044 | 90% |
| Qwen4-35B-A3B | 1.5 | 38 ms | 47 | 0.078 | 87% |

Both with a limit of 4 GB, 400 tokens of an English text and of a program, one after another.

The divergence says how far the probabilities of the next token are from those with the best experts. For comparison: compressing
Qwen3-30B-A3B has cost 0.054. The answers depend on what is in memory at the moment, so the same question can get another answer the next
time, even with a temperature of 0. That is why the option is off unless somebody asks for it.
[`bench/prefer.py`](../bench/prefer.py) makes this table.

Without `--memory`, a file that is larger than half of the memory of the computer gets a limit of that half. `--memory 0` maps the file
and leaves everything to the system.

## Lighter copies

`zerodram get MODEL --light MB` makes a smaller file of a model with experts, on this computer, without a GPU, without samples of texts and
without the room for the original. `zerodram light MODEL COPY --size MB` does the same with a file that is there. The copy is an ordinary
weight file with all experts. Unlike a part of a file, it needs no network.

* **Only experts change.** Their weights are rounded again, with a step that is 1.5 to 8 times as large, and are then packed without
  a further loss. What every token uses stays as it is.
* **Not all of them in the same way.** An expert that is used often, or that has few bits already, suffers more from a larger step. The
  program knows from measurements with real experts what a step costs and what it saves, and distributes the steps so that the sum of the
  harm is as small as it can be for the size.
* **`--for it,en,code`** says what the copy is for. Then an expert counts by how much texts of these kinds use it. 40% of its weight in this
  choice always comes from all kinds together, so that the model does not forget the rest. What this computer has done with the model
  so far (see `MODEL.uses` above) counts like one more kind.
* **It keeps up with the network.** One expert after the other arrives, is checked, rounded, packed and written. A quick core rounds 510 million
  weights per second, an expert of DeepSeek V4 in 0.04 s, so two slow ones are enough and the computer stays cool. After an interruption it
  goes on. All computers make the same file, byte for byte.

**This costs quality, more than one would think.** The files of our list are close to the limit already, with two to three bits per weight.
Measured against them, on texts that no copy was chosen with ([light-v3.2.0.txt](../results/raw/light-v3.2.0.txt)):

| copy | size | divergence | same first word |
| --- | --- | --- | --- |
| Qwen4 35B | 15.4 instead of 17.8 GB | 0.55 | 72% |
| the same, `--for it,en,code,math` | 15.4 GB | 0.51 | 75% |
| the same, for other parts of texts like these | 15.4 GB | 0.19 | 84% |
| DeepSeek V4 Flash, `--for it,en,code,math` | 85 instead of 114 GB | 0.48 | 74% |
| the same | 70 GB | 0.81 | 67% |
| the same | 60 GB | 1.19 | 61% |

The numbers of V4 come from a smaller test, with those of its experts that were on our disk. The Italian text suffers more than the average, and
mathematics less. A choice for one's own texts helps a lot if the later texts are like them, and little on a new subject. So the program does not offer such
copies by itself. Who has little room gets more from a smaller model.

**One copy costs nothing:** with `--light 104000` no weight of DeepSeek V4 is rounded. Its experts are only packed better, in 104 instead of 114 GB,
and all answers are the same, bit for bit. The page offers this one. It also saves a tenth of what has to come from the disk.

## On a GPU

`--gpu` runs all products and the conversations of Qwen3-30B-A3B, Nemotron and DeepSeek-R1 on an NVIDIA GPU. The library for it
(`src/cuda.cu`) is built if `nvcc` is there. The weights stay packed in its memory and are unpacked in the registers of the GPU while they
are multiplied. `--gpu-memory` limits what it takes, and here too the experts that are used least make room. They come again from the
memory of the computer or, with `--memory`, from the disk.

The arithmetic is the same as on the CPU: integers until one fixed step at the end of every product, and single precision without
shortcuts for the rest. So a conversation can start on a GPU and go on with a CPU, and the tests compare both bit for bit.

### A GPU beside the computer

DeepSeek V4 is five to ten times as large as the memory of a GPU for games, so most of it has to stay outside. If the weights traveled to
the GPU when they are needed, it would wait nearly all the time: a token of V4 needs 258 experts with 10 MB each. So with V4 and Qwen4
nothing travels that is large. The memory of the GPU is a second home for experts, and **every expert is computed where it is**:

* The GPU has the experts that are used most, as many as fit (`--gpu-memory` limits this). Those that follow are in the memory of the
  computer, the others on the disk.
* The computer does everything else, the attention, the routers, and the experts in its own memory. At the same time the GPU
  computes its own. Only the input of a layer goes there and the results come back: for V4 4 KB, and 16 KB per expert.
* Experts change their place in the background, while tokens are computed. The buffer of the computer follows the last few tokens, the GPU
  looks further back: there a use counts half after 128 tokens. An expert that comes must have been used twice as much as the one that goes,
  and at most four go there after a token. In a simulation with real texts both together read as little from the disk as a single memory of
  the same size.
* The results are added in the same order as always. So the GPU changes the speed and not a single bit of the answer.

How fast it is: [results.md](results.md#deepseek-v4-flash).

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
rounded here was rounded before.

## Qwen4

`large/qwen4.py` makes files of kind 4 from Qwen4-35B-A3B. Its experts and its four states work like those above. What is different:

* **Three of four layers have a recurrence instead of an attention.** 32 heads keep a matrix of 128 x 128 numbers each, which every token
  changes. It is as large after 60,000 tokens as after the first one, so long texts cost neither more memory nor more time there. The engine
  keeps what the last tokens add to it apart, and adds it up when 32 of them are complete. So a result does not depend on how a text is
  divided into passes, and the last tokens can be taken back.
* **The other layers have an attention that chooses.** A token reads at most 2,048 earlier ones: groups of four, which an index with one key
  for each group finds. A conversation takes 11 KB per token, a quarter of what Qwen3-30B-A3B needs.
* **A table knows about the last two and three tokens.** It has 160 million rows and more than half of all weights, but a token needs only 16
  rows. They are read from the disk as soon as the token is known, while the first layers work.
* **Left out:** the part that sees pictures, and the one that guesses several tokens at once.

The compressor works like that for DeepSeek V4, with less memory: an L4 with 24 GB needs 2.5 minutes for each of the 40 layers, and the
processor makes the table in the same time.

## gpt-oss

`large/gptoss.py` makes a file from gpt-oss-20b by OpenAI, 11.5 GB from 13.8, in a few minutes and without a GPU. It is a relative of the first model above:
24 layers with 32 experts each, of which a token asks four.

* **The experts are those of the original, bit by bit.** OpenAI has published them with 4 bits already: a weight is one of 0, 1, 2, 3, 4, 6, 8 and 12, with
  a sign, and 32 of them share a power of two. The file has the same numbers in another order, so that four inputs and 32 outputs are together,
  and the engine multiplies them as they are.
* **Everything else is rounded**: queries, keys, values, the output of the attention, the router and the two token tables. They have 16 bits in the original
  and 6 to 9 here.
* **An expert is large**, 8,640 rows of 2,880 weights in 13 MB. The 96 that a token asks are 1.3 GB of weights, so the speed of the memory decides.
* **Every head can look at nothing**: besides the older tokens there is one more thing to look at, with a fixed score and without a value. Every second layer
  sees only the last 128 tokens.
* **Thoughts are messages of their own**, in another channel. The engine shows them like those of other models. With `--think`, or "think" in
  the page, the model thinks as long as with OpenAI's setting *medium*, otherwise it answers at once.

A first file, 2% smaller, had a divergence of 0.10 in conversations. Nearly all of that had two causes, and both are worth a look in other models, too:

* **The token vectors.** The states begin with a size of 2.6 and end with 520, so the first layers hear every error in the vectors of the tokens. Some
  of the 2,880 dimensions hardly change from one token to the next, and there a common step is far too coarse. Now every dimension
  has a step after its own spread, with hardly more bits. That alone took away three quarters of the divergence.
* **Inputs that are always the same.** The engine rounds what a matrix gets to 8 bits, with one step for the whole vector. In this model 63% of the energy of what
  the attention gets is a constant: a few dimensions are always far from zero, and they took most of the range. So the
  mean of every dimension is subtracted before, and what the matrix would have made of it is added afterwards.
