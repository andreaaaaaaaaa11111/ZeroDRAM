# Large models

A model with 30 billion parameters takes 61 GB as it is published. This page describes how it runs in a few gigabytes, on a CPU or
on a GPU. The numbers are for Qwen3-30B-A3B-Instruct-2507, the measurements are in [results.md](results.md#large-models).

## Why it fits

**Few parameters work at a time.** 29 of the 30.5 billion parameters belong to 6,144 *experts*: small networks, 128 in each of the 48
layers. For every token a layer asks 8 of them. So a token needs 384 experts, 1.8 billion parameters, and not 30. The rest can
stay on the disk.

**Experts bear rough weights.** An expert sees only one token in sixteen, and its result is one of eight that are added. An error in it
counts less than one in a weight that every token uses. So the experts get about one bit per weight, the attention three to four, the
router eight. All of this comes from one rule: a weight gets a step in proportion to the harm that its error does to the answers.

**Zeros and a trellis.** At such rates the usual ways of rounding waste a lot. Here a block of 4 inputs × 32 outputs can be left out as a
whole, the values lie symmetrically around zero without zero itself, and the bits of 32 neighbours are chosen together
([format.md](format.md#large-models)).

## Experts on demand

With a memory limit, what every token needs stays in memory first: attention, routers, the table for the output. What is left is a
buffer for experts.

* **Who stays?** Every use of an expert counts, and old uses count less: half after ten tokens. The expert with the smallest number
  makes room. Real texts keep using the same experts: with room for a fifth of all experts, 295 of the 384 that a token needs are already
  there, with room for half of them, 372. If a pass has many tokens, as for a prompt, old uses fade more slowly, because such a pass
  uses most experts.
* **Reading ahead.** The router of a layer needs only the state before that layer, and this state changes slowly. So the routers of the
  next three layers are asked early, with the state of now. Eight of the twelve best experts that they name are right in nine of ten
  cases. These are read while the processor still works on the layers before. A wrong guess costs a read, never a wrong
  result: the real router decides.
* **Conversations come first.** A pass reads all of a conversation, but only a few experts. So every 32 tokens take their memory from the
  experts that are used least. Only when these have the least that they can work with, the rest of a conversation goes to the
  encrypted temporary file, as always with small models.
* **Reads bypass the cache of the system.** What the program reports is what it takes. The memory of an expert that leaves goes to the next
  one, nothing is copied or moved.
* **Every expert is checked** with a CRC-32C when it comes from the disk.

The answers do not depend on the limit. Every limit, any number of threads, and the GPU give the same bits.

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
   follows. So a GPU with 80 GB compresses a model of any depth.
2. **What is good for the answers.** One pass through the original, forward and backward, measures how strongly the answers react to
   every output of every matrix. 384 texts are enough for this.
3. **Every expert is fitted to the tokens that it gets.** Experts that are rarely asked have few samples. What is missing comes from an
   average over the layer.
4. **The student sees its own errors.** Each layer is fitted to the states that the compressed layers before it really give, and shares
   the correction of their errors.
5. **Tuning.** At the end the whole numbers stay as they are, and about 60 million others (scales and biases of the columns, scales of
   the inputs) are trained on new texts so that the answers get closer to those of the original.

The programs for this need a large GPU and are in the branch `lab`.
