---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: text-generation
library_name: zerodram
language: [en, zh, it, fr, de, es]
tags: [zerodram, low-memory, moe, ssd-offload, reasoning, chat]
---

# Qwen4 35B A3B for ZeroDRAM

A model with **35 billion weights on a normal computer, in 4 GB of memory, or in 2**, without a graphics card. One file of 17.8 GB instead of 114, for [ZeroDRAM](https://github.com/andreaaaaaaaaa11111/ZeroDRAM).

A token needs only 8 of the 256 experts in each of the 40 layers, and a few rows of a table for the last two or three words. The rest stays on the SSD until it is needed. Three of four layers have a memory of fixed size instead of an attention, so long texts hardly make it slower.

## Use it

**With the app for the Mac:** [download it](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/releases/latest/download/ZeroDRAM-mac.zip), open it, choose *Qwen4 35B*. It downloads this file by itself.

**In a terminal, on a Mac or Linux:**

```bash
git clone https://github.com/andreaaaaaaaaa11111/ZeroDRAM && cd ZeroDRAM && ./build.sh
python/zerodram/zerodram get qwen4-35b
python/zerodram/zerodram chat qwen4-35b --memory 8000
```

`serve qwen4-35b --open` instead of `chat` opens a chat page in the browser, with an OpenAI-style interface for other programs. `--memory` is the limit for the whole program in MB. It changes the speed and never the answer.

It answers at once unless you ask for thoughts, with `--think`, or with the button in the chat page. This file reads **text only**: the part of the original that sees pictures is left out.

## Memory and speed

On a MacBook Air (M4, 16 GB, no fan), a server that stays open answers eight questions:

| limit | tokens per second | first token |
| --- | --- | --- |
| 8 GB | 25 to 31 | 0.4 to 0.9 s |
| 6 GB | 21 | 1.2 s |
| 4 GB | 15 | 1.5 s |
| 3 GB | 11 | 1.6 s |
| 2 GB | 5.5 | 1.7 s |
| 1 GB | 1.5 | 2.3 s |
| 4 GB, `--prefer 1` | 21 | 1.5 s |
| 3 GB, `--prefer 1` | 19 | 1.6 s |

`--prefer 1` takes experts that are in memory already if they fit nearly as well. It is the only one of these options that changes the answers a bit, and it is off unless you ask for it.

The memory limit changes the speed and never the answer. The file has to lie on a fast SSD inside of the computer.

## How close to the original

*Divergence*: how far the predicted probabilities are from those of the original (0: equal), on texts the file was not made with. *Exam*: right answers to 489 questions of MMLU, without thoughts.

| | size | divergence | loss | exam |
| --- | --- | --- | --- | --- |
| original | 114 GB | 0 | 2.063 | 77.7% |
| **this file** | **17.8 GB** | **0.213** | **2.083** | **76.9%** |

The divergence is larger than that of our other models, mostly in encyclopedic texts and in languages other than English (0.33 to 0.40), while the loss and the exam stay close to the original. If you want the closest copy, take [Qwen3 30B](https://huggingface.co/dgjy/Qwen3-30B-A3B-Instruct-2507-ZeroDRAM) (0.054). All measurements: [docs/results.md](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/blob/main/docs/results.md#qwen4-35b).

## What this is

These are **not the original weights**. The weights of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) were rounded and fitted anew by the [compressor of ZeroDRAM](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/tree/main/large), so answers differ from those of the original. The file works only with ZeroDRAM (version 3.0 or newer), not with llama.cpp, Transformers or other programs. It is not made or checked by Alibaba or the Qwen team.

Licence: Apache-2.0, like the original, see `LICENSE`. Changes: weights rounded and fitted anew; the parts for pictures and for guessing several tokens are left out.

SHA-256 of the file:

```
e8234bdca288b2ac2db40c14cab9610dcaf598c1df24474017a9c82a4b3bf266  qwen4-35b.zdram
```
