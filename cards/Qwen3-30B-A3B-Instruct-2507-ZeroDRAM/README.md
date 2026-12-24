---
license: apache-2.0
base_model: Qwen/Qwen3-30B-A3B-Instruct-2507
base_model_relation: quantized
pipeline_tag: text-generation
library_name: zerodram
language: [en, zh, it, fr, de, es, pt, ru, ja, ko, ar]
tags: [zerodram, low-memory, moe, ssd-offload, chat]
---

# Qwen3 30B for ZeroDRAM

A chat model with 30 billion weights that runs in **4 GB of memory, or in 2, or in 1**, on a normal computer without a graphics card. One file of 10.7 GB instead of 61, for [ZeroDRAM](https://github.com/andreaaaaaaaaa11111/ZeroDRAM).

It answers well in many languages and writes code. Of the models for ZeroDRAM this is the one to start with.

## Use it

**With the app for the Mac:** [download it](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/releases/latest/download/ZeroDRAM-mac.zip), open it, choose *Qwen3 30B*. It downloads this file by itself.

**In a terminal, on a Mac or Linux:**

```bash
git clone https://github.com/andreaaaaaaaaa11111/ZeroDRAM && cd ZeroDRAM && ./build.sh
python/zerodram/zerodram get qwen3-30b
python/zerodram/zerodram chat qwen3-30b --memory 4000
```

`serve qwen3-30b --open` instead of `chat` opens a chat page in the browser, with an OpenAI-style interface for other programs. `--memory` is the limit for the whole program in MB. It changes the speed and never the answer.

## Memory and speed

On a MacBook Air (M4, 16 GB, no fan), ZeroDRAM 3.0, a server that stays open answers eight questions:

| limit | tokens per second | first token after | read from the SSD per token |
| --- | --- | --- | --- |
| 8 GB | 30 to 40 | 0.2 to 0.4 s | 10 to 19 MB |
| 4 GB | 18 to 19 | 1.4 s | 104 MB |
| 4 GB, `--prefer 1` | 28 | 1.5 s | 80 MB |
| 2 GB | 6.9 | 1.8 s | 304 MB |
| 2 GB, `--prefer 1` | 12 | 1.7 s | 199 MB |
| 1 GB | 2.9 | 1.9 s | 694 MB |

The limit is for everything: weights, conversations, program. It changes the speed and never the answer. `--prefer 1` does change the answers a bit: a token takes experts that are in memory already if they fit nearly as well.

A token needs only a few of the 6,144 experts of the model. ZeroDRAM reads them from the disk when they are needed, foresees the next ones, and keeps those in memory that are used most. An NVIDIA A100 writes about 88 tokens per second (`--gpu`).

## How close to the original

Compared with common files for llama.cpp, on the same texts, which none of them was made with. *Divergence*: how far the predicted probabilities are from those of the original (0: equal). *Exam*: right answers to 979 questions of MMLU.

| file | size | divergence | exam |
| --- | --- | --- | --- |
| original | 61.1 GB | 0 | 78.8% |
| Q4_K_M | 18.6 GB | 0.014 | 78.5% |
| UD-Q3_K_XL | 13.8 GB | 0.035 | 78.5% |
| **this file** | **10.7 GB** | **0.054** | **77.9%** |
| UD-IQ2_M | 10.8 GB | 0.072 | 76.3% |
| UD-Q2_K_XL | 11.8 GB | 0.073 | 76.7% |

All measurements: [docs/results.md](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/blob/main/docs/results.md).

## What this is

These are **not the original weights**. The weights of [Qwen/Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507) were rounded and fitted anew by the [compressor of ZeroDRAM](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/tree/main/large), so answers differ from those of the original. The file works only with ZeroDRAM (version 2.1 or newer), not with llama.cpp, Transformers or other programs. It is not made or checked by the Qwen team.

Licence: Apache-2.0, like the original, see `LICENSE`.

SHA-256 of the file:

```
d05cc71ca2b3751bdfe7892e8ae6f15c418c1fce281216ea5a2ed061a7a56d92  qwen3-30b.zdram
```
