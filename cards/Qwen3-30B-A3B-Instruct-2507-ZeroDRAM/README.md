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

On a MacBook Air (M4, 16 GB, no fan):

| limit | memory it takes | tokens per second | first token after | read from the SSD per token |
| --- | --- | --- | --- | --- |
| 8 GB | 5.1 to 5.7 GB | 27 to 31 | 0.9 to 1.1 s | 46 to 55 MB |
| 4 GB | 4.0 GB | 17.6 to 18.7 | 1.3 s | 104 MB |
| 2 GB | 1.8 GB | 7.2 | 1.7 s | 302 MB |
| 1 GB | 0.9 GB | 2.9 | 1.9 s | 686 MB |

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
