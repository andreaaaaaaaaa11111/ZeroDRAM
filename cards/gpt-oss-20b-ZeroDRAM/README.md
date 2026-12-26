---
license: apache-2.0
base_model: openai/gpt-oss-20b
base_model_relation: quantized
pipeline_tag: text-generation
library_name: zerodram
language: [en, it, de, fr, es]
tags: [zerodram, low-memory, moe, ssd-offload, reasoning, chat]
---

# gpt-oss 20B for ZeroDRAM

The open model of OpenAI with **21 billion weights in 8 GB of memory**, on a normal computer without a graphics card. One file of 11.5 GB instead of 13.8, for [ZeroDRAM](https://github.com/andreaaaaaaaaa11111/ZeroDRAM).

It is strong in reasoning, mathematics and code, and hardly different from the original: its experts are kept bit by bit.

A token needs only 4 of the 32 experts in each of the 24 layers. ZeroDRAM reads them from the SSD when they are needed, foresees the next ones, and keeps those in memory that are used most.

## Use it

**With the app for the Mac:** [download it](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/releases/latest/download/ZeroDRAM-mac.zip), open it, choose *gpt-oss 20B*. It downloads this file by itself.

**In a terminal, on a Mac or Linux:**

```bash
git clone https://github.com/andreaaaaaaaaa11111/ZeroDRAM && cd ZeroDRAM && ./build.sh
python/zerodram/zerodram get gpt-oss-20b
python/zerodram/zerodram chat gpt-oss-20b --memory 8000
```

`serve gpt-oss-20b --open` instead of `chat` opens a chat page in the browser, with an OpenAI-style interface for other programs. `--memory` is the limit for the whole program in MB. It changes the speed and never the answer.

It answers at once unless you ask for thoughts, with `--think`, or with the button in the chat page.

## Memory and speed

On a MacBook Air (M4, 16 GB, no fan), a server that stays open answers eight questions, with 8 seconds between them:

| limit | tokens per second | first token after |
| --- | --- | --- |
| 8 GB | 17 to 36, on average 31 | 0.8 s |
| 6 GB | 8 to 23, on average 13 | 1.5 s |
| 4 GB | about 6 | 1.8 s |

An expert has 13 MB, so this model is quick with 8 GB and slow with less. With little memory [Qwen3 30B](https://huggingface.co/dgjy/Qwen3-30B-A3B-Instruct-2507-ZeroDRAM) and [Qwen4 35B](https://huggingface.co/dgjy/Qwen4-35B-A3B-ZeroDRAM) are quicker. The limit changes the speed and never the answer. The file has to lie on a fast SSD inside of the computer.

## How close to the original

*Divergence*: how far the predicted probabilities are from those of the original (0: equal). 16 conversations that the file was not made with:

| | divergence | same most likely token | loss of the original | loss of this file |
| --- | --- | --- | --- | --- |
| the answers | 0.007 | 97.2% | 1.306 | 1.306 |
| what stands before them: marks, system message, question | 0.055 | 88.3% | 5.180 | 5.219 |

The difference comes from the inputs of every matrix, which ZeroDRAM rounds to 8 bits, and from the weights outside of the experts, which have 6 to 9 bits. This file was not tested with an exam. All measurements: [docs/results.md](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/blob/main/docs/results.md#gpt-oss-20b).

## What this is

This is **not the original file**. The experts of [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) are kept bit by bit, all other weights were rounded by the [converter of ZeroDRAM](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/tree/main/large), so answers can differ from those of the original. The file works only with ZeroDRAM (version 3.3 or newer), not with llama.cpp, Transformers or other programs. It is not made or checked by OpenAI.

Licence: Apache-2.0, like the original, see `LICENSE`. The original comes with a `USAGE_POLICY`, which is here too. Changes: all weights outside of the experts are rounded, and the file has another form.

SHA-256 of the file:

```
279fb295a8c236d4e4f545186336125f49af3c12d46bcf0fbc1ba3cb4010b02b  gpt-oss-20b.zdram
```
