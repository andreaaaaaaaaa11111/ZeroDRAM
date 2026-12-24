---
license: mit
base_model: deepseek-ai/DeepSeek-R1-0528-Qwen3-8B
base_model_relation: quantized
pipeline_tag: text-generation
library_name: zerodram
language: [en, zh]
tags: [zerodram, low-memory, reasoning, chat]
---

# DeepSeek R1 8B for ZeroDRAM

A model with 8 billion weights that **thinks before it answers**: mathematics, logic, code. It runs in 4 GB of memory, on a normal computer without a graphics card. One file of 3.6 GB instead of 16.4, for [ZeroDRAM](https://github.com/andreaaaaaaaaa11111/ZeroDRAM).

## Use it

**With the app for the Mac:** [download it](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/releases/latest/download/ZeroDRAM-mac.zip), open it, choose *DeepSeek R1 8B*. It downloads this file by itself.

**In a terminal, on a Mac or Linux:**

```bash
git clone https://github.com/andreaaaaaaaaa11111/ZeroDRAM && cd ZeroDRAM && ./build.sh
python/zerodram/zerodram get deepseek-r1-8b
python/zerodram/zerodram chat deepseek-r1-8b --memory 4000
```

`serve deepseek-r1-8b --open` instead of `chat` opens a chat page in the browser, with an OpenAI-style interface for other programs. `--memory` is the limit for the whole program in MB. It changes the speed and never the answer.

## Memory and speed

Every token needs all weights of this model. So it is quick only with a limit of about 4 GB, or without one. With less it still works, about as fast as the disk reads the file for every token. If you have little memory, [Qwen3 30B](https://huggingface.co/dgjy/Qwen3-30B-A3B-Instruct-2507-ZeroDRAM) is the better choice: it is larger, but a token needs only a small part of it.

8 threads of an Intel Xeon with 2.2 GHz write 8.7 tokens per second, an NVIDIA A100 77 (`--gpu`).

## How close to the original

*Divergence*: how far the predicted probabilities are from those of the original (0: equal), on texts the file was not made with. *Exam*: right answers to 979 questions of MMLU.

| | size | divergence | exam |
| --- | --- | --- | --- |
| original | 16.4 GB | 0 | 68.9% |
| **this file** | **3.6 GB** | **0.096** | **69.2%** |

The comparison with files for llama.cpp and all measurements: [docs/results.md](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/blob/main/docs/results.md#large-models).

## What this is

These are **not the original weights**. The weights of [deepseek-ai/DeepSeek-R1-0528-Qwen3-8B](https://huggingface.co/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B) were rounded and fitted anew by the [compressor of ZeroDRAM](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/tree/main/large), so answers differ from those of the original. The file works only with ZeroDRAM (version 2.1 or newer), not with llama.cpp, Transformers or other programs. It is not made or checked by DeepSeek.

Licence: MIT, like the original, see `LICENSE`.

SHA-256 of the file:

```
f2c8c8bd3c252c825748277a096ecea5cd23249caa865046acd874cd7ae8ac50  deepseek-r1-8b.zdram
```
