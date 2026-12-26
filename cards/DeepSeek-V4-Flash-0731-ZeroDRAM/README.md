---
license: mit
base_model: deepseek-ai/DeepSeek-V4-Flash-0731
base_model_relation: quantized
pipeline_tag: text-generation
library_name: zerodram
language: [en, zh]
tags: [zerodram, low-memory, moe, ssd-offload, reasoning, chat]
---

# DeepSeek V4 Flash for ZeroDRAM

A model with **284 billion weights that runs in 4 GB of memory**, slowly, without a graphics card. One file of 114 GB instead of 167, for [ZeroDRAM](https://github.com/andreaaaaaaaaa11111/ZeroDRAM).

A token needs only 3% of the model, 258 of its 11,008 experts and what all tokens share. The rest stays on the disk. So the speed depends on the disk and on the memory you give it, and with little memory it takes patience. If you want quick answers on a small computer, take [Qwen3 30B](https://huggingface.co/dgjy/Qwen3-30B-A3B-Instruct-2507-ZeroDRAM).

## Use it

**With the app for the Mac:** [download it](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/releases/latest/download/ZeroDRAM-mac.zip), open it, choose *DeepSeek V4 Flash*. It downloads this file by itself.

**In a terminal, on a Mac or Linux:**

```bash
git clone https://github.com/andreaaaaaaaaa11111/ZeroDRAM && cd ZeroDRAM && ./build.sh
python/zerodram/zerodram get deepseek-v4-flash
python/zerodram/zerodram chat deepseek-v4-flash --memory 24000
```

`serve deepseek-v4-flash --open` instead of `chat` opens a chat page in the browser, with an OpenAI-style interface for other programs. `--memory` is the limit for the whole program in MB. It changes the speed and never the answer.

It answers at once unless you ask for thoughts, with `--think`, or with the button in the chat page. The file has to lie on a fast SSD inside of the computer.

## Memory and speed

The whole file does not have to fit into memory: 3.3 GB are always needed, and the experts come from the disk when a token asks for them:

| limit | seconds per token | machine |
| --- | --- | --- |
| 8 GB | 0.7 to 0.8 | MacBook Air M4, 16 GB, its own SSD |
| 4 GB | 4.2 | AMD EPYC, virtual machine, slow disk (250 MB per second) |
| 8 GB | 3.6 | AMD EPYC, virtual machine, slow disk |
| 24 GB | 0.75 | Intel Xeon, virtual machine, prompts and single tokens mixed |
| 100 GB | 0.23 | Intel Xeon, virtual machine, prompts and single tokens mixed |

Every expert that is not in memory costs a read of 10 MB, so the speed of the disk decides.

## How close to the original

*Divergence*: how far the predicted probabilities are from those of the original (0: equal), on texts the file was not made with. *Exam*: right answers to 498 questions of MMLU, without thoughts.

| | size | divergence | exam |
| --- | --- | --- | --- |
| original | 167 GB | 0 | 84.9% |
| **this file** | **114 GB** | **0.064** | **83.1%** |

It stays closest in chats, programs, mathematics and thoughts (0.012 to 0.017), and loses most in languages other than English and in encyclopedic knowledge (0.18). All measurements: [docs/results.md](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/blob/main/docs/results.md#deepseek-v4-flash).

## What this is

These are **not the original weights**. The weights of [deepseek-ai/DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) were rounded and fitted anew by the [compressor of ZeroDRAM](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/tree/main/large), so answers differ from those of the original. The file works only with ZeroDRAM (version 3.0 or newer), not with llama.cpp, Transformers or other programs. It is not made or checked by DeepSeek.

Licence: MIT, like the original, see `LICENSE`.

SHA-256 of the file:

```
1bc80f5fd0492c5201f528b19c51c129c66f63e767b4fbc195a08f79705a5321  deepseek-v4-flash.zdram
```
