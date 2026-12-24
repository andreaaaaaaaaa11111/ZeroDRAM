---
license: other
license_name: nvidia-open-model-license
license_link: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/
base_model: nvidia/Nemotron-Cascade-8B
base_model_relation: quantized
pipeline_tag: text-generation
library_name: zerodram
language: [en]
tags: [zerodram, low-memory, reasoning, chat, nvidia]
---

# Nemotron Cascade 8B for ZeroDRAM

A model of NVIDIA with 8 billion weights that can **think before it answers, or answer at once**: mathematics, code, science. It runs in 5 GB of memory, on a normal computer without a graphics card. One file of 4.3 GB instead of 16.4, for [ZeroDRAM](https://github.com/andreaaaaaaaaa11111/ZeroDRAM).

## Use it

**With the app for the Mac:** [download it](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/releases/latest/download/ZeroDRAM-mac.zip), open it, choose *Nemotron Cascade 8B*. It downloads this file by itself.

**In a terminal, on a Mac or Linux:**

```bash
git clone https://github.com/andreaaaaaaaaa11111/ZeroDRAM && cd ZeroDRAM && ./build.sh
python/zerodram/zerodram get nemotron-cascade-8b
python/zerodram/zerodram chat nemotron-cascade-8b --memory 5000
```

`serve nemotron-cascade-8b --open` instead of `chat` opens a chat page in the browser, with an OpenAI-style interface for other programs. `--memory` is the limit for the whole program in MB. It changes the speed and never the answer.

It answers at once unless you ask for thoughts, with `--think`, or with the button in the chat page.

## Memory and speed

Every token needs all weights of this model. So it is quick only with a limit of about 5 GB, or without one. With less it still works, about as fast as the disk reads the file for every token. If you have little memory, [Qwen3 30B](https://huggingface.co/dgjy/Qwen3-30B-A3B-Instruct-2507-ZeroDRAM) is the better choice: it is larger, but a token needs only a small part of it.

8 threads of an Intel Xeon with 2.2 GHz write 7.8 tokens per second, an NVIDIA A100 75 (`--gpu`).

## How close to the original

*Divergence*: how far the predicted probabilities are from those of the original (0: equal), on texts the file was not made with. *Exam*: right answers to 979 questions of MMLU.

| | size | divergence | exam |
| --- | --- | --- | --- |
| original | 16.4 GB | 0 | 70.8% |
| **this file** | **4.3 GB** | **0.169** | **69.7%** |

This model loses more by compression than the others. The comparison with files for llama.cpp and all measurements: [docs/results.md](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/blob/main/docs/results.md#large-models).

## What this is

These are **not the original weights**. The weights of [nvidia/Nemotron-Cascade-8B](https://huggingface.co/nvidia/Nemotron-Cascade-8B) were rounded and fitted anew by the [compressor of ZeroDRAM](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/tree/main/large), so answers differ from those of the original. The file works only with ZeroDRAM (version 2.1 or newer), not with llama.cpp, Transformers or other programs. It is not made or checked by NVIDIA.

Licensed by NVIDIA Corporation under the NVIDIA Open Model License. A copy is in `LICENSE.txt`, the notice in `NOTICE.txt`. The changes: weights rounded and fitted anew, in the file format of ZeroDRAM.

SHA-256 of the file:

```
bfaa733a052b7d1c0dc0dda1e8e8eaca5093fb9a849f369a478c37e29374548b  nemotron-cascade-8b.zdram
```
