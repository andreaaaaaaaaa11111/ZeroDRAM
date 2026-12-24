---
license: apache-2.0
base_model: [HuggingFaceTB/SmolLM2-135M-Instruct, HuggingFaceTB/SmolLM2-360M-Instruct]
base_model_relation: quantized
pipeline_tag: text-generation
library_name: zerodram
language: [en]
tags: [zerodram, low-memory, tiny, chat]
---

# SmolLM2 for ZeroDRAM

Two very small chat models, with 135 and 360 million weights, for [ZeroDRAM](https://github.com/andreaaaaaaaaa11111/ZeroDRAM). They run with **7 to 10 MB of memory**, or answer hundreds of tokens per second. Good for trying the program in a minute, and for very small devices. They speak simple English and are often wrong.

| file | size | for | memory | tokens per second |
| --- | --- | --- | --- | --- |
| `compact-360m-fast.zdram` | 235 MB | speed | 10 MB, and the file in the cache of the system | 351 |
| `compact-360m.zdram` | 191 MB | the least memory (`--memory 10`) | 7.9 MB in all | 22 |
| `compact-135m-fast.zdram` | 83 MB | speed | 7 MB, and the file in the cache of the system | 770 |
| `compact-135m.zdram` | 67 MB | the least memory (`--memory 10`) | 6.6 MB in all | 54 |

Measured on a MacBook Air (M4), with whole answers to eight questions. The two files of a model hold the same weights in different forms, and the answers are the same.

## Use it

**With the app for the Mac:** [download it](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/releases/latest/download/ZeroDRAM-mac.zip), open it, choose *SmolLM2 360M*. It downloads this file by itself.

**In a terminal, on a Mac or Linux:**

```bash
git clone https://github.com/andreaaaaaaaaa11111/ZeroDRAM && cd ZeroDRAM && ./build.sh
python/zerodram/zerodram get smollm2-360m
python/zerodram/zerodram chat smollm2-360m --memory 10
```

`serve smollm2-360m --open` instead of `chat` opens a chat page in the browser, with an OpenAI-style interface for other programs. `--memory` is the limit for the whole program in MB. It changes the speed and never the answer.

How close they are to the originals, compared with files for llama.cpp: [docs/results.md](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/blob/main/docs/results.md).

## What this is

These are **not the original weights**. The weights of [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) and [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) were rounded and fitted anew by the [compressor of ZeroDRAM](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/blob/main/docs/compression.md), so answers differ from those of the originals. The files work only with ZeroDRAM (version 1.0 or newer), not with llama.cpp, Transformers or other programs. It is not made or checked by Hugging Face.

Licence: Apache-2.0, like the originals, see `LICENSE`.

SHA-256 of the files:

```
60801ab4267f7deda6bbba41cd77762433528c3e9e716591abfa3ba5ef3d482d  compact-135m-fast.zdram
df5baffcb2865682a6f362e9f4fa06ebd22cd8b8065dd06750fbc7c04e00bc4c  compact-135m.zdram
a230776a6501fc79de27a60eaca433587f81ecd7062bfae2898721b0f6bce281  compact-360m-fast.zdram
97a20603f6ba7a348715e295bf17a40e8cefa0930960e38db7b2c7992a4455be  compact-360m.zdram
```
