# ZeroDRAM

Language models on computers with little memory. *([Italiano](README.it.md))*

ZeroDRAM runs **Qwen3-30B-A3B, a chat model with 30 billion parameters, in 4 GB of memory, or in 2, or in 1**. So a computer with
8 GB has room left for everything else. On a MacBook Air it writes 18 tokens per second with a limit of 4 GB for the whole
program, 7.2 with 2 GB and 2.9 with 1 GB. The limit changes the speed and never the answer, not by one bit. It does the same for
small models: SmolLM2-135M chats with a peak of **6.6 MB**.

It is a program of 1 MB without dependencies, in C++, for Apple chips, other arm64 processors, x86-64 processors with AVX2, and
NVIDIA GPUs. It has a chat page of its own.

![The chat page: the 30B model answers within 1.8 GB, and a map shows which of its experts are in memory](docs/page.jpg)

## 30 billion parameters

| limit | memory it takes | tokens per second | first token after | read from the SSD per token |
| --- | --- | --- | --- | --- |
| 8 GB | 5.1 to 5.7 GB | 27 to 31 | 0.9 to 1.1 s | 46 to 55 MB |
| 4 GB | 4.0 GB | 17.6 to 18.7 | 1.3 s | 104 MB |
| 2 GB | 1.8 GB | 7.2 | 1.7 s | 302 MB |
| 1 GB | 0.9 GB | 2.9 | 1.9 s | 686 MB |

MacBook Air with an M4 and 16 GB. A server that stays open answers eight questions. The memory is what the computer gets back when the
program ends, with everything: weights, conversations, tokenizer, program. The weights do not go through the cache of the system, so no
copy of them hides there. If other programs need memory, ZeroDRAM gives some of its own back and gets slower.

The file takes 10.7 GB instead of 61. How close is it to the original? Compared with the common files for llama.cpp, on the same
texts, which neither of them was made with:

| file | size | divergence | exam |
| --- | --- | --- | --- |
| original | 61.1 GB | 0 | 78.8% |
| Q4_K_M | 18.6 GB | 0.014 | 78.5% |
| UD-Q3_K_XL | 13.8 GB | 0.035 | 78.5% |
| **ZeroDRAM** | **10.7 GB** | **0.055** | **77.5%** |
| UD-IQ2_M | 10.8 GB | 0.072 | 76.3% |
| UD-Q2_K_XL | 11.8 GB | 0.073 | 76.7% |

*Divergence* says how far the predicted probabilities are from those of the original, on six kinds of text (0: equal). *Exam* is the
share of right answers to 979 questions of MMLU. The files for llama.cpp have to fit into memory as a whole to run at a normal
speed.

**Two models that think before they answer**, with 8 billion parameters each:

| model | original | file | divergence | exam | exam of the original |
| --- | --- | --- | --- | --- | --- |
| DeepSeek-R1-0528-Qwen3-8B | 16.4 GB | 3.6 GB | 0.096 | 69.2% | 68.9% |
| Nemotron-Cascade-8B by NVIDIA | 16.4 GB | 4.3 GB | 0.169 | 69.7% | 70.8% |

They have no experts. Every token needs all weights, so they are quick only with a limit as large as their file.

[docs/large.md](docs/large.md) explains how this works, [docs/results.md](docs/results.md#large-models) has all numbers, also those of GPUs
and of x86-64 processors.

## Small models

SmolLM2-135M, a chat model with 135 million parameters, runs with a peak of 6.6 MB for the whole process in a short chat. With a
prompt of 1,024 tokens it is 9 MB. It then writes about 54 tokens per second. Without a limit, and with the larger `-fast` form of the
file, it writes about 770.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/memory-dark.svg">
  <img src="docs/memory-light.svg" width="760" alt="Peak memory with a prompt of 1,024 tokens: ZeroDRAM 9 to 42 MB, llama.cpp 135 to 284 MB">
</picture>

The same prompt and the tokens after it, on the same MacBook Air M4:

|  | limit | peak memory | prompt of 1,024 tokens | next token |
| --- | --- | --- | --- | --- |
| ZeroDRAM, `compact-135m-fast` | none | 27 MB | 101 ms | 1.4 ms |
| ZeroDRAM, `exact-135m-fast` | none | 42 MB | 100 ms | 1.6 ms |
| ZeroDRAM, `compact-135m` | smallest | 9 MB | 289 ms | 30 ms |
| ZeroDRAM, `exact-135m` | smallest | 12 MB | 443 ms | 41 ms |
| llama.cpp, Q8_0 | none | 284 MB | 981 ms | 2.4 ms |
| llama.cpp, Q4_K_M | none | 197 MB | 1,229 ms | 2.2 ms |
| llama.cpp, Q4_0 | none | 231 MB | 871 ms | 1.8 ms |
| llama.cpp, Q8_0, on the GPU | none | 135 MB | 151 ms | 4.9 ms |

Weights that are only mapped from their file are not in these numbers, for both programs: without a limit they also occupy the cache of
the system, which other programs can take back. With a limit nothing stays there, and the disk decides the speed. The rows of llama.cpp
show the better of four and eight threads and come from the build in Ollama 0.32.14; one that uses Apple's Accelerate library read the
prompt in 469 ms. All numbers, the settings and how to repeat them: [docs/results.md](docs/results.md).

## Why it needs so little

* **Packed weights are multiplied as they are.** A block of weights is decoded into registers and used at once. There is never an
  unpacked copy, not even of one layer.
* **Weights may stay on the disk.** A large model asks a few of its many experts for every token. These are read when they are needed, the
  next ones are foreseen, and the memory goes to those that are used most. Of a small model the program reads in every pass what
  does not fit, in large pieces and ahead of the computation.
* **Weights that take one to four bits**, chosen block by block by what an error there does to the answers, by a compressor that was made
  for this engine.
* **Conversations are small and can leave memory too**: with 2 to 8 bits per number, or without any loss. What has no room in the limit
  goes into an unnamed temporary file, encrypted with a key that exists only in memory.
* **One pass, several tokens.** The program guesses the next tokens, from the text itself, from a table in the weight file or with a
  smaller model, and checks all of them in one pass. A wrong guess costs a little time and never changes an answer.

[docs/architecture.md](docs/architecture.md) explains the engine, [docs/large.md](docs/large.md) what is different for large models, and
[docs/compression.md](docs/compression.md) the compressor.

## Try it

You need a C++20 compiler (on a Mac: `xcode-select --install`) and a processor with the dot product instructions of arm64, as all Apple
chips have, or with AVX2. The program itself needs neither Python nor any library.

```bash
./build.sh
```

**A small model.** Python 3.10 or newer with the packages `numpy` and `onnx` makes the weight file:

```bash
EXACT=1 tools/make.sh 135m
python/zerodram/zerodram chat models/exact-135m.zdram --memory 20
```

The first line downloads the INT8 export of SmolLM2-135M from Hugging Face (136 MB), checks it and converts it. This takes seconds
after the download. Without `EXACT=1` the script also makes the compact file, in about half an hour.

**The 30B model.** Its weight file is made once, on a computer with a large GPU (80 GB of memory, about 2.2 hours, see
[large/](large/README.md)). Then any computer with 10.7 GB of free disk space runs it:

```bash
python/zerodram/zerodram chat models/qwen3-30b.zdram --memory 4000
```

`--memory` is the limit for the whole program in MB. Leave out a few more experts with `--skip 0.1`, and it is about 40% faster
with a small limit and a little less exact.

## Which file for the small models

| | exact | compact |
|---|---|---|
| weights | the INT8 weights of the public export, unchanged | integers made by the compressor in `python/zerodram/compress.py` |
| results | bit for bit those of the export¹ | close to the floating point original |
| size for 135M, 360M | 95 MB, 231 MB | 67 MB, 191 MB |
| memory of a conversation | 21.8 KB per token (135M) | 7.9 KB per token |

¹ With `domain='prompt'` in the Python interface, the arithmetic of ONNX Runtime. The program and the server use one scale per token
instead, so an answer does not depend on how a text was split.

Both exist in two storages with the same numbers: the usual one, and `-fast`, which is 18% to 25% larger. Take `-fast` if you do not set
a limit, and the other one if you do, because then the disk decides. With whole answers to eight questions:

| weight file | limit | peak memory of the process | weight file in the cache of the system | tokens per second |
| --- | --- | --- | --- | --- |
| `compact-135m` | smallest | 6.6 MB | 0 | 54 |
| `compact-135m-fast` | none | 6.9 MB | up to 83 MB | 770 |
| `exact-135m` | smallest | 9.0 MB | 0 | 38 |
| `exact-135m-fast` | none | 10.6 MB | up to 112 MB | 703 |
| `compact-360m` | smallest | 7.9 MB | 0 | 22 |
| `compact-360m-fast` | none | 9.7 MB | up to 235 MB | 351 |
| `exact-360m` | smallest | 10.8 MB | 0 | 14 |
| `exact-360m-fast` | none | 14.4 MB | up to 275 MB | 338 |

The compact 135M file is closer to the original than the INT8 export of 135 MB: on books, on other languages and on chats. It is about as
close as Q4_K_M of llama.cpp, which takes 105 MB for this model.

## The program

```
zerodram chat  MODEL [options]          talk in the terminal
zerodram run   MODEL [options] [TEXT]   answer once: TEXT, or what comes from standard input
zerodram serve MODEL [options]          chat in the browser, and an OpenAI-style server, for this computer only.
                                        The page can open the other models of the folder. MODEL: may be a folder
zerodram bench MODEL [options]          speed and memory
zerodram info  MODEL                    what the file holds
zerodram version

--memory MB       limit for the whole program, with the same results: weights that do not fit are read from
                  the file again and again, conversations stay in a temporary file, encrypted with a key
                  that exists only in memory. Models with experts use it only when the limit has no more room.
                  Without a limit the system keeps the weight file in its cache, or half of the memory of the
                  computer is used if the file is larger than that
--ram-only        with --memory: conversations stay in memory, on top of the limit
--gpu             large models: an NVIDIA GPU computes, with the same results. --gpu=1: the second one
--gpu-memory MB   limit for what is on the GPU. Weights that do not fit are copied to it when they are needed
--skip X          models with experts: those whose share in a result is less than X, up to 0.12, are left out.
                  Fewer weights are read, so answers are faster with little memory, but not as good. The only
                  option that changes them. The file names a share as well, and the larger one counts
--draft MODEL     a smaller model with the same tokens writes ahead, and MODEL checks many tokens in one pass:
                  the same answers with fewer reads of its weights. For chat, run and serve
--threads N       threads that work on a pass (4 to 8, by the cores and the memory)
--context N       longest conversation in tokens (what the model allows)
--system TEXT     instruction for the model
--think           models that leave the choice: the answer begins with thoughts
--temperature X   0: always the best token (0.2)      --top-p X (0.9)   --top-k N (40)
--seed N          same seed, same answer              --max-tokens N    --stop TEXT
--raw             run: continue the text instead of answering
--port N (8080)   --host ADDRESS (127.0.0.1)          --sessions N (8)  --cache MB (1024)
                  serve: conversations at once, memory for all of them. ZERODRAM_KEY: key that clients must send
--open            serve: opens the page in the browser
--json            run, bench, info: for programs
```

**The chat page.** `zerodram serve` opens it at `http://localhost:8080`, or at once with `--open`. With a folder it offers all models in it:

```bash
python/zerodram/zerodram serve models --open
```

It shows the engine at work: the memory of the whole program, which experts are in memory at this moment, tokens per second, and what
comes from the disk. The memory limit and the model can be changed while it runs. A question can have up to four answers at once that share the
work, answers and questions can branch, and thoughts, code, tables and formulas look as they should. It works without a network, and
conversations stay in your browser. [docs/server.md](docs/server.md) has the details.

**For programs** it answers `/v1/chat/completions`, `/v1/completions` and `/v1/models` like the OpenAI API, with streaming. It listens on
this computer only, unless you give `--host` and set a key in `ZERODRAM_KEY`.

```bash
curl http://localhost:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Why is the sky blue?"}]}'
```

Conversations that run at the same time share every pass over the weights. An answer does not depend on who else is served.

## Python

```python
import zerodram as zd

with zd.Model('models/exact-135m.zdram', memory=20e6, flags=zd.DISK) as model, model.session(1024) as chat:
    state = chat.append(model.chat([dict(role='user', content='Name three rivers.')]))
    for _ in range(60):
        token = model.select(state)[0][0, 0]
        text = model.decode([token])
        if not text:  # a special token ends the answer
            break
        print(text, end='', flush=True)
        state = chat.append([token])
```

`PYTHONPATH=python` is enough after `./build.sh`, or `pip install .` Sessions can be copied (`fork`) and shortened (`rewind`), and `zd.run`
puts tokens of several sessions into one pass. The C interface is [include/zerodram.h](include/zerodram.h).

## Limits

* **Models.** Tried with weights that mean something: Qwen3-30B-A3B-Instruct-2507, DeepSeek-R1-0528-Qwen3-8B, Nemotron-Cascade-8B,
  Qwen3-0.6B, and SmolLM2 with 135M and 360M parameters. Models with other kinds of layers need work.
* **A compressed model is not the original.** The tables above and in [docs/results.md](docs/results.md) say how far away it is. Small
  models are quick and often wrong, large ones less often.
* **With little memory the SSD decides the speed**, and it stays busy: with a limit of 1 GB the 30B model reads about 686 MB per
  token. It only reads; the conversations are the only thing that is written. An external or old disk is much slower.
* **Long prompts take time.** The 30B model reads about 300 tokens of a prompt per second on the MacBook Air with a limit of 4 GB.
* **Measured** on one MacBook Air without a fan and on virtual machines with Linux. The Mac has 16 GB. The limit keeps the program
  within 4 GB or less there, but a computer that has only 8 GB was not at hand. The GPU part runs on NVIDIA GPUs only, not on that
  of a Mac.
* The matrix unit (SME2) is used on Apple M4 and later.

## Tests

```bash
./build.sh && cd tests && PYTHONPATH=../python python3 -m unittest
```

They need no model: they make small random ones, compare all kernels, thread counts, limits and storages bit for bit, compare the
results with a NumPy version of the same arithmetic, damage files, interrupt calls, fill the disk, and use the program and the server like
a client. The part for GPUs is also tested without one, with an emulation of what it uses. The public tests run on macOS and on Linux, on
arm64 and x86-64. [docs/results.md](docs/results.md) lists the further checks with the real models.

## Licence

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The models keep their own licence: Apache-2.0 for SmolLM2 and
Qwen3, MIT for DeepSeek-R1-0528-Qwen3-8B, the NVIDIA Open Model License for Nemotron-Cascade-8B.
