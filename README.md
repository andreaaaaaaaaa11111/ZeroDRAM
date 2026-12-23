# ZeroDRAM

Small language models on a Mac or another arm64 computer, in very little memory. *([Italiano](README.it.md))*

ZeroDRAM runs SmolLM2-135M, a chat model with 135 million parameters, with a peak of **6.6 MB of memory for the whole
process** in a short chat: weights, conversation, tokenizer and program. With a prompt of 1,024 tokens it is 9 MB. It then
writes about 54 tokens per second. Without a limit, and with the larger `-fast` form of the file, it writes about 770.
The answers are the same in both cases, bit for bit.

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

Peak is the largest memory of the process. Weights that are only mapped from their file are not in it, for both programs: without
a limit they also occupy the cache of the system, which other programs can take back. With a limit nothing stays there, and the
disk decides the speed. The rows of llama.cpp show the better of four and eight threads and come from the build in Ollama 0.32.14;
one that uses Apple's Accelerate library read the prompt in 469 ms. llama.cpp runs far more models on far more computers, this is
only about small models in little memory. All numbers, the settings and how to repeat them: [docs/results.md](docs/results.md).

## Why it needs so little

* **Packed weights are multiplied as they are.** A block of weights is decoded into registers and used at once. There is never an
  unpacked copy, not even of one layer.
* **Weights may stay on the disk.** With `--memory` the program reads what does not fit again in every pass, in large pieces and
  ahead of the computation, without filling the cache of the system.
* **Conversations leave memory too**, into an unnamed temporary file, encrypted with a key that exists only in memory.
* **One pass, several tokens.** Reading the weights once for one token would be a waste. So the program guesses the next tokens, from the
  text itself, from a table in the weight file or with a smaller model, and checks all of them in one pass, also alternatives for
  the same place. A wrong guess costs a little time and never changes an answer.
* **Compact files.** A compressor made for this engine stores the 135M model in 67 MB. In our measurements it is closer to the
  original than the usual INT8 export of 135 MB: on books, on other languages and on chats. It is about as close as Q4_K_M of
  llama.cpp, which takes 105 MB for this model.

[docs/architecture.md](docs/architecture.md) explains the engine and [docs/compression.md](docs/compression.md) the compressor.

## Try it

You need an arm64 computer, a C++20 compiler (on a Mac: `xcode-select --install`) and Python 3.10 or newer with the packages
`numpy` and `onnx` to make the weight file. The program itself needs neither Python nor any library.

```bash
./build.sh
EXACT=1 tools/make.sh 135m
python/zerodram/zerodram chat models/exact-135m.zdram --memory 20
```

The second line downloads the INT8 export of SmolLM2-135M from Hugging Face (136 MB), checks it and converts it. This takes seconds
after the download. Without `EXACT=1` the script also makes the compact file, in about half an hour. This repository contains no
weights.

## Which file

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

## The program

```
zerodram chat  MODEL [options]          talk in the terminal
zerodram run   MODEL [options] [TEXT]   answer once: TEXT, or what comes from standard input
zerodram serve MODEL [options]          OpenAI-style server and a chat page, for this computer only
zerodram bench MODEL [options]          speed and memory
zerodram info  MODEL                    what the file holds
zerodram version

--memory MB       limit for the whole program, with the same results: weights that do not fit are read from
                  the file again and again, conversations stay in a temporary file, encrypted with a key
                  that exists only in memory. Without it the system keeps the weight file in its cache
--ram-only        with --memory: conversations stay in memory, on top of the limit
--draft MODEL     a smaller model with the same tokens writes ahead, and MODEL checks many tokens in one pass:
                  the same answers with fewer reads of its weights. For chat, run and serve
--threads N       threads that work on a pass (4 to 8, by the cores and the memory)
--context N       longest conversation in tokens (what the model allows)
--system TEXT     instruction for the model
--temperature X   0: always the best token (0.2)      --top-p X (0.9)   --top-k N (40)
--seed N          same seed, same answer              --max-tokens N    --stop TEXT
--raw             run: continue the text instead of answering
--port N (8080)   --host ADDRESS (127.0.0.1)          --sessions N (8)  --cache MB (1024)
                  serve: conversations at once, memory for all of them. ZERODRAM_KEY: key that clients must send
--json            run, bench, info: for programs
```

`zerodram serve` answers `/v1/chat/completions`, `/v1/completions` and `/v1/models` like the OpenAI API, with streaming, and has a small
chat page at `/`. It listens on this computer only, unless you give `--host` and set a key in `ZERODRAM_KEY`.

```bash
python/zerodram/zerodram serve models/exact-135m.zdram --memory 60 --sessions 4
```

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

* Only Llama-type models with a head dimension of 64, tied embeddings and the tokenizer of SmolLM2 were tried: the 135M and 360M versions.
  The 1.7B version has the right form, but we only measured a file of its shape with meaningless weights.
* The compact files are not the original model. For 82% to 90% of the positions the 135M file prefers the same token as the
  original (INT8 export: 80% to 89%). They were made and measured with one model family. The compact 360M file starts from the
  INT8 export, so it can only be as good as that.
* These are small models. They are quick and often wrong.
* All measurements come from one computer without a fan. Speed with a limit is the speed of its SSD, and reading weights again and
  again keeps the SSD busy. It only reads: the conversations are the only thing that is written.
* The matrix unit (SME2) is used on Apple M4 and later. Other arm64 processors need the dot product instructions, which all
  Apple chips and most server chips have. On Linux the tests pass with GCC and Clang, and the results are those of the Mac, bit for
  bit. The speed there was only measured on a virtual machine ([docs/results.md](docs/results.md)).

## Tests

```bash
./build.sh && cd tests && PYTHONPATH=../python python3 -m unittest
```

They need no model: they make small random ones, compare all kernels, thread counts, limits and storages bit for bit, compare the
results with a NumPy version of the same arithmetic, damage files, interrupt calls, fill the disk, and use the program and the server like
a client. [docs/results.md](docs/results.md) lists the further checks with the real models.

## Licence

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The models keep their own licence; SmolLM2 has the same one.
