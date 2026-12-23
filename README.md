# ZeroDRAM

Small language models on a Mac or another arm64 computer, in very little memory. *([Italiano](README.it.md))*

ZeroDRAM runs SmolLM2-135M, a chat model with 135 million parameters, with a peak of **8.3 MB of memory for the whole
process**: weights, conversation, tokenizer and program. It then writes about 43 tokens per second. Without a limit, and with
the larger `-fast` form of the file, it writes about 550. The answers are the same in both cases, bit for bit.

| weight file | limit | peak memory of the process | weight file in the cache of the system | tokens per second |
| --- | --- | --- | --- | --- |
| `compact-135m` | smallest | 8.3 MB | 0 | 43 |
| `compact-135m-fast` | none | 6.6 MB | up to 83 MB | 546 |
| `exact-135m` | smallest | 9.5 MB | 0 | 33 |
| `exact-135m-fast` | none | 10.3 MB | up to 112 MB | 595 |
| `compact-360m` | smallest | 9.4 MB | 0 | 18 |
| `compact-360m-fast` | none | 9.7 MB | up to 235 MB | 239 |
| `exact-360m` | smallest | 11.1 MB | 0 | 13 |
| `exact-360m-fast` | none | 14.5 MB | up to 275 MB | 256 |

Peak is the largest memory of the process. Without a limit the weight file also occupies the cache of the system, which every other
program can take back. Measured on a MacBook Air M4 with whole answers to eight questions; all numbers and how to repeat
them: [docs/results.md](docs/results.md).

## Why it needs so little

* **Packed weights are multiplied as they are.** A block of weights is decoded into registers and used at once. There is never an
  unpacked copy, not even of one layer.
* **Weights may stay on the disk.** With `--memory` the program reads what does not fit again in every pass, in large pieces and
  ahead of the computation, without filling the cache of the system.
* **Conversations leave memory too**, into an unnamed temporary file, encrypted with a key that exists only in memory.
* **One pass, several tokens.** Reading the weights once for one token would be a waste. So the program guesses the next tokens, from the
  text itself, from a table in the weight file or with a smaller model, and checks all of them in one pass. A wrong guess costs
  a little time and never changes an answer.
* **Compact files.** A compressor made for this engine stores the 135M model in 67 MB. In our measurements it is closer to the
  original than the usual INT8 export of 135 MB: on books, on other languages and on chats.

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
| 135M, 360M | 95 MB, 231 MB | 67 MB, 191 MB |
| memory of a conversation | 21.8 KB per token (135M) | 7.9 KB per token |

¹ With `domain='prompt'` in the Python interface, the arithmetic of ONNX Runtime. The program and the server use one scale per token
instead, so an answer does not depend on how a text was split.

Both exist in two storages with the same numbers: the usual one, and `-fast`, which is 18% to 25% larger. Take `-fast` if you do not set
a limit, and the other one if you do, because then the disk decides.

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
--threads N       threads that work on a pass (4)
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
  Apple chips and most server chips have. Linux is supported in the code and in the tests of this repository, but we could not
  measure it.

## Tests

```bash
./build.sh && cd tests && PYTHONPATH=../python python3 -m unittest
```

They need no model: they make small random ones, compare all kernels, thread counts, limits and storages bit for bit, compare the
results with a NumPy version of the same arithmetic, damage files, interrupt calls, fill the disk, and use the program and the server like
a client. [docs/results.md](docs/results.md) lists the further checks with the real models.

## Licence

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The models keep their own licence; SmolLM2 has the same one.
