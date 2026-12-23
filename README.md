# ZeroDRAM

Small language models on a Mac or another arm64 computer, in very little memory. *([Italiano](README.it.md))*

ZeroDRAM runs SmolLM2-135M, a chat model with 135 million parameters, with a peak of **@@peak@@ MB of memory for the whole
process**: weights, conversation, tokenizer and program. It then writes about @@speed_low@@ tokens per second. Without a limit, and with
the larger `-fast` form of the file, it writes about @@speed_high@@. The answers are the same in both cases, bit for bit.

@@table_main@@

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
  text itself, from a table in the weight file or with a smaller model, and checks all of them in one pass, also alternatives for
  the same place. A wrong guess costs a little time and never changes an answer.
* **Compact files.** A compressor made for this engine stores the 135M model in 67 MB. In our measurements it is closer to the
  original than the usual INT8 export of 135 MB, on books, on other languages, and in the divergence on chats.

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
| 135M, 360M | 95 MB, 231 MB | 67 MB, @@size360@@ MB |
| memory of a conversation | @@kv_exact@@ KB per token (135M) | 7.9 KB per token |

¹ With `domain='prompt'` in the Python interface, the arithmetic of ONNX Runtime. The program and the server use one scale per token
instead, so an answer does not depend on how a text was split.

Both exist in two storages with the same numbers: the usual one, and `-fast`, which is 18% to 25% larger. Take `-fast` if you do not set
a limit, and the other one if you do, because then the disk decides.

## The program

```
@@help@@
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
* The compact files are not the original model. @@limit_quality@@ They were made and measured with one model family. The compact
  360M file starts from the INT8 export, so it can only be as good as that.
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
