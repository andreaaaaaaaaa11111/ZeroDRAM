# Writes the model cards for Hugging Face: python make.py [ACCOUNT]
import os, sys

ACCOUNT = sys.argv[1] if len(sys.argv) > 1 else 'dgjy'
GITHUB = 'https://github.com/andreaaaaaaaaa11111/ZeroDRAM'

USE = '''## Use it

**With the app for the Mac:** [download it]({github}/releases/latest/download/ZeroDRAM-mac.zip), open it, choose *{name}*. It downloads this file by itself.

**In a terminal, on a Mac or Linux:**

```bash
git clone {github} && cd ZeroDRAM && ./build.sh
python/zerodram/zerodram get {id}
python/zerodram/zerodram chat {id} --memory {memory}
```

`serve {id} --open` instead of `chat` opens a chat page in the browser, with an OpenAI-style interface for other programs. `--memory` is the limit for the whole program in MB. It changes the speed and never the answer.
'''

FOOT = '''## What this is

These are **not the original weights**. The weights of [{origin}](https://huggingface.co/{origin}) were rounded and fitted anew by the [compressor of ZeroDRAM]({github}/tree/main/large), so answers differ from those of the original. The file works only with ZeroDRAM (version {version} or newer), not with llama.cpp, Transformers or other programs. It is not made or checked by {maker}.

{licence}

SHA-256 of the file{plural}:

```
{sums}
```
'''


def card(front, body): return '---\n' + front.strip() + '\n---\n\n' + body.strip() + '\n'


FRONT = '''license: {licence}
base_model: {origin}
base_model_relation: quantized
pipeline_tag: text-generation
library_name: zerodram
language: [{languages}]
tags: [zerodram, low-memory, {tags}]
'''

CARDS = {}
CARDS['Qwen3-30B-A3B-Instruct-2507-ZeroDRAM'] = dict(
    name='Qwen3 30B', id='qwen3-30b', memory=4000, version='2.1', maker='the Qwen team', origin='Qwen/Qwen3-30B-A3B-Instruct-2507',
    front=dict(licence='apache-2.0', languages="en, zh, it, fr, de, es, pt, ru, ja, ko, ar", tags='moe, ssd-offload, chat'),
    files=['qwen3-30b.zdram'],
    licence='Licence: Apache-2.0, like the original, see `LICENSE`.',
    body='''# Qwen3 30B for ZeroDRAM

A chat model with 30 billion weights that runs in **4 GB of memory, or in 2, or in 1**, on a normal computer without a graphics card. One file of 10.7 GB instead of 61, for [ZeroDRAM]({github}).

It answers well in many languages and writes code. Of the models for ZeroDRAM this is the one to start with.

{use}
## Memory and speed

On a MacBook Air (M4, 16 GB, no fan), ZeroDRAM 3.0, a server that stays open answers eight questions:

| limit | tokens per second | first token after | read from the SSD per token |
| --- | --- | --- | --- |
| 8 GB | 30 to 40 | 0.2 to 0.4 s | 10 to 19 MB |
| 4 GB | 18 to 19 | 1.4 s | 104 MB |
| 4 GB, `--prefer 1` | 28 | 1.5 s | 80 MB |
| 2 GB | 6.9 | 1.8 s | 304 MB |
| 2 GB, `--prefer 1` | 12 | 1.7 s | 199 MB |
| 1 GB | 2.9 | 1.9 s | 694 MB |

The limit is for everything: weights, conversations, program. It changes the speed and never the answer. `--prefer 1` does change the answers a bit: a token takes experts that are in memory already if they fit nearly as well.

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

All measurements: [docs/results.md]({github}/blob/main/docs/results.md).
''')
CARDS['DeepSeek-R1-0528-Qwen3-8B-ZeroDRAM'] = dict(
    name='DeepSeek R1 8B', id='deepseek-r1-8b', memory=4000, version='2.1', maker='DeepSeek', origin='deepseek-ai/DeepSeek-R1-0528-Qwen3-8B',
    front=dict(licence='mit', languages='en, zh', tags='reasoning, chat'),
    files=['deepseek-r1-8b.zdram'],
    licence='Licence: MIT, like the original, see `LICENSE`.',
    body='''# DeepSeek R1 8B for ZeroDRAM

A model with 8 billion weights that **thinks before it answers**: mathematics, logic, code. It runs in 4 GB of memory, on a normal computer without a graphics card. One file of 3.6 GB instead of 16.4, for [ZeroDRAM]({github}).

{use}
## Memory and speed

Every token needs all weights of this model. So it is quick only with a limit of about 4 GB, or without one. With less it still works, about as fast as the disk reads the file for every token. If you have little memory, [Qwen3 30B](https://huggingface.co/{account}/Qwen3-30B-A3B-Instruct-2507-ZeroDRAM) is the better choice: it is larger, but a token needs only a small part of it.

8 threads of an Intel Xeon with 2.2 GHz write 8.7 tokens per second, an NVIDIA A100 77 (`--gpu`).

## How close to the original

*Divergence*: how far the predicted probabilities are from those of the original (0: equal), on texts the file was not made with. *Exam*: right answers to 979 questions of MMLU.

| | size | divergence | exam |
| --- | --- | --- | --- |
| original | 16.4 GB | 0 | 68.9% |
| **this file** | **3.6 GB** | **0.096** | **69.2%** |

The comparison with files for llama.cpp and all measurements: [docs/results.md]({github}/blob/main/docs/results.md#large-models).
''')
CARDS['Nemotron-Cascade-8B-ZeroDRAM'] = dict(
    name='Nemotron Cascade 8B', id='nemotron-cascade-8b', memory=5000, version='2.1', maker='NVIDIA', origin='nvidia/Nemotron-Cascade-8B',
    front=dict(licence='other\nlicense_name: nvidia-open-model-license\nlicense_link: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/', languages='en', tags='reasoning, chat, nvidia'),
    files=['nemotron-cascade-8b.zdram'],
    licence='Licensed by NVIDIA Corporation under the NVIDIA Open Model License. A copy is in `LICENSE.txt`, the notice in `NOTICE.txt`. The changes: weights rounded and fitted anew, in the file format of ZeroDRAM.',
    body='''# Nemotron Cascade 8B for ZeroDRAM

A model of NVIDIA with 8 billion weights that can **think before it answers, or answer at once**: mathematics, code, science. It runs in 5 GB of memory, on a normal computer without a graphics card. One file of 4.3 GB instead of 16.4, for [ZeroDRAM]({github}).

{use}
It answers at once unless you ask for thoughts, with `--think`, or with the button in the chat page.

## Memory and speed

Every token needs all weights of this model. So it is quick only with a limit of about 5 GB, or without one. With less it still works, about as fast as the disk reads the file for every token. If you have little memory, [Qwen3 30B](https://huggingface.co/{account}/Qwen3-30B-A3B-Instruct-2507-ZeroDRAM) is the better choice: it is larger, but a token needs only a small part of it.

8 threads of an Intel Xeon with 2.2 GHz write 7.8 tokens per second, an NVIDIA A100 75 (`--gpu`).

## How close to the original

*Divergence*: how far the predicted probabilities are from those of the original (0: equal), on texts the file was not made with. *Exam*: right answers to 979 questions of MMLU.

| | size | divergence | exam |
| --- | --- | --- | --- |
| original | 16.4 GB | 0 | 70.8% |
| **this file** | **4.3 GB** | **0.169** | **69.7%** |

This model loses more by compression than the others. The comparison with files for llama.cpp and all measurements: [docs/results.md]({github}/blob/main/docs/results.md#large-models).
''')
CARDS['DeepSeek-V4-Flash-0731-ZeroDRAM'] = dict(
    name='DeepSeek V4 Flash', id='deepseek-v4-flash', memory=24000, version='3.0', maker='DeepSeek', origin='deepseek-ai/DeepSeek-V4-Flash-0731',
    front=dict(licence='mit', languages='en, zh', tags='moe, ssd-offload, reasoning, chat'),
    files=['deepseek-v4-flash.zdram'],
    licence='Licence: MIT, like the original, see `LICENSE`.',
    body='''# DeepSeek V4 Flash for ZeroDRAM

A model with **284 billion weights that runs in 4 GB of memory**, slowly, without a graphics card. One file of 114 GB instead of 167, for [ZeroDRAM]({github}).

A token needs only 3% of the model, 258 of its 11,008 experts and what all tokens share. The rest stays on the disk. So the speed depends on the disk and on the memory you give it, and with little memory it takes patience. If you want quick answers on a small computer, take [Qwen3 30B](https://huggingface.co/{account}/Qwen3-30B-A3B-Instruct-2507-ZeroDRAM).

{use}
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

It stays closest in chats, programs, mathematics and thoughts (0.012 to 0.017), and loses most in languages other than English and in encyclopedic knowledge (0.18). All measurements: [docs/results.md]({github}/blob/main/docs/results.md#deepseek-v4-flash).
''')
CARDS['Qwen4-35B-A3B-ZeroDRAM'] = dict(
    name='Qwen4 35B', id='qwen4-35b', memory=8000, version='3.0', maker='Alibaba or the Qwen team', origin='Qwen/Qwen4-35B-A3B',
    front=dict(licence='apache-2.0', languages='en, zh, it, fr, de, es', tags='moe, ssd-offload, reasoning, chat'),
    files=['qwen4-35b.zdram'],
    licence='Licence: Apache-2.0, like the original, see `LICENSE`. Changes: weights rounded and fitted anew; the parts for pictures and for guessing several tokens are left out.',
    body='''# Qwen4 35B A3B for ZeroDRAM

A model with **35 billion weights on a normal computer, in 4 GB of memory, or in 2**, without a graphics card. One file of 17.8 GB instead of 114, for [ZeroDRAM]({github}).

A token needs only 8 of the 256 experts in each of the 40 layers, and a few rows of a table for the last two or three words. The rest stays on the SSD until it is needed. Three of four layers have a memory of fixed size instead of an attention, so long texts hardly make it slower.

{use}
It answers at once unless you ask for thoughts, with `--think`, or with the button in the chat page. This file reads **text only**: the part of the original that sees pictures is left out.

## Memory and speed

On a MacBook Air (M4, 16 GB, no fan), a server that stays open answers eight questions:

| limit | tokens per second | first token |
| --- | --- | --- |
| 8 GB | 25 to 31 | 0.4 to 0.9 s |
| 6 GB | 21 | 1.2 s |
| 4 GB | 15 | 1.5 s |
| 3 GB | 11 | 1.6 s |
| 2 GB | 5.5 | 1.7 s |
| 1 GB | 1.5 | 2.3 s |
| 4 GB, `--prefer 1` | 21 | 1.5 s |
| 3 GB, `--prefer 1` | 19 | 1.6 s |

`--prefer 1` takes experts that are in memory already if they fit nearly as well. It is the only one of these options that changes the answers a bit, and it is off unless you ask for it.

The memory limit changes the speed and never the answer. The file has to lie on a fast SSD inside of the computer.

## How close to the original

*Divergence*: how far the predicted probabilities are from those of the original (0: equal), on texts the file was not made with. *Exam*: right answers to 489 questions of MMLU, without thoughts.

| | size | divergence | loss | exam |
| --- | --- | --- | --- | --- |
| original | 114 GB | 0 | 2.063 | 77.7% |
| **this file** | **17.8 GB** | **0.213** | **2.083** | **76.9%** |

The divergence is larger than that of our other models, mostly in encyclopedic texts and in languages other than English (0.33 to 0.40), while the loss and the exam stay close to the original. If you want the closest copy, take [Qwen3 30B](https://huggingface.co/{account}/Qwen3-30B-A3B-Instruct-2507-ZeroDRAM) (0.054). All measurements: [docs/results.md]({github}/blob/main/docs/results.md#qwen4-35b).
''')
CARDS['SmolLM2-ZeroDRAM'] = dict(
    name='SmolLM2 360M', id='smollm2-360m', memory=10, version='1.0', maker='Hugging Face', origin='HuggingFaceTB/SmolLM2-360M-Instruct',
    front=dict(licence='apache-2.0', languages='en', tags='tiny, chat'),
    files=['compact-135m-fast.zdram', 'compact-135m.zdram', 'compact-360m-fast.zdram', 'compact-360m.zdram'],
    licence='Licence: Apache-2.0, like the originals, see `LICENSE`.',
    body='''# SmolLM2 for ZeroDRAM

Two very small chat models, with 135 and 360 million weights, for [ZeroDRAM]({github}). They run with **7 to 10 MB of memory**, or answer hundreds of tokens per second. Good for trying the program in a minute, and for very small devices. They speak simple English and are often wrong.

| file | size | for | memory | tokens per second |
| --- | --- | --- | --- | --- |
| `compact-360m-fast.zdram` | 235 MB | speed | 10 MB, and the file in the cache of the system | 351 |
| `compact-360m.zdram` | 191 MB | the least memory (`--memory 10`) | 7.9 MB in all | 22 |
| `compact-135m-fast.zdram` | 83 MB | speed | 7 MB, and the file in the cache of the system | 770 |
| `compact-135m.zdram` | 67 MB | the least memory (`--memory 10`) | 6.6 MB in all | 54 |

Measured on a MacBook Air (M4), with whole answers to eight questions. The two files of a model hold the same weights in different forms, and the answers are the same.

{use}
How close they are to the originals, compared with files for llama.cpp: [docs/results.md]({github}/blob/main/docs/results.md).
''')

CARDS['gpt-oss-20b-ZeroDRAM'] = dict(
    name='gpt-oss 20B', id='gpt-oss-20b', memory=8000, version='3.3', maker='OpenAI', origin='openai/gpt-oss-20b',
    front=dict(licence='apache-2.0', languages='en, it, de, fr, es', tags='moe, ssd-offload, reasoning, chat'),
    files=['gpt-oss-20b.zdram'],
    licence='Licence: Apache-2.0, like the original, see `LICENSE`. The original comes with a `USAGE_POLICY`, which is here too. Changes: all weights outside of the experts are rounded, and the file has another form.',
    body='''# gpt-oss 20B for ZeroDRAM

The open model of OpenAI with **21 billion weights in 8 GB of memory**, on a normal computer without a graphics card. One file of 11.5 GB instead of 13.8, for [ZeroDRAM]({github}).

It is strong in reasoning, mathematics and code, and hardly different from the original: its experts are kept bit by bit.

A token needs only 4 of the 32 experts in each of the 24 layers. ZeroDRAM reads them from the SSD when they are needed, foresees the next ones, and keeps those in memory that are used most.

{use}
It answers at once unless you ask for thoughts, with `--think`, or with the button in the chat page.

## Memory and speed

On a MacBook Air (M4, 16 GB, no fan), a server that stays open answers eight questions, with 8 seconds between them:

| limit | tokens per second | first token after |
| --- | --- | --- |
| 8 GB | 17 to 36, on average 31 | 0.8 s |
| 6 GB | 8 to 23, on average 13 | 1.5 s |
| 4 GB | about 6 | 1.8 s |

An expert has 13 MB, so this model is quick with 8 GB and slow with less. With little memory [Qwen3 30B](https://huggingface.co/{account}/Qwen3-30B-A3B-Instruct-2507-ZeroDRAM) and [Qwen4 35B](https://huggingface.co/{account}/Qwen4-35B-A3B-ZeroDRAM) are quicker. The limit changes the speed and never the answer. The file has to lie on a fast SSD inside of the computer.

## How close to the original

*Divergence*: how far the predicted probabilities are from those of the original (0: equal). 16 conversations that the file was not made with:

| | divergence | same most likely token | loss of the original | loss of this file |
| --- | --- | --- | --- | --- |
| the answers | 0.007 | 97.2% | 1.306 | 1.306 |
| what stands before them: marks, system message, question | 0.055 | 88.3% | 5.180 | 5.219 |

The difference comes from the inputs of every matrix, which ZeroDRAM rounds to 8 bits, and from the weights outside of the experts, which have 6 to 9 bits. This file was not tested with an exam. All measurements: [docs/results.md]({github}/blob/main/docs/results.md#gpt-oss-20b).
''')

sums = {}
for line in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sums.txt')):
    h, f = line.split()
    sums[f] = h
for repo, c in CARDS.items():
    if any(f not in sums for f in c['files']):
        print('no checksum yet:', repo)
        continue
    x = dict(github=GITHUB, account=ACCOUNT, name=c['name'], id=c['id'], memory=c['memory'])
    f = c['front']
    front = FRONT.format(licence=f['licence'], languages=f['languages'], tags=f['tags'], origin=c['origin'])
    if repo.startswith('SmolLM2'):
        front = front.replace('base_model: ' + c['origin'], 'base_model: [HuggingFaceTB/SmolLM2-135M-Instruct, HuggingFaceTB/SmolLM2-360M-Instruct]')
    foot = FOOT.replace('{github}/tree/main/large', '{github}/blob/main/docs/compression.md' if repo.startswith('SmolLM2') else '{github}/tree/main/large').format(origin=c['origin'], version=c['version'], maker=c['maker'], licence=c['licence'], plural='s' * (len(c['files']) > 1),
                       sums='\n'.join(f'{sums[f]}  {f}' for f in c['files']), github=GITHUB)
    if repo.startswith('SmolLM2'):
        foot = foot.replace('[HuggingFaceTB/SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)',
                            '[SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) and [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)'
                            ).replace('The file works', 'The files work').replace(', so answers differ from those of the original.', ', so answers differ from those of the originals.')
    if repo.startswith('gpt-oss'):
        old = f'These are **not the original weights**. The weights of [{c["origin"]}](https://huggingface.co/{c["origin"]}) were rounded and fitted anew by the [compressor of ZeroDRAM]({GITHUB}/tree/main/large), so answers differ from those of the original.'
        assert old in foot
        foot = foot.replace(old, f'This is **not the original file**. The experts of [{c["origin"]}](https://huggingface.co/{c["origin"]}) are kept bit by bit, all other weights were rounded by the [converter of ZeroDRAM]({GITHUB}/tree/main/large), so answers can differ from those of the original.')
    os.makedirs(repo, exist_ok=True)
    text = card(front, c['body'].format(use=USE.format(**x), **x) + '\n' + foot)
    assert '{' not in text, repo
    open(repo + '/README.md', 'w').write(text)
    print(repo, len(text))
