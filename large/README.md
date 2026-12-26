# The compressor for large models

These programs make the weight file of a large model from the original weights: Qwen3-30B-A3B-Instruct-2507, 61 GB, becomes a file of
10.7 GB. [docs/large.md](../docs/large.md) explains the method. They also take other models with the layers of Qwen3, with experts or
without.

**You need** an NVIDIA GPU with 80 GB of memory for the 30B model (70 GB for models with 8 billion parameters, about 20 GB for those
below 2 billion), 170 GB of memory, 250 GB of disk, `nvcc`, and Python with `torch`, `safetensors`, `transformers`, `jinja2`, `pyarrow`,
`huggingface_hub` and `gguf` (only to compare). An A100 with 80 GB needs about 2.2 hours for everything.

```bash
../build.sh && export PYTHONPATH=../python
hf download Qwen/Qwen3-30B-A3B-Instruct-2507 --local-dir model
python texts.py model texts.npz
python compress.py statistics model --data texts.npz --statistics statistics.pt --rows 384 --fast
python compress.py run model --data texts.npz --statistics statistics.pt --parts parts --tune tune --keep first.pt --fast
python tune.py tune model --out tuned.pt --keep last.pt
python compress.py join model --parts parts --tuned tuned.pt --out qwen3-30b.zdram \
    --name Qwen3-30B-A3B-Instruct-2507 --license Apache-2.0 --origin https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507
python check.py qwen3-30b.zdram last.pt model
```

| step | time | GPU memory | what it does |
| --- | --- | --- | --- |
| `texts.py` | 8 min | 0 | samples and tests from public data sets |
| `statistics` | 16 min | 17 GB | how strongly the answers react to every output of every matrix |
| `run` | 30 min | 59 GB | fits and rounds one layer after the other, and measures the result with the test texts |
| `tune.py` | 68 min | 56 GB | trains scales and biases, the whole numbers stay |
| `join` | 74 s | 0 | writes the file |
| `check.py` | 136 s | 2 GB | the engine has to give what the GPU has computed |

`run` prints for every sixth layer the bits per weight so far (t, h: token tables, a: queries, keys and values, o: output of the
attention, r: router, m: first matrices of the experts, d: second ones; with * weighted by how often an expert is used), the squared
error of the states for the samples, for new texts and for exam questions, how many of the eight best experts are the same as in the
original, and how many are asked. At the end it compares the answers with those of the original.

`--step` is the main option: half of it makes the file about a bit per weight larger. `--share` is the limit below which an expert is
not asked. The other defaults are the values of the published file.

**Models without experts** take fewer samples and no `tune.py`. The two that think before they answer also need samples of thoughts,
in their own chat format. For DeepSeek-R1-0528-Qwen3-8B, about 45 minutes in all:

```bash
hf download deepseek-ai/DeepSeek-R1-0528-Qwen3-8B --local-dir model
python texts.py FOLDER_WITH_THE_TOKENIZER_OF_QWEN3 qwen.npz
python thoughts.py qwen.npz model texts.npz
python compress.py statistics model --data texts.npz --statistics statistics.pt --rows 256 --fast
python compress.py run model --data texts.npz --statistics statistics.pt --rows 1024 --step 1.35e-5 --table 1.1e-5 --parts parts --fast
python compress.py join model --parts parts --out deepseek-r1-8b.zdram \
    --name DeepSeek-R1-0528-Qwen3-8B --license MIT --origin https://huggingface.co/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B
```

For Nemotron-Cascade-8B the commands are the same, with its name. The chat format comes from the template of the model. `join` stops
if the engine could not write it: it knows the system prompt, the frames of questions and answers, and thoughts.

**DeepSeek-V4-Flash** has a program of its own. We used an A100 with 80 GB, 167 GB of main memory and 400 GB of disk. After the statistics it
needs 1.8 hours:

```bash
hf download deepseek-ai/DeepSeek-V4-Flash-0731 --local-dir model
python thoughts.py qwen.npz model texts.npz
python deepseek.py statistics model --data texts.npz --statistics statistics.pt --rows 64
python deepseek.py run model --data texts.npz --statistics statistics.pt --rows 1024 --step 1e-6 --dense 3 --parts parts --keep last.pt
python deepseek.py join model --parts parts --out deepseek-v4-flash.zdram \
    --name DeepSeek-V4-Flash-0731 --license MIT --origin https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731
```

`python deepseek.py compare model --keep last.pt --file deepseek-v4-flash.zdram` lets the engine answer the test texts.

**Qwen4-35B-A3B** has one, too. Three of four layers of this model are recurrences, the others choose with an index what they look at, and
a table with 20 billion numbers belongs to it that is looked up with the last two or three tokens. We used an L4 with 24 GB, 53 GB of main
memory and 236 GB of disk. After the statistics it needs 1.8 hours, and in the same time
the CPU makes the table:

```bash
hf download Qwen/Qwen4-35B-A3B --local-dir model
python qwen4.py texts model --data qwen.npz --old qwen3 --out texts.npz        # qwen3: the folder of the model that the texts were made for
python qwen4.py statistics model --data texts.npz --statistics statistics.pt --rows 64
python qwen4.py run model --data texts.npz --statistics statistics.pt --rows 896 --exam 49 --step 7e-6 --dense 1.5 --table 1.6e-5 --group 16 \
    --book book.npy --parts parts --keep last.pt
python qwen4.py grams model --book book.npy --parts parts
python qwen4.py join model --parts parts --out qwen4-35b.zdram --name Qwen4-35B-A3B --origin https://huggingface.co/Qwen/Qwen4-35B-A3B
python qwen4.py compare model --keep last.pt --file qwen4-35b.zdram
```

**gpt-oss-20b and gpt-oss-120b** need no GPU, only numpy, some thousand tokens of samples and a few minutes. The larger one has not been tried. Their experts
have 4 bits in the original already and are taken over bit by bit. Only the attention and the token tables are rounded, with 16 bits in the original and 6 to 9 here:

```bash
hf download openai/gpt-oss-20b --local-dir model --include '*.json' --include 'model-*.safetensors'
python gptoss.py measure model inputs.npz samples.npz          # arrays of tokens, some thousand: what the matrices get
python gptoss.py make model gpt-oss-20b.zdram inputs.npz
python gptoss.py check model gpt-oss-20b.zdram texts.npz        # arrays of tokens: its answers and those of the original
```

`compress.py compare model --data texts.npz --file qwen3-30b.zdram` lets the engine itself answer the test texts, and with `--gguf FILE`
it measures GGUF files. `--after 4` takes other texts than `run` does.
