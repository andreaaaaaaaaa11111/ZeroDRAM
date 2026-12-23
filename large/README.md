# The compressor for large models

These programs make the weight file of a large model from the original weights: Qwen3-30B-A3B-Instruct-2507, 61 GB, becomes a file of
{{gb}} GB. [docs/large.md](../docs/large.md) explains the method. They also take smaller models of the Qwen3 family, with experts or without.

**You need** an NVIDIA GPU with 80 GB of memory for the 30B model (about 20 GB for models without experts below 2 billion parameters),
170 GB of memory, 250 GB of disk, `nvcc`, and Python with `torch`, `safetensors`, `transformers`, `pyarrow`, `huggingface_hub`
and `gguf` (only to compare). An A100 with 80 GB needs about {{hours}} hours for everything.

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
| `texts.py` | {{t_texts}} | 0 | samples and tests from public data sets |
| `statistics` | 16 min | 17 GB | how strongly the answers react to every output of every matrix |
| `run` | {{t_run}} | 59 GB | fits and rounds one layer after the other, and measures the result with the test texts |
| `tune.py` | {{t_tune}} | {{m_tune}} | trains scales and biases, the whole numbers stay |
| `join` | {{t_join}} | 0 | writes the file |
| `check.py` | {{t_check}} | 2 GB | the engine has to give what the GPU has computed |

`run` prints for every sixth layer the bits per weight so far (t, h: token tables, a: queries, keys and values, o: output of the
attention, r: router, m: first matrices of the experts, d: second ones; with * weighted by how often an expert is used), the squared
error of the states for the samples, for new texts and for exam questions, how many of the eight best experts are the same as in the
original, and how many are asked. At the end it compares the answers with those of the original.

`--step` is the main option: half of it makes the file about a bit per weight larger. `--share` is the limit below which an expert is
not asked. The other defaults are the values of the published file.

`compress.py compare model --data texts.npz --file qwen3-30b.zdram` lets the engine itself answer the test texts, and with `--gguf FILE`
it measures GGUF files. `--after 4` takes other texts than `run` does.
