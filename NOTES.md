# Large models: state on 2026-12-23, 15:55

Engine: branch `large` (c5214f7). Files of kind 2 run on ARM, x86-64 (AVX2) and NVIDIA GPUs (`--gpu`, `--gpu-memory`) with the
same bits: equal digests on a T4 and on the CPU for three synthetic files, Qwen3-0.6B and the first two layers of
Qwen3-30B-A3B-Instruct-2507. 434 tokens of Qwen3-0.6B: 12.6 s on 2 vCPUs, .57 s on the T4 (other jobs were running).
`zerodram bench` on the T4 machine: first two layers of the 30B, prompt of 1,024 tokens 54.9 ms and next token 1.47 to 1.67 ms
on the GPU, 819.5 and 42.8 to 43.9 ms on 2 vCPUs. Qwen3-0.6B: next token at 1,024 7.26 ms on the GPU.
To change: without `--gpu-memory` the pool for Qwen3-0.6B took 14,990 MB, because it has room for eight of the longest
conversations. It should grow on demand.
`tests/test_gpu.py` uses an emulation when there is no GPU (26 s on the Mac). After the last change of test_full only the
other four tests were run, and not the rest of the suite.

Qwen3-0.6B, big.npz, 4 test rows of every source, loss of the original 1.9365. KL divergence from the original:

| weights | GB | KL |
|---|---|---|
| GGUF Q2_K | .29 | .6949 |
| GGUF Q3_K_M | .34 | .1993 |
| GGUF Q4_K_M | .39 | .0632 |
| ours, step 1e-4 | .281 | .4497, tuned (60 steps) .3825 |
| ours, step 3e-5, cache 5.25 bits | .468 | .0542 |
| the same, cache 6.5 bits | .468 | .0462 |
| the same, cache 8 bits | .468 | .0449 |
| the same, --exact (no 8-bit inputs, no compressed cache) | .468 | .0294 |

Ours holds the token table twice here (it is shared in this model), GGUF once: about .09 GB at 4.6 bits.

Next, in this order:
1. tune.py: experts in batches (sorted by their number of rows, 16 at a time, padded, torch.bmm). `codes` over the last
   dimension. Compare with the first test of m2 (KL .8406).
2. zlab.py stats: more rows with the forward pass only (last states kept) as texts for the tuning. Pack experts in the
   background.
3. The 30B on the G4 (96 GB; read its price first): get.py (61 GB), data.py with 4608 rows, stats 512 rows (105 GB of RAM),
   runs with 256 rows to choose --step, run with 2048 rows --half --cache 6.5, join in its own process, tune.py, check.py,
   GGUF files of the same model with the same evaluator.
4. Measurements with 8, 4, 2 and 1 GB on the Mac (needs an OK for the download of the file) and on the GPU.
5. docs/format.md for version 6, README, version 2.0, release. Remove the branch `lab`.
