# Results

Measured on December 23, 2026 on one computer: a MacBook Air (Mac16,12) with an Apple M4 (4 performance and 6 efficiency cores),
16 GB and no fan, macOS 27.3, on AC power and with nothing else running. The weight files are those of `tools/make.sh`. The raw
results with the ranges of all runs are in [results/raw](../results/raw), and `bench/tables.py` turns them into these tables.
Numbers are medians.

## Memory and speed

Every run is a new process of the program (`bench/program.py`, five rounds, all configurations in turns, four threads): it opens the
file, reads a prompt of 1,024 tokens and then writes single tokens. *Peak* is the largest memory of the process as macOS counts it,
including the code, the tokenizer and all buffers. *Afterwards* is what it still holds at the end, with the conversation.

| file | limit | threads | peak, MB | afterwards, MB | prompt of 1,024 tokens, ms | next token after 32, ms | after 1,024, ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| compact-135m (v1.0.0) | smallest | 4 | 9.1 | 5.5 | 299 (298 to 319) | 30.43 (30.31 to 31.98) | 34.34 (34.24 to 34.53) |
| compact-135m-fast (v1.0.0) | none | 4 | 18.5 | 11.1 | 135 (134 to 136) | 1.68 (1.67 to 1.71) | 2.06 (2.06 to 2.08) |
| exact-135m (v1.0.0) | smallest | 4 | 11.5 | 7.3 | 425 (419 to 426) | 41.90 (41.37 to 42.62) | 51.36 (50.79 to 59.15) |
| exact-135m-fast (v1.0.0) | none | 4 | 33.1 | 26.2 | 125 (124 to 125) | 1.82 (1.81 to 1.82) | 2.72 (2.71 to 2.73) |
| compact-360m (v1.0.0) | smallest | 4 | 11.6 | 6.5 | 772 (758 to 802) | 83.31 (83.15 to 84.44) | 92.52 (91.90 to 95.30) |
| compact-360m-fast (v1.0.0) | none | 4 | 29.5 | 18.1 | 351 (347 to 366) | 4.42 (4.41 to 4.46) | 5.09 (5.07 to 5.11) |
| exact-360m (v1.0.0) | smallest | 4 | 14.7 | 9.3 | 979 (974 to 1027) | 103.59 (102.39 to 104.51) | 119.84 (119.18 to 121.33) |
| exact-360m-fast (v1.0.0) | none | 4 | 54.1 | 44.3 | 325 (323 to 329) | 4.24 (4.23 to 4.27) | 5.89 (5.85 to 5.94) |

* "Smallest" is `--memory 1`: the program takes as much as it needs and not more. The weights then come from the disk in every pass,
  at 2.3 GB per second. The files were not in the cache of the system, which the measurement checks before every run.
* Without a limit the file is mapped. Its pages belong to the cache of the system and are not in these numbers: add the size of the file
  to see what the computer has in memory. The system takes them back when another program needs memory.

## Whole answers

Eight questions, answers of up to 150 tokens with the usual sampling (temperature 0.2), a new process for each answer
(`bench/answers.py`). Here the program can guess tokens ahead. All variants of a model wrote the same texts.

|  | limit | tokens per pass | tokens per second | peak, MB | read per 1,000 tokens, GB | processor cores per token, mJ |
| --- | --- | --- | --- | --- | --- | --- |
| compact-135m | smallest | 1.48 | 43.3 (40.0 to 70.5) | 8.3 | 47.2 | 101.7 |
| compact-135m-fast | none | 1.33 | 546 (528 to 663) | 6.6 | 0.1 | 36.0 |
| exact-135m | smallest | 1.49 | 32.9 (25.4 to 48.3) | 9.5 | 65.7 | 101.9 |
| exact-135m-fast | none | 1.42 | 595 (509 to 726) | 10.3 | 0.0 | 31.6 |
| compact-360m | smallest | 1.60 | 18.5 (13.0 to 41.0) | 9.4 | 124.7 | 241.0 |
| compact-360m-fast | none | 1.50 | 239 (190 to 432) | 9.7 | 0.2 | 76.7 |
| exact-360m | smallest | 1.47 | 12.6 (10.1 to 18.1) | 11.1 | 164.6 | 244.2 |
| exact-360m-fast | none | 1.40 | 256 (236 to 323) | 14.5 | 0.3 | 74.3 |

* `-fast` files are for use without a limit, the others for use with one.

## Quality of the compact files

How far the predictions are from those of the original model (`bench/quality.py`). *Divergence* is the Kullback–Leibler divergence
per token, in nats. *Loss* is how much worse the real next token is predicted, in nats. *Same best token* counts how often both prefer
the same token. ± is the standard error over the texts.

| text | file | MB | divergence from the original | loss above the original | same best token |
| --- | --- | --- | --- | --- | --- |
| books | exact-135m | 94.5 | 0.0663 ± 0.0008 | +0.0575 ± 0.0019 | 83.1% |
| books | compact-135m | 66.8 | 0.0485 ± 0.0012 | +0.0408 ± 0.0023 | 87.2% |
| books | exact-360m | 230.7 | 0.0191 ± 0.0003 | +0.0152 ± 0.0011 | 93.8% |
| books | compact-360m | 190.9 | 0.0302 ± 0.0009 | +0.0285 ± 0.0016 | 90.1% |
| languages | exact-135m | 94.5 | 0.1033 ± 0.0028 | +0.0847 ± 0.0042 | 79.8% |
| languages | compact-135m | 66.8 | 0.0929 ± 0.0052 | +0.0697 ± 0.0051 | 82.5% |
| languages | exact-360m | 230.7 | 0.0269 ± 0.0009 | +0.0179 ± 0.0017 | 91.9% |
| languages | compact-360m | 190.9 | 0.0609 ± 0.0036 | +0.0460 ± 0.0029 | 86.3% |
| chats | exact-135m | 94.5 | 0.0555 ± 0.0018 | +0.0662 ± 0.0025 | 88.6% |
| chats | compact-135m | 66.8 | 0.0527 ± 0.0019 | +0.0577 ± 0.0025 | 89.8% |
| chats | exact-360m | 230.7 | 0.0083 ± 0.0004 | +0.0084 ± 0.0008 | 95.8% |
| chats | compact-360m | 190.9 | 0.0303 ± 0.0012 | +0.0354 ± 0.0019 | 92.2% |

The texts were not used for the calibration: 48 parts of four books (Austen, Melville, Carroll, Chesterton), the Universal Declaration of
Human Rights in 13 languages, and 64 chats that the original model wrote.

* The reference for 135M is its public 8-bit GGUF file with floating point activations. It is the closest to the original that we had
  here. The reference for 360M is the INT8 export with floating point activations, so the numbers for 360M say what our compressor adds
  to the errors of that export.
* The compact 135M file is closer to the original than the INT8 export on all three kinds of text and by all three measures. The
  differences in divergence are 0.018 ± 0.001 on books, 0.010 ± 0.004 on languages and 0.003 ± 0.001 on chats.
* All chats start with the same system text. A beginning that several texts share counts only once. Otherwise the way the numbers
  happen to round in its 24 tokens would move the average of all chats, by up to 0.006 for the loss.
* This says nothing about whether the answers are true. A model of this size is often wrong, in every format.

## Exactness

What was checked for this version, beyond the tests of the repository:

* Exact files against version 0.9.7, which computes bit for bit like ONNX Runtime: 3,840 comparisons with the 135M and 360M files, both
  storages, all three sets of kernels and 1 to 6 threads. Prompts of 1 to 1,100 tokens with one scale for the whole prompt and with one
  per token, single tokens, the conversations, the best tokens and all 49,152 scores. No bit was different.
* Ten combinations of kernels, threads, limits and storages for each of the 135M files and the exact 360M file: the same bits every
  time, and the same as with version 0.9.9.
* All tests of the repository, also with the compiler's checks for wrong memory accesses, undefined behaviour and races between
  threads.
* All tests of the repository with a build that uses only the portable code paths, the ones for Linux, on macOS.

## What is missing

* Other computers. Linux on arm64 is supported by the code and its tests are part of the workflow in `.github`, but we could not run
  it. We only compiled and tested the portable code paths on macOS.
* Other programs. Nothing here was compared with llama.cpp, MLX or ONNX Runtime running on the same computer in the same way.
* The traffic of the memory and the energy of the disk. macOS gives no counters for them to normal programs.
* The compact 360M file from the original weights, and a real 1.7B model. The file of the shape of a 1.7B model was measured with
  version 0.9.9 only (`results/raw`).
