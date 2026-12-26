# Results

Measured on December 23, 2026 on one computer: a MacBook Air (Mac16,12) with an Apple M4 (4 performance and 6 efficiency cores),
16 GB and no fan, macOS 27.3, on AC power and with nothing else running. The weight files are those of `tools/make.sh`. The raw
results with the ranges of all runs are in [results/raw](../results/raw), and `bench/tables.py` turns them into these tables.
Numbers are medians, with the lowest and the highest value in parentheses.

## Whole answers

Eight questions, answers of up to 150 tokens with the usual sampling (temperature 0.2), a new process for each answer
(`bench/answers.py`). All variants of a table wrote the same texts. *Peak* is the largest memory of the process as macOS counts it,
including the code, the tokenizer and all buffers, for the worst of the eight answers.

|  | limit | tokens per pass | tokens per second | peak, MB | read per 1,000 tokens, GB | processor cores per token, mJ |
| --- | --- | --- | --- | --- | --- | --- |
| compact-135m | smallest | 1.81 | 54.0 (23.9 to 71.0) | 6.6 | 38.6 | 95.1 |
| compact-135m without the table | smallest | 1.18 | 34.6 (30.1 to 48.9) | 6.5 | 58.7 | 108.3 |
| compact-135m | 20 MB | 1.83 | 59.9 (52.3 to 90.4) | 12.8 | 35.7 | 92.9 |
| compact-135m | 30 MB | 1.82 | 77.3 (55.7 to 99.4) | 22.7 | 30.5 | 91.3 |
| compact-135m | 50 MB | 1.83 | 115 (92 to 158) | 42.7 | 19.4 | 87.9 |
| compact-135m-fast | none | 1.39 | 770 (701 to 827) | 6.9 | 0.0 | 27.7 |
| exact-135m | smallest | 1.66 | 38.0 (27.6 to 43.2) | 9.0 | 59.0 | 101.5 |
| exact-135m-fast | none | 1.39 | 703 (606 to 845) | 10.6 | 0.0 | 26.7 |
| compact-360m | smallest | 1.87 | 21.6 (13.8 to 40.7) | 7.9 | 106.9 | 228.8 |
| compact-360m without the table | smallest | 1.28 | 12.2 (9.9 to 37.8) | 7.9 | 155.6 | 253.6 |
| compact-360m with the draft model compact-135m | smallest | 2.16 | 18.2 (12.7 to 36.9) | 12.9 | 115.4 | 236.0 |
| compact-360m-fast | none | 1.50 | 351 (288 to 684) | 9.7 | 0.0 | 60.8 |
| exact-360m | smallest | 1.60 | 14.1 (12.0 to 23.0) | 10.8 | 150.9 | 248.1 |
| exact-360m-fast | none | 1.38 | 338 (294 to 399) | 14.4 | 0.0 | 58.5 |

* "Smallest" is `--memory 1`: the program takes as much as it needs and not more. The weights then come from the disk in every pass, at
  2.3 GB per second. The files were not in the cache of the system, which the measurement checks before every run.
* The disk decides the speed with a limit, and it varies: it read copies of the same files at 3.3 GB per second when they had just
  been written. A pass then takes about a quarter less time.
* Without a limit the file is mapped. Its pages belong to the cache of the system and are not in these numbers: add the size of the file
  to see what the computer has in memory. The system takes them back when another program needs memory.
* The energy is what macOS counts for the processor cores of the process. The disk, the memory chips and other units are not in it.
* The draft model saves passes of the large model, but it is not faster here: both share the limit, and the draft model reads its own
  weights for every token that it writes. It is meant for models that are much larger than their draft.

## One prompt, one token

Every run is a new process (`bench/program.py`, five rounds, all configurations in turns, the number of threads that the program
chooses): it opens the file, reads a prompt of 1,024 tokens and then writes single tokens, without guessing. *Afterwards* is the
memory that it still holds at the end, with the conversation.

| file | limit | threads | peak, MB | afterwards, MB | prompt of 1,024 tokens, ms | next token after 32, ms | after 1,024, ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| compact-135m (v1.1.0) | smallest | 4 | 9.1 | 5.5 | 289 (285 to 309) | 30.21 (30.09 to 31.22) | 34.30 (33.90 to 86.76) |
| compact-135m-fast (v1.1.0) | none | 8 | 26.9 | 11.8 | 101 (101 to 102) | 1.38 (1.34 to 1.40) | 1.78 (1.73 to 1.90) |
| exact-135m (v1.1.0) | smallest | 4 | 11.5 | 7.5 | 443 (428 to 460) | 41.17 (40.90 to 41.80) | 50.55 (50.23 to 57.24) |
| exact-135m-fast (v1.1.0) | none | 8 | 42.3 | 27.0 | 100 (98 to 101) | 1.57 (1.54 to 1.58) | 2.27 (2.23 to 2.49) |
| compact-360m (v1.1.0) | smallest | 4 | 11.6 | 6.4 | 768 (745 to 800) | 83.65 (83.09 to 90.11) | 93.08 (92.26 to 98.90) |
| compact-360m-fast (v1.1.0) | none | 8 | 42.6 | 18.7 | 234 (232 to 234) | 3.26 (3.24 to 3.35) | 3.84 (3.80 to 3.94) |
| exact-360m (v1.1.0) | smallest | 4 | 14.6 | 9.3 | 1002 (973 to 1088) | 103.87 (102.40 to 189.23) | 118.47 (117.57 to 125.86) |
| exact-360m-fast (v1.1.0) | none | 8 | 67.0 | 44.9 | 226 (225 to 233) | 3.38 (3.33 to 3.47) | 4.71 (4.68 to 4.81) |

Version 2.2 against 2.1 in turns, three rounds, the next token after 32 in ms ([small-v2.2.0.jsonl](../results/raw/small-v2.2.0.jsonl)):

| file | 1 thread | 4 threads | 8 threads |
| --- | --- | --- | --- |
| compact-135m-fast | 4.87 to 3.85 | 1.87 to 1.77 | 1.34 to 1.28 |
| compact-360m-fast | 12.78 to 10.00 | 4.28 to 3.93 | 3.25 to 2.91 |
| exact-135m-fast | 2.41 to 2.41 | 1.75 to 1.74 | 1.47 to 1.47 |

Fewer threads need less memory, and more memory for weights gives more speed. With the small compact 135M file:

| file | limit | threads | peak, MB | afterwards, MB | prompt of 1,024 tokens, ms | next token after 32, ms | after 1,024, ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| compact-135m (v1.1.0) | smallest | 1 | 6.8 | 5.0 | 600 (597 to 600) | 32.15 (32.01 to 32.92) | 35.90 (35.28 to 38.96) |
| compact-135m (v1.1.0) | smallest | 2 | 7.6 | 5.2 | 357 (352 to 361) | 30.30 (30.27 to 84.70) | 34.36 (34.10 to 34.41) |
| compact-135m (v1.1.0) | 20 MB | 4 | 16.9 | 11.7 | 193 (189 to 199) | 27.58 (27.46 to 27.75) | 30.76 (30.25 to 30.95) |
| compact-135m (v1.1.0) | 30 MB | 4 | 26.9 | 21.7 | 185 (184 to 187) | 23.37 (23.24 to 23.43) | 26.39 (26.16 to 28.14) |
| compact-135m (v1.1.0) | 50 MB | 4 | 46.9 | 41.7 | 173 (172 to 175) | 15.73 (15.65 to 16.33) | 18.87 (18.62 to 20.07) |

And without a limit, by the number of threads:

| file | limit | threads | peak, MB | afterwards, MB | prompt of 1,024 tokens, ms | next token after 32, ms | after 1,024, ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| compact-135m-fast (v1.1.0) | none | 1 | 21.1 | 10.8 | 340 (338 to 341) | 4.86 (4.78 to 4.86) | 5.63 (5.51 to 5.65) |
| compact-135m-fast (v1.1.0) | none | 2 | 22.1 | 11.0 | 177 (177 to 180) | 2.74 (2.73 to 2.75) | 3.29 (3.28 to 3.29) |
| compact-135m-fast (v1.1.0) | none | 4 | 23.7 | 11.3 | 132 (122 to 142) | 2.09 (2.07 to 2.13) | 2.61 (2.25 to 2.66) |
| compact-135m-fast (v1.1.0) | none | 6 | 25.3 | 11.5 | 107 (106 to 110) | 1.47 (1.45 to 1.49) | 1.88 (1.83 to 1.98) |
| compact-135m-fast (v1.1.0) | none | 8 | 26.9 | 11.8 | 99 (99 to 100) | 1.34 (1.31 to 1.35) | 1.70 (1.69 to 1.77) |
| compact-135m-fast (v1.1.0) | none | 10 | 28.4 | 12.0 | 99 (98 to 99) | 1.17 (1.16 to 1.17) | 1.53 (1.53 to 1.54) |

Without a limit the program takes eight threads on this computer and leaves two cores to other programs. With a limit it takes four,
because then the disk decides. The single tokens of these tables follow directly after the prompt. For about 0.2 s macOS then still
spreads the threads that have used the matrix unit over fast and slow cores, which makes a few threads slower than they are later.

## Several conversations

One pass over the weights with one token for each conversation (`bench/engine.py`), 128 tokens in each:

| file | limit | threads |  | ms |
| --- | --- | --- | --- | --- |
| compact-135m-fast | none | automatic | one token for each of 2 sessions | 1.55 (1.46 to 1.99) |
| compact-135m-fast | none | automatic | one token for each of 4 sessions | 2.04 (1.90 to 2.33) |
| compact-135m-fast | none | automatic | one token for each of 8 sessions | 3.00 (2.83 to 3.29) |
| compact-135m-fast | none | automatic | one token for each of 16 sessions | 4.84 (4.64 to 5.22) |
| compact-135m-fast | none | automatic | one token for each of 32 sessions | 7.00 (6.68 to 7.71) |
| exact-135m-fast | none | automatic | one token for each of 2 sessions | 2.15 (1.92 to 2.33) |
| exact-135m-fast | none | automatic | one token for each of 4 sessions | 2.15 (2.04 to 2.40) |
| exact-135m-fast | none | automatic | one token for each of 8 sessions | 3.35 (3.24 to 3.67) |
| exact-135m-fast | none | automatic | one token for each of 16 sessions | 5.30 (5.04 to 5.62) |
| exact-135m-fast | none | automatic | one token for each of 32 sessions | 9.44 (9.13 to 9.81) |

## Compared with llama.cpp

The same tokens in `llama-server` of llama.cpp (`bench/llama.py`), build 10434 from Ollama 0.32.14: a prompt of 1,024 tokens and
single tokens after it, with a new process for every run. The models are the public Q8_0 file and files that llama.cpp made from
it.

| file | limit | options | peak, MB | afterwards, MB | prompt of 1,024 tokens, ms | next token after 32, ms | after 1,024, ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q8_0 | none | -ngl 0 -t 4 -c 2048 -np 1 | 284.4 | 248.9 | 1334 (1307 to 1337) | 2.48 (2.46 to 2.48) | 4.09 (4.05 to 4.23) |
| Q4_K_M | none | -ngl 0 -t 4 -c 2048 -np 1 | 197.4 | 161.5 | 1229 (1208 to 1283) | 2.25 (2.24 to 2.27) | 3.81 (3.81 to 3.83) |
| Q4_0 | none | -ngl 0 -t 4 -c 2048 -np 1 | 231.2 | 195.7 | 1113 (1110 to 1127) | 1.76 (1.75 to 1.77) | 3.31 (3.29 to 3.34) |
| Q4_0 small buffers | none | -ngl 0 -t 4 -c 2048 -np 1 --cache-ram 0 -ub 64 -b 64 -ctk q8_0 -ctv q8_0 --no-warmup | 194.2 | 158.4 | 964 (962 to 970) | 1.80 (1.79 to 1.86) | 3.75 (3.74 to 3.77) |
| Q8_0 GPU | none | -ngl 99 -c 2048 -np 1 | 135.3 | 135.3 | 151 (149 to 164) | 4.86 (4.68 to 6.21) | 3.64 (3.61 to 3.65) |
| Q8_0 8 threads | none | -ngl 0 -t 8 -c 2048 -np 1 | 284.6 | 265.6 | 981 (981 to 981) | 2.38 (2.32 to 2.40) | 4.71 (4.56 to 4.71) |
| Q4_0 8 threads | none | -ngl 0 -t 8 -c 2048 -np 1 | 232.0 | 212.9 | 871 (868 to 880) | 1.89 (1.75 to 1.94) | 4.23 (4.21 to 4.40) |
| Q4_K_M 8 threads | none | -ngl 0 -t 8 -c 2048 -np 1 | 197.5 | 178.1 | 1268 (1252 to 1274) | 2.31 (2.29 to 2.36) | 4.50 (4.46 to 4.53) |

* The pages of the mapped weight file are not in these numbers, the same as for ZeroDRAM without a limit. On the processor llama.cpp
  also makes its own copy of the weights in another order, which is.
* Eight threads instead of four make llama.cpp faster for the prompt with two of the three files, and slower for single tokens in a
  long conversation with all of them. ZeroDRAM takes eight, and its times with four are in the table above.
* Prompts depend on the build. An older one (b5046) that uses Apple's Accelerate library for them, measured with its own `llama-bench`
  and four threads: 469 ms for the prompt and 2.5 ms for a token with Q8_0 and 508 ms for the prompt and 1.9 ms for a token with Q4_0.
* llama.cpp runs far more models on far more computers. This says how the two do with one small model on one computer.

## Quality of the compact files

How far the predictions are from those of the original model (`bench/quality.py`). *Divergence* is the Kullback–Leibler divergence
per token, in nats. *Loss* is how much worse the real next token is predicted, in nats. *Same best token* counts how often both prefer
the same token. ± is the standard error over the texts.

| text | file | MB | divergence from the original | loss above the original | same best token |
| --- | --- | --- | --- | --- | --- |
| books | exact-135m | 94.6 | 0.0663 ± 0.0008 | +0.0575 ± 0.0019 | 83.1% |
| books | compact-135m | 66.8 | 0.0485 ± 0.0012 | +0.0408 ± 0.0023 | 87.2% |
| books | llama.cpp Q8_0 | 144.8 | 0.0000 ± 0.0000 | +0.0000 ± 0.0000 | 99.9% |
| books | llama.cpp Q6_K | 138.4 | 0.0039 ± 0.0001 | +0.0038 ± 0.0006 | 95.9% |
| books | llama.cpp Q5_K_M | 112.1 | 0.0312 ± 0.0004 | +0.0283 ± 0.0012 | 88.6% |
| books | llama.cpp Q4_K_M | 105.5 | 0.0541 ± 0.0009 | +0.0406 ± 0.0018 | 85.6% |
| books | llama.cpp IQ4_XS | 91.3 | 0.1527 ± 0.0019 | +0.1269 ± 0.0029 | 76.4% |
| books | llama.cpp Q4_0 | 91.7 | 0.2293 ± 0.0029 | +0.2033 ± 0.0046 | 72.3% |
| books | llama.cpp Q3_K_M | 93.5 | 0.1439 ± 0.0015 | +0.1245 ± 0.0027 | 77.0% |
| books | llama.cpp Q2_K | 88.2 | 0.2828 ± 0.0046 | +0.2473 ± 0.0054 | 68.4% |
| books | exact-360m | 230.7 | 0.0191 ± 0.0003 | +0.0152 ± 0.0011 | 93.8% |
| books | compact-360m | 190.9 | 0.0301 ± 0.0009 | +0.0287 ± 0.0016 | 90.1% |
| languages | exact-135m | 94.6 | 0.1033 ± 0.0028 | +0.0847 ± 0.0042 | 79.8% |
| languages | compact-135m | 66.8 | 0.0930 ± 0.0052 | +0.0686 ± 0.0049 | 82.5% |
| languages | llama.cpp Q8_0 | 144.8 | 0.0000 ± 0.0000 | +0.0000 ± 0.0000 | 99.9% |
| languages | llama.cpp Q6_K | 138.4 | 0.0079 ± 0.0003 | +0.0064 ± 0.0010 | 93.9% |
| languages | llama.cpp Q5_K_M | 112.1 | 0.0497 ± 0.0016 | +0.0419 ± 0.0030 | 86.1% |
| languages | llama.cpp Q4_K_M | 105.5 | 0.0746 ± 0.0021 | +0.0547 ± 0.0036 | 82.8% |
| languages | llama.cpp IQ4_XS | 91.3 | 0.2407 ± 0.0080 | +0.1972 ± 0.0081 | 71.1% |
| languages | llama.cpp Q4_0 | 91.7 | 0.3559 ± 0.0096 | +0.3107 ± 0.0088 | 65.1% |
| languages | llama.cpp Q3_K_M | 93.5 | 0.2307 ± 0.0075 | +0.1993 ± 0.0068 | 71.0% |
| languages | llama.cpp Q2_K | 88.2 | 0.4626 ± 0.0145 | +0.3723 ± 0.0126 | 60.5% |
| languages | exact-360m | 230.7 | 0.0269 ± 0.0009 | +0.0179 ± 0.0017 | 91.9% |
| languages | compact-360m | 190.9 | 0.0610 ± 0.0035 | +0.0459 ± 0.0030 | 86.2% |
| chats | exact-135m | 94.6 | 0.0555 ± 0.0018 | +0.0662 ± 0.0025 | 88.6% |
| chats | compact-135m | 66.8 | 0.0525 ± 0.0019 | +0.0568 ± 0.0026 | 89.5% |
| chats | llama.cpp Q8_0 | 144.8 | 0.0000 ± 0.0000 | +0.0000 ± 0.0000 | 100.0% |
| chats | llama.cpp Q6_K | 138.4 | 0.0039 ± 0.0001 | +0.0044 ± 0.0006 | 96.9% |
| chats | llama.cpp Q5_K_M | 112.1 | 0.0308 ± 0.0008 | +0.0309 ± 0.0017 | 91.6% |
| chats | llama.cpp Q4_K_M | 105.5 | 0.0508 ± 0.0014 | +0.0630 ± 0.0028 | 89.3% |
| chats | llama.cpp IQ4_XS | 91.3 | 0.1486 ± 0.0040 | +0.1530 ± 0.0053 | 82.5% |
| chats | llama.cpp Q4_0 | 91.7 | 0.2093 ± 0.0065 | +0.2249 ± 0.0072 | 79.3% |
| chats | llama.cpp Q3_K_M | 93.5 | 0.1354 ± 0.0034 | +0.1394 ± 0.0054 | 83.0% |
| chats | llama.cpp Q2_K | 88.2 | 0.2664 ± 0.0079 | +0.3105 ± 0.0102 | 76.7% |
| chats | exact-360m | 230.7 | 0.0083 ± 0.0004 | +0.0084 ± 0.0008 | 95.8% |
| chats | compact-360m | 190.9 | 0.0304 ± 0.0012 | +0.0361 ± 0.0020 | 92.4% |

The texts were not used for the calibration: 48 parts of four books (Austen, Melville, Carroll, Chesterton), the Universal Declaration of
Human Rights in 13 languages, and 64 chats that the original model wrote.

* The reference for 135M is its public 8-bit GGUF file with floating point activations. It is the closest to the original that we had
  here. llama.cpp gives the same predictions for this file: its row Q8_0 is a check of the whole measurement.
* The other GGUF types were made by llama.cpp from that file, with its usual settings and without an importance matrix, and
  evaluated by llama.cpp itself (`bench/gguf.py`). Its K types need rows of 256 numbers, which this small model does not have, so
  llama.cpp takes a larger type for most of its matrices. For larger models its files are smaller in proportion.
* The reference for 360M is the INT8 export with floating point activations, so the numbers for 360M say what our compressor adds
  to the errors of that export.
* The compact 135M file is closer to the original than the INT8 export on all three kinds of text and by all three measures. The
  differences in divergence are 0.018 ± 0.001 on books, 0.010 ± 0.004 on languages and 0.003 ± 0.001 on chats.
* All chats start with the same system text. A beginning that several texts share counts only once. Otherwise the way the numbers
  happen to round in its 24 tokens would move the average of all chats, by up to 0.006 for the loss.
* This says nothing about whether the answers are true. A model of this size is often wrong, in every format.

## Compared with earlier versions

The same Python process with either library: memory beyond the interpreter, a prompt of 1,024 tokens, and the median time for a
token with its selection. Version 0.9.7 mapped nothing and had no limit. Exact files choose the same tokens in both.

| version | file | size, MB | threads | peak, MB | afterwards, MB | prompt, ms | token, ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.9.7 | INT8 135M | 138.3 | 4 | 66.1 | 66.1 | 134 (127 to 141) | 3.70 (3.64 to 3.73) |
| 1.1.0 | exact-135m-fast | 111.7 | 4 | 35.5 | 23.7 | 134 (125 to 139) | 2.93 (2.77 to 3.00) |
| 1.1.0 | exact-135m-fast | 111.7 | automatic | 39.3 | 24.2 | 107 (106 to 109) | 2.25 (2.24 to 2.35) |
| 1.1.0 | compact-135m-fast | 83.1 | automatic | 25.1 | 10.0 | 104 (104 to 104) | 1.76 (1.75 to 1.77) |
| 0.9.7 | INT8 360M | 366.2 | 4 | 114.2 | 114.2 | 314 (314 to 317) | 7.69 (7.59 to 7.76) |
| 1.1.0 | exact-360m-fast | 275.1 | 4 | 58.6 | 40.5 | 327 (322 to 330) | 5.82 (5.79 to 5.86) |
| 1.1.0 | exact-360m-fast | 275.1 | automatic | 62.9 | 41.2 | 242 (241 to 244) | 4.68 (4.67 to 4.70) |
| 1.1.0 | compact-360m-fast | 234.9 | automatic | 40.8 | 16.9 | 240 (239 to 244) | 3.92 (3.89 to 4.01) |

## A model with 1.7 billion parameters

`bench/shape.py` makes a file with the shape of SmolLM2-1.7B out of weights that mean nothing (861 MB). It shows how memory and
time grow, not whether the model would work.

| file | limit | threads | peak, MB | afterwards, MB | prompt of 1,024 tokens, ms | next token after 32, ms | after 1,024, ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| shape-1.7b (v1.1.0) | smallest | 4 | 24.1 | 13.2 | 3296 (3290 to 3337) | 381.99 (380.15 to 387.76) | 407.16 (405.98 to 411.31) |
| shape-1.7b (v1.1.0) | 500 MB | 4 | 491.3 | 473.3 | 1392 (1391 to 1406) | 201.49 (200.33 to 202.33) | 222.03 (220.73 to 223.83) |

## Large models

Qwen3-30B-A3B-Instruct-2507 by Alibaba: 30.5 billion parameters, 48 layers with 128 experts each, of which a token asks 8. The original
file has 61 GB. [large.md](large.md) explains how the engine and the compressor treat it. The raw results are in
[large-mac-v2.0.0.jsonl](../results/raw/large-mac-v2.0.0.jsonl) and [large-colab-v2.0.0.txt](../results/raw/large-colab-v2.0.0.txt). To
repeat them: `bench/answers.py`, `zerodram bench` and [large/](../large/README.md).

### Quality

The original and every file read the same texts, and their predictions are compared at every token:

| file | size | divergence | loss | same best token | exam |
| --- | --- | --- | --- | --- | --- |
| original | 61.1 GB | 0 | 1.4667 | 100% | 78.8% |
| Q4_K_M | 18.6 GB | 0.0138 | 1.4797 | 95.6% | 78.5% |
| UD-Q3_K_XL | 13.8 GB | 0.0346 | 1.4868 | 93.0% | 78.5% |
| **ZeroDRAM** | 10.7 GB | 0.0549 | 1.4657 | 91.4% | 77.5% |
| UD-IQ2_M | 10.8 GB | 0.0718 | 1.5139 | 90.1% | 76.3% |
| UD-Q2_K_XL | 11.8 GB | 0.0732 | 1.5086 | 89.8% | 76.7% |

* *Divergence* is the Kullback–Leibler divergence from the original per token, in nats, over 24 texts of 1,024 tokens, four of each kind:
  chats, questions and answers in many languages, programs, mathematics, web pages, encyclopedia in languages other than English. *Loss* is
  how well the real next token is predicted, less is better. *Same best token* counts how often both prefer the same one.
* *Exam*: 979 questions of MMLU with four possible answers, in 96 rows. Each row holds about ten questions with their
  answers, so that all but the first one come with examples. An answer counts if the right letter is the most likely one. By chance
  one would get 25%. The standard error of such a share is 1.3 points, but all files answer the same questions, so differences between
  files are more certain than that.
* The files for llama.cpp are those that Unsloth publishes, made with an importance matrix. They were decoded with the `gguf` package and
  evaluated by the same program as the original, with floating point activations. In llama.cpp itself they can be a little better or worse.
  Ours is what the engine itself answers with the finished file, with all its roundings.
* None of these texts were among the sample texts of our compressor, and neither was any question of MMLU. The 24 texts were not used
  for any decision either: other texts of the same kinds served for that. The exam did help to choose between versions of our file. The
  training parts of other exams were among the samples: ARC, SciQ, MedMCQA, RACE and OpenBookQA, a ninth of them. They teach no answers,
  because only the rounding errors are fitted to them, but a compressor without such samples does worse in this column.

By kind of text, divergence:

| file | chats | many languages | programs | mathematics | web | encyclopedia | exam |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M | 0.017 | 0.017 | 0.010 | 0.009 | 0.010 | 0.019 | 0.019 |
| UD-Q3_K_XL | 0.036 | 0.052 | 0.021 | 0.019 | 0.026 | 0.053 | 0.043 |
| ZeroDRAM | 0.061 | 0.065 | 0.028 | 0.037 | 0.042 | 0.096 | 0.082 |
| UD-IQ2_M | 0.077 | 0.103 | 0.040 | 0.043 | 0.054 | 0.113 | 0.095 |
| UD-Q2_K_XL | 0.084 | 0.115 | 0.036 | 0.039 | 0.052 | 0.113 | 0.087 |

The numbers of ZeroDRAM come from the engine with the finished file. The simulation on the GPU, which the compressor works with,
agrees with it: at 8,192 places of these texts the divergence is 0.055 for the simulation and 0.053 for the engine.

This is the file of version 2.0, with which all speeds below were measured. The compressor of 2.1 keeps small scales more exactly. The same
file written again has a divergence of 0.0539, a loss of 1.4707, 91.4% with the same best token, and 77.9% in the exam
([large-30b-scales-v2.1.0.txt](../results/raw/large-30b-scales-v2.1.0.txt)). It has the same size and structure, and it is the one that can be
downloaded.

### Speed and memory

MacBook Air with an M4 and 16 GB, 8 threads chosen by the program, 4 with a small limit. A server that stays open answers the same eight questions
as for the small models, one after the other, with up to 150 tokens each. The rows of a run wrote the same texts: `bench/open.py` compares them
and stops if they differ. Just before, the disk read this file at 1.7 to 1.8 GB per second. 3.0 and 2.1 in turns on one evening, raw results in
[large-open-v3.0.0.jsonl](../results/raw/large-open-v3.0.0.jsonl) and, for 2.0 and the last row of 2.1,
[large-open-v2.1.0.jsonl](../results/raw/large-open-v2.1.0.jsonl):

| version | limit | tokens per second | first token, s | memory | reported for the process | experts used per token | read per token | read per token, MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3.0 | 8 GB | 40.0 (35.2 to 42.7) | 0.2 | 8.0 GB | 8.0 GB | 345 | 7 | 10 |
| 3.0 | 8 GB | 29.7 (22.1 to 30.6) | 0.4 | 7.3 GB | 8.0 GB | 346 | 13 | 19 |
| 3.0 | 4 GB | 18.8 (13.7 to 20.6) | 1.4 | 4.0 GB | 4.0 GB | 344 | 60 | 104 |
| 3.0 | 4 GB | 18.2 (11.8 to 20.0) | 1.4 | 4.0 GB | 4.0 GB | 345 | 60 | 104 |
| 3.0 | 2 GB | 6.9 (5.5 to 7.8) | 1.8 | 2.0 GB | 2.0 GB | 343 | 165 | 304 |
| 3.0 | 1 GB | 2.9 (2.7 to 3.2) | 1.9 | 1.0 GB | 1.0 GB | 347 | 278 | 694 |
| 2.1 | 8 GB | 27.2 (24.9 to 29.4) | 0.3 | 7.8 GB | 7.8 GB | 345 | 8 | 11 |
| 2.1 | 8 GB | 22.2 (7.5 to 25.6) | 1.1 | 7.4 GB | 7.4 GB | 340 | 48 | 81 |
| 2.1 | 4 GB | 14.9 (11.2 to 15.8) | 1.4 | 3.7 GB | 3.8 GB | 344 | 67 | 117 |
| 2.1 | 4 GB | 15.6 (11.7 to 16.9) | 1.4 | 3.8 GB | 3.8 GB | 344 | 67 | 117 |
| 2.1 | 2 GB | 6.4 (4.7 to 7.4) | 1.7 | 1.8 GB | 1.8 GB | 343 | 183 | 339 |
| 2.1 | 1 GB | 2.5 (2.4 to 2.8) | 1.9 | 0.7 GB | 0.8 GB | 347 | 331 | 792 |
| 2.0 | 8 GB | 24.1 (18.6 to 30.7) | 0.4 | 10.1 GB | 7.8 GB |  |  |  |
| 2.0 | 4 GB | 12.6 (9.0 to 16.1) | 1.8 | 10.9 GB | 3.8 GB |  |  |  |
| 2.0 | 2 GB | 6.4 (5.3 to 6.9) | 1.7 | 8.3 GB | 1.8 GB |  |  |  |

* *Memory* is what the computer gets back when the server ends: weights, conversations, tokenizer, program, and whatever the system keeps
  for the process without saying so. The column after it is the largest memory of the process as macOS counts it.
* **Version 2.0 took more than its limit on a Mac.** When an expert had to leave the buffer, its memory was given back in a way that macOS
  accepts, does not count any more, and nevertheless does not carry out. The computer missed up to 11 GB, whatever
  the limit was. With less free memory than that the system began to compress and swap, and the answers became slower. Linux was not
  affected. In 2.1 both columns agree.
* A server starts with the experts that most texts need while nobody asks anything, here for ten seconds before the first question.
* With a limit of 8 GB the speed depends on what the other programs of the computer need at that time. During the second rows with 8 GB the
  moving wallpaper of the locked screen took 1.1 GB, and the engine gave some of its memory back.
* With `--prefer 1`, see [large.md](large.md#the-group-in-memory), on the same evening:

|   | limit | tokens per second | first token, s | memory | reported for the process | experts used per token | read per token | read per token, MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `--prefer 1` | 4 GB | 28.1 (24.5 to 29.9) | 1.5 | 3.9 GB | 4.0 GB | 329 | 45 | 80 |
| `--prefer 1` | 2 GB | 11.7 (8.2 to 18.3) | 1.7 | 2.0 GB | 2.0 GB | 297 | 105 | 199 |

While another program read a large file again and again, at about 2 GB per second
([large-busy-v3.0.0.jsonl](../results/raw/large-busy-v3.0.0.jsonl)):

| version | limit | tokens per second | first token, s | memory | reported for the process | experts used per token | read per token | read per token, MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3.0 | 8 GB | 31.4 (19.6 to 37.2) | 0.6 | 7.9 GB | 8.0 GB | 343 | 9 | 13 |
| 2.1 | 8 GB | 2.2 (1.7 to 4.3) | 3.6 | 2.1 GB | 4.5 GB | 344 | 228 | 419 |
| 3.0 | 8 GB | 15.6 (7.0 to 20.7) | 1.2 | 6.4 GB | 8.0 GB | 342 | 22 | 35 |
| 2.1 | 8 GB | 2.4 (1.8 to 3.6) | 3.6 | 1.4 GB | 3.2 GB | 344 | 232 | 426 |

A long text, and a question about it ([large-document-v3.0.0.jsonl](../results/raw/large-document-v3.0.0.jsonl), `bench/document.py`). *Before*: the
model gets the text first and the question later, as in the page, where it reads while somebody still writes:

| version | limit | the text comes | tokens | first token after the question | tokens per second then |
| --- | --- | --- | --- | --- | --- |
| 3.0 | 8 GB | with the question | 4,116 | 13.6 s | 31.3 |
| 3.0 | 8 GB | before | 4,116 | 0.3 s | 32.2 |
| 2.1 | 8 GB | with the question | 4,116 | 16.5 s | 17.4 |
| 3.0 | 4 GB | with the question | 4,116 | 15.9 s | 11.8 |
| 3.0 | 4 GB | before | 4,116 | 0.9 s | 12.0 |
| 2.1 | 4 GB | with the question | 4,116 | 17.0 s | 9.9 |

With a new process for every answer, version 2.0. The peaks in this table are those that macOS reported, see above:

|  | limit | tokens per second | first token, s | peak | experts used per token | read per token | read per token, MB | processor cores per token, mJ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | 8 GB | 15.8 (11.2 to 19.3) | 1.8 | 7.8 GB | 345 | 25 | 50 | 722 |
|  | 4 GB | 15.3 (11.9 to 17.9) | 1.7 | 3.8 GB | 345 | 67 | 124 | 713 |
|  | 2 GB | 6.9 (6.1 to 8.2) | 1.7 | 1.8 GB | 344 | 178 | 338 | 790 |
|  | 1 GB | 2.8 (2.6 to 3.5) | 1.7 | 812 MB | 346 | 339 | 776 | 937 |
|  | 400 MB | 1.5 (1.4 to 1.5) | 2.0 | 285 MB | 354 | 371 | 1,369 | 1,304 |
|  | 200 MB | 1.3 (1.3 to 1.4) | 2.1 | 142 MB | 355 | 391 | 1,535 | 1,163 |
| `--skip 0.1` | 4 GB | 21.7 (16.7 to 22.7) | 1.3 | 3.8 GB | 230 | 38 | 74 | 598 |
| `--skip 0.1` | 2 GB | 9.6 (8.5 to 11.8) | 1.3 | 1.8 GB | 230 | 112 | 217 | 657 |
| `--skip 0.1` | 1 GB | 3.8 (3.6 to 4.5) | 1.3 | 812 MB | 231 | 225 | 567 | 777 |

* Weights never go through the cache of the system. The disk read this file at 1.8 GB per second.
* Every answer starts with an empty buffer. In a longer conversation more of the experts are already there.
* With 1 GB or less, not even the weights that every token needs fit, and a part of them is read again for every token.
* The two rows with 400 and 200 MB answered two of the eight questions.
* `--skip 0.1` leaves out more experts, 4.7 per layer are left. This changes the answers: the divergence rises from 0.055 to
  0.096, and the share of right exam answers falls from 77.5% to 76.9%.

On a rented computer with an NVIDIA A100 (80 GB) and an Intel Xeon with AVX-512, the same questions:

|  | limits | tokens per second | first token, ms | experts copied to the GPU per token |
| --- | --- | --- | --- | --- |
| A100 | none | 87.9 (87.2 to 99.4) | 54 | 0 |
| A100 | `--gpu-memory 8000` | 48.6 (45.3 to 52.7) | 1,515 | 25 |
| A100 | `--gpu-memory 4000` | 32.7 (27.8 to 33.9) | 1,527 | 72 |
| A100 | `--gpu-memory 2000` | 19.4 (17.7 to 21.3) | 1,527 | 174 |
| A100 | `--gpu-memory 4000 --memory 4000` | 19.4 (14.7 to 22.1) | 1,847 | 75 |
| Xeon, 8 threads, no GPU | none | 14.5 (14.2 to 16.8) | 4,473 |  |

A prompt of 1,024 tokens and the tokens after it (`zerodram bench`). The MacBook with version 2.2
([large-prompt-v2.2.0.jsonl](../results/raw/large-prompt-v2.2.0.jsonl)), the others with 2.0:

|  | limit | prompt | tokens of the prompt per second | next token after 32 | after 1,024 |
| --- | --- | --- | --- | --- | --- |
| MacBook Air | 4 GB | 3.2 to 3.7 s | 275 to 318 | 24 ms | 26 ms |
| MacBook Air | 8 GB | 3.2 to 3.5 s | 295 to 320 | 23 to 24 ms | 26 ms |
| A100 | none | 0.43 s | 2,400 | 11 ms | 16 ms |
| A100 | `--gpu-memory 4000` | 0.97 s | 1,060 | 14 ms | 18 ms |
| Xeon, 8 threads | none | 17.9 s | 57 | 55 ms | 60 ms |

A text of 2,707 tokens, to be summarised: the answer began after 11 s with a limit of 4 GB and after 11 s with 8 GB, and then came
at 8.1 and 21.3 tokens per second.

On each computer all rows except those with `--skip` wrote the same texts. To compare the computers, a fixed sequence of prompts,
branches and steps runs on them, and the digest of all states and scores is the same on the M4, on the Xeon and on the A100, with
and without limits.

### A part of the file

`zerodram get MODEL --disk MB` keeps only a part of a file: what every token needs, and the experts that are used most. The answers are those
of the whole file, because missing experts come from the network when a token asks for them. This was measured on the MacBook Air with
Qwen3-30B-A3B, a limit of 4 GB and a simulated network of 50 MB per second that answers after 0.05 seconds. Four questions, one after the other:

| on the disk | seconds to the first token | tokens per second | loaded for a question |
| --- | --- | --- | --- |
| 90%, 9.6 GB | 8.4, 7.4, 5.0, 3.7 | 4.0, 1.5, 4.7, 8.3 | 178 to 843 MB |
| 75%, 8.0 GB | 22.4, 20.4, 13.7 | 1.4, 0.7, 1.5 | 1.2 to 2.6 GB |

With 6 MB per second and 0.3 seconds, a common line, the first token took 51 seconds with 90% of the file, and 0.6 came per second. So this is
for a disk that lacks the last tenth, and for the time while the file still arrives.

`--local` uses such a part without the network. The best experts that are there take the place of the missing ones, and the answers get worse. The
divergence from the whole file, for texts of five kinds:

| on the disk |  | chats | English books | other languages | Python | tables | all | same best token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 90% | 9.6 GB | 0.34 | 0.63 | 0.43 | 0.92 | 0.27 | 0.52 | 74% |
| 75% | 8.0 GB | 0.89 | 0.73 | 0.81 | 2.09 | 0.54 | 1.01 | 63% |
| 60% | 6.4 GB | 2.20 | 2.06 | 1.91 | 3.62 | 1.15 | 2.19 | 41% |
| 50% | 5.4 GB | 3.56 | 2.99 | 2.89 | 4.88 | 2.13 | 3.29 | 30% |

For comparison: the whole file has a divergence of 0.05 from the original. Even with 90%, where only 4% of all requests for an expert miss,
the model is far from itself: the experts that are rarely asked matter very much when they are. Therefore a file is used from three
quarters on, and `--local` is for emergencies. Raw results: [large-part-v3.0.0.txt](../results/raw/large-part-v3.0.0.txt).

## Models with 8 billion parameters that think

DeepSeek-R1-0528-Qwen3-8B and Nemotron-Cascade-8B by NVIDIA write down their thoughts before they answer. They have no experts, so every
token needs all weights. Everything was measured like the model with 30 billion parameters, on texts that no decision has used, and with
one more kind of text: questions with the thoughts and the answers of DeepSeek-R1. Raw results:
[large-r1-v2.1.0.txt](../results/raw/large-r1-v2.1.0.txt) and [large-nemotron-v2.1.0.txt](../results/raw/large-nemotron-v2.1.0.txt).

DeepSeek-R1-0528-Qwen3-8B, files for llama.cpp by Unsloth:

| file | size | divergence | loss | same best token | exam |
| --- | --- | --- | --- | --- | --- |
| original | 16.4 GB | 0 | 1.6958 | 100% | 68.9% |
| Q4_K_M | 5.0 GB | 0.0342 | 1.7085 | 92.6% | 69.7% |
| **ZeroDRAM** | 3.6 GB | 0.0961 | 1.7183 | 88.4% | 69.2% |
| Q3_K_M | 4.1 GB | 0.1166 | 1.7229 | 87.1% | 67.7% |
| UD-IQ3_XXS | 3.4 GB | 0.2120 | 1.7629 | 82.0% | 65.9% |

| file | chats | many languages | programs | mathematics | web | encyclopedia | thoughts | exam |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M | 0.037 | 0.043 | 0.016 | 0.013 | 0.027 | 0.083 | 0.013 | 0.047 |
| ZeroDRAM | 0.103 | 0.119 | 0.038 | 0.032 | 0.083 | 0.240 | 0.034 | 0.130 |
| Q3_K_M | 0.126 | 0.157 | 0.055 | 0.042 | 0.096 | 0.278 | 0.041 | 0.153 |
| UD-IQ3_XXS | 0.235 | 0.279 | 0.100 | 0.089 | 0.193 | 0.462 | 0.090 | 0.283 |

Nemotron-Cascade-8B, files for llama.cpp by bartowski:

| file | size | divergence | loss | same best token | exam |
| --- | --- | --- | --- | --- | --- |
| original | 16.4 GB | 0 | 2.5778 | 100% | 70.8% |
| Q4_K_M | 5.0 GB | 0.0651 | 2.6009 | 90.8% | 71.1% |
| IQ4_XS | 4.6 GB | 0.1113 | 2.6002 | 88.6% | 70.7% |
| **ZeroDRAM** | 4.3 GB | 0.1692 | 2.6509 | 85.7% | 69.7% |
| Q3_K_M | 4.1 GB | 0.2759 | 2.6245 | 81.8% | 69.7% |

| file | chats | many languages | programs | mathematics | web | encyclopedia | thoughts | exam |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M | 0.054 | 0.084 | 0.051 | 0.026 | 0.076 | 0.079 | 0.085 | 0.080 |
| IQ4_XS | 0.065 | 0.118 | 0.164 | 0.058 | 0.098 | 0.110 | 0.166 | 0.108 |
| ZeroDRAM | 0.166 | 0.136 | 0.204 | 0.060 | 0.334 | 0.173 | 0.112 | 0.202 |
| Q3_K_M | 0.187 | 0.299 | 0.279 | 0.116 | 0.403 | 0.275 | 0.374 | 0.266 |

* The first table of each model has the averages, the second one the divergence by kind of text.
* In the exam the models answer at once, without thoughts. Their real strength does not show there. The differences between
  the files are about as large as the standard error of 1.5 points.
* DeepSeek-R1 in 3.6 GB is closer to the original than Q3_K_M with 4.1. The file of Nemotron is not better than those for
  llama.cpp: it lies between two of them, in size and in quality.
* With the compressor of version 2.0, which rounded small scales too much, the divergence was 0.122 for DeepSeek-R1 and 0.275 for
  Nemotron, at the same size.

Speed with a prompt of 984 tokens and for the tokens after it (`zerodram bench`), on the rented computer with an A100 and a Xeon. Raw results:
[large-8b-speed-v2.1.0.txt](../results/raw/large-8b-speed-v2.1.0.txt).

| model |  | prompt | tokens of the prompt per second | tokens per second |
| --- | --- | --- | --- | --- |
| DeepSeek-R1 | A100 | 0.78 s | 1,260 | 77 |
| DeepSeek-R1 | Xeon, 8 threads | 15.4 s | 64 | 8.7 |
| Nemotron | A100 | 0.82 s | 1,200 | 75 |
| Nemotron | Xeon, 8 threads | 18.8 s | 52 | 7.8 |

Without `--gpu-memory` the GPU also reserves room for the longest conversation, 32,768 tokens in 2.5 GB. These two files were not measured
on a Mac yet.

## DeepSeek V4 Flash

DeepSeek-V4-Flash-0731 has 284 billion parameters in 43 layers with 256 experts each, of which a token asks 6. The original file has 167 GB,
with 4 bits for most weights. Raw results: [large-v4-v2.2.0.txt](../results/raw/large-v4-v2.2.0.txt).

The original and the compressed model read the same texts, 1,024 tokens each, which no decision has used:

| texts | divergence | loss | same best token |
| --- | --- | --- | --- |
| chats | 0.012 | 1.671 → 1.672 | 94.4% |
| many languages | 0.181 | 1.770 → 1.842 | 87.4% |
| programs | 0.014 | 0.824 → 0.822 | 96.7% |
| mathematics | 0.017 | 0.966 → 0.963 | 96.7% |
| web | 0.051 | 2.013 → 2.030 | 89.4% |
| encyclopedia | 0.185 | 1.503 → 1.564 | 87.3% |
| thoughts | 0.017 | 0.978 → 0.981 | 96.0% |
| exam | 0.103 | 1.731 → 1.767 | 90.3% |
| all | 0.064 | 1.386 → 1.405 | 92.6% |

* Exam: 83.1% of 498 questions of MMLU are answered right, 84.9% by the original. The standard error is 1.7 points.
* These numbers come from the simulation on the GPU, which the compressor works with. The engine itself read the first 8 texts of five
  kinds: divergence 0.043, loss 1.366 → 1.374, the same best token in 93.8% of the cases.
* The model loses more in languages other than English than elsewhere.
* The file has 114 GB, 3.2 bits for a weight. We have not measured other files of this size, so there is no comparison here.
* **With little memory it is slow.** 3.3 GB always have to be in memory, and a token needs 258 experts of 10 MB; those that are not in
  memory come from the disk. On the virtual machine 434 tokens, prompts and single ones, took 124 seconds with the whole file in memory (8
  threads) and 325 seconds with a limit of 24 GB (5 threads), with the same bits.

Another virtual machine, 8 threads of an AMD EPYC 7B12, had a slow disk: 230 to 250 MB per second for one reader. A server answered two questions
with 32 tokens each ([large-v4-v3.0.0.jsonl](../results/raw/large-v4-v3.0.0.jsonl), `bench/open.py`):

| limit | seconds per token | first token, s | experts read per token | read per token | reported for the process | with the cache of the system |
| --- | --- | --- | --- | --- | --- | --- |
| 24 GB | 3.9 | 69 | 146 | 1.6 GB | 24.0 GB | 25.7 GB |
| 16 GB | 3.2 | 55 | 176 | 1.9 GB | 16.0 GB | 17.9 GB |
| 8 GB | 3.6 | 53 | 229 | 2.6 GB | 8.0 GB | 10.5 GB |
| 4 GB | 4.2 | 46 | 313 | 3.8 GB | 4.0 GB | 6.6 GB |

With two short answers and a rented disk that is not always equally fast, the differences between the limits say little. All of them are slow,
and all work. The last column also counts parts of the file that Linux keeps copies of after it has read them. It gives them up as soon as a
program needs the memory.

**On a MacBook Air** (M4, 16 GB, no fan, the whole file on its own SSD) it is three times as fast, because this SSD delivers more than 2 GB per second
([large-v4-mac-v3.2.0.jsonl](../results/raw/large-v4-mac-v3.2.0.jsonl)). A text goes on after a prompt that begins with an empty memory:

| limit | text | prompt | milliseconds per token | experts read per token | read per token |
| --- | --- | --- | --- | --- | --- |
| 8 GB | an Italian README | 64 tokens in 17.6 s | 713 | 163 | 1.6 GB |
| 11 GB | the same | 64 tokens in 21.8 s | 638 | 143 | 1.4 GB |
| 8 GB | an answer that V4 has written | 27 tokens in 12.7 s | 790 | 165 | 1.8 GB |

**With an NVIDIA GPU beside the computer** (L4 with 24 GB, 12 threads of a Xeon with 2.2 GHz,
[large-card-v3.2.0.txt](../results/raw/large-card-v3.2.0.txt)): when everything that a token needs is in one of the two memories, it takes 197
milliseconds without the GPU, 144 with 12 GB of it for experts and 136 with 21 GB. The states are the same, bit for bit. The rest of these times is
work that the processor does alone. While experts still have to come from a disk, the room on the card counts like more memory.

## Qwen4 35B

Qwen4-35B-A3B has 40 layers with 256 experts each, of which a token asks 8. Three layers of four have a recurrence instead of an attention,
and 20.5 billion of its 35.1 billion weights are a table for the last two and three tokens. Raw results:
[large-qwen4-v3.0.0.txt](../results/raw/large-qwen4-v3.0.0.txt).

The original (114 GB, without the parts for pictures and for guesses) and the engine with the compressed file (17.8 GB, 4.05 bits for a weight)
read the same texts, which no decision has used:

| texts | divergence | loss | same best token |
| --- | --- | --- | --- |
| chats | 0.087 | 1.681 → 1.677 | 90.2% |
| many languages | 0.397 | 3.133 → 3.144 | 76.0% |
| programs | 0.203 | 1.364 → 1.369 | 90.7% |
| mathematics | 0.124 | 1.029 → 1.047 | 91.1% |
| web | 0.136 | 2.349 → 2.386 | 83.5% |
| encyclopedia | 0.334 | 2.822 → 2.876 | 75.7% |
| exam | 0.205 | 1.703 → 1.786 | 85.0% |
| all | 0.213 | 2.063 → 2.083 | 84.5% |

* Exam: 76.9% of 489 questions of MMLU are answered right, 77.7% by the original. The standard error is 1.9 points.
* The divergence is about four times that of Qwen3 30B, although the file has more bits for a weight. The original itself is less sure of
  these texts, and small errors move more of its probabilities. The loss says how much worse it predicts the texts: 1% on average.

On the MacBook Air a server of version 3.0 that stays open answers the eight questions of `bench/open.py`. Version 3.2 writes 28.7 tokens per second
with 8 GB, see [power and heat](#power-and-heat)
([mac-qwen4-v3.0.0.jsonl](../results/raw/mac-qwen4-v3.0.0.jsonl)):

|   | limit | tokens per second | first token, s | memory | reported for the process | experts used per token | read per token | read per token, MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | 8 GB | 25.3 (24.1 to 28.4) | 0.7 | 8.1 GB | 8.0 GB | 368 | 27 | 33 |
|  | 8 GB | 20.9 (15.6 to 23.3) | 1.2 | 8.1 GB | 8.0 GB | 366 | 49 | 61 |
|  | 6 GB | 20.9 (18.3 to 22.8) | 1.2 | 6.3 GB | 6.0 GB | 368 | 48 | 59 |
|  | 4 GB | 15.2 (12.7 to 18.1) | 1.5 | 4.1 GB | 4.0 GB | 366 | 90 | 116 |
|  | 4 GB | 15.3 (12.4 to 17.9) | 1.5 | 4.1 GB | 4.0 GB | 367 | 90 | 116 |
|  | 3 GB | 10.9 (9.2 to 13.3) | 1.6 | 3.3 GB | 3.0 GB | 369 | 132 | 173 |
| `--prefer 1` | 4 GB | 21.3 (18.1 to 23.2) | 1.5 | 4.3 GB | 4.0 GB | 360 | 75 | 98 |
| `--prefer 1` | 3 GB | 18.7 (16.7 to 20.6) | 1.6 | 3.3 GB | 3.0 GB | 357 | 94 | 125 |
| later run | 3 GB | 10.5 (7.4 to 13.1) | 1.6 | 3.1 GB | 3.0 GB | 387 | 164 | 215 |
| later run | 2 GB | 5.5 (4.6 to 5.9) | 1.7 | 2.1 GB | 2.0 GB | 388 | 247 | 401 |
| later run | 1 GB | 1.5 (1.3 to 1.8) | 2.3 | 1.2 GB | 1.0 GB | 386 | 289 | 1405 |

* The last three rows come from a later run on battery, with answers of up to 60 tokens instead of 150, and while the system synchronised files
  with one of the cores. The row with 3 GB shows how much that matters.
* While another program read a large file at about 2 GB per second, it wrote 6.6 to 6.8 tokens per second with a limit of 8 GB.
* A text of 4,131 tokens and a question about it: the first token came after 22.0 s, and after 0.7 s if the model had read the text before.

Version 3.1 reads long texts faster. The same text on one night, 3.0.1 and 3.1 with the same file
([large-document-v3.1.0.jsonl](../results/raw/large-document-v3.1.0.jsonl), `bench/document.py`):

| version | limit | first token, text and question at once | the text alone | first token, text read before | tokens per second then |
| --- | --- | --- | --- | --- | --- |
| 3.1 | 8 GB | 15.8 s | 15.9 s | 0.6 s | 24.2 |
| 3.0.1 | 8 GB | 21.1 s | 20.6 s | 0.5 s | 24.6 |
| 3.1 | 4 GB | 20.6 s | 20.6 s | 1.4 s | 11.7 |
| 3.0.1 | 4 GB | 23.2 s | 23.2 s | 1.4 s | 12.5 |
| 3.1 | 2 GB | 24.4 s | 24.3 s | 2.1 s | 5.1 |
| 3.0.1 | 2 GB | 24.7 s | 24.0 s | 2.1 s | 5.1 |

The speed of writing is the same: with the eight questions of `bench/open.py` 26.8 tokens per second with 8 GB and 15.1 with 4 GB, and 27.0 and
14.9 with 3.0.1 ([large-open-v3.1.0.jsonl](../results/raw/large-open-v3.1.0.jsonl)).

## gpt-oss-20b

gpt-oss-20b by OpenAI has 20.9 billion weights: 24 layers with 32 experts each, of which a token asks four. Its experts have 4 bits in the original, and
the same numbers are in the file ([large.md](large.md#gpt-oss)). So only the attention, the routers and the token tables can make a difference. The original
(13.8 GB) in FP32 and the engine with the file (11.45 GB) read the same texts. Raw results: [gptoss-v3.3.0.txt](../results/raw/gptoss-v3.3.0.txt).

| texts | tokens | divergence | loss | same best token |
| --- | --- | --- | --- | --- |
| answers in 16 conversations | 2,435 | 0.007 | 1.306 → 1.306 | 97.2% |
| the questions and marks before them | 1,133 | 0.055 | 5.180 → 5.219 | 88.3% |
| six texts without a conversation: Italian, English, Russian, Chinese, Python, C++ | 1,146 | 0.017 | | 92.5% |

* The conversations are questions and answers in many languages, about mathematics and with programs, two of each of eight kinds. Qwen4 35B has written the
  answers. None of them was used to measure the inputs of the matrices.
* What a model expects in the question of somebody else is hardly trained, and nobody sees it. In answers the file is as good as the original.
* This is a small test. There was no exam as for the other models.
* The reference is `large/gptoss.py`, which computes what the published code computes ([test](../tests/test_gptoss.py)).

On the MacBook Air a server that stays open answers the eight questions of `bench/open.py` at full power, with 8 seconds between them as in a chat, so that the
computer does not get hot ([mac-gptoss-v3.3.0.jsonl](../results/raw/mac-gptoss-v3.3.0.jsonl)):

| limit | tokens per second | first token, s | memory | experts used per token | read per token | read per token, MB |
| --- | --- | --- | --- | --- | --- | --- |
| 8 GB | 17.2 to 36.2, median 30.8 | 0.5 to 1.2 | 8.0 GB | 99.7 | 2.9 | 38 |
| 8 GB, `--power auto` | 17.0 to 33.7, median 26.5 | 0.5 to 1.2 | 7.5 GB | 99.8 | 2.9 | 38 |
| 6 GB | 7.7 to 23.1, median 13.5 | 1.1 to 1.8 | 5.9 GB | 99.5 | 10.4 | 134 |
| 8 GB, forecasts of 3.2 | 15.2 to 35.6, median 29.1 | 0.5 to 1.1 | 7.9 GB | 99.8 | 5.5 | 70 |
| 6 GB, forecasts of 3.2 | 7.1 to 21.3, median 13.5 | 1.1 to 1.6 | 6.0 GB | 99.5 | 15.2 | 196 |
| 4 GB, forecasts of 3.2 | 4.1 to 9.0, median 5.8 | 1.5 to 2.1 | 4.0 GB | 99.3 | 35.6 | 458 |
| 3 GB, forecasts of 3.2 | 3.0 to 5.5, median 3.9 | 1.7 to 2.4 | 2.9 GB | 99.6 | 51.8 | 666 |

* An expert has 12.9 MB, eleven times as many as one of Qwen4. So a token that misses ten of them waits for 60 ms, and little memory costs more speed than with the
  other models.
* Before version 3.3 the forecasts of this kind of model did not learn. Now it reads 46% less with 8 GB and 31% less with 6 GB. Question by question the
  answers came 6% and 4% faster, although the SSD gave 1.9 instead of 2.2 GB per second in the later measurement.
* With a fixed text, one token after the other, the same change brought more: 33 instead of 39 ms per token with 8 GB, 68 instead of 84 with 6 GB, 151
  instead of 173 with 4 GB. So this is not what an answer gains.

## Power and heat

A MacBook Air has no fan, so what the processor draws makes it warm. With `--power auto` or `cool` the engine asks the 24 sensors of the chip once per
second, reads from macOS how much energy its own threads have used, and chooses how many fast and slow cores the next passes get. It wants the hottest
sensor at 58 °C (`auto`) or 52 °C (`cool`). It does not wait between the passes. A slow core needs about a third of the energy for the same work.

Qwen4 35B read a text for two minutes, one token after the other as in an answer, with a limit of 8 GB, version 3.2 on battery
([mac-power-v3.2.0.jsonl](../results/raw/mac-power-v3.2.0.jsonl), `bench/power.py`). Every mode began after a minute of rest:

| `--power` | tokens per second, first 10 s | after one minute | on average | processor cores | energy per token | hottest sensor after one minute | hottest of all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `auto` | 26.2 | 15 to 18 | 17.6 | 6.7 W | 0.38 J | 55 to 58 °C | 57.9 °C |
| `cool` | 22.2 | 12 to 14 | 14.4 | 4.4 W | 0.31 J | 50 to 54 °C | 53.6 °C |
| `full` | 32.4 | 29 to 30 | 30.3 | 12.9 W | 0.42 J | 75 to 76 °C | 75.7 °C |

The eight questions of `bench/open.py`, one right after the other, with 1,120 tokens in all
([mac-qwen4-v3.2.0.jsonl](../results/raw/mac-qwen4-v3.2.0.jsonl)). The modes ran in this order, so `cool` began on a hot chip:

| `--power` | tokens per second | the first answer | first token, s |
| --- | --- | --- | --- |
| `auto` | 16.2 (13.3 to 26.5) | 26.5 | 0.8 |
| `full` | 28.7 (25.4 to 30.7) | 27.9 | 0.7 |
| `cool` | 11.0 (9.9 to 12.0) | 10.6 | 1.0 |

* The answers are the same in all modes, bit for bit.
* A chat answer mostly takes less than half a minute and is followed by a pause, so it is nearer to the first ten seconds. When the computer is warm already, or another program
  works at the same time, less is left for the engine: with a second program computing all the time it was 9 tokens per second.
* The watts are those of the processor cores in this process. Memory, disk and display are not in them.
* On other computers, and where the sensors do not answer, `auto` goes by its own energy instead. Macs with a fan have not been measured.
* The threads now let their cores sleep while they wait for each other. That alone saves 9% of the energy, at the same speed.

## Linux

The workflow `.github/workflows/weights.yml` makes the exact 135M files on new virtual machines of GitHub
([run](https://github.com/andreaaaaaaaaa11111/ZeroDRAM/actions/runs/51323319128), Ubuntu 24.04 with four cores of a Neoverse V3).
The files are the same as on the M4, byte for byte, and so are the results, bit for bit, with Clang and with GCC. `bench`, one run
each:

| file | compiler | limit | threads | peak, MB | prompt of 1,024 tokens, ms | next token after 32, ms | after 1,024, ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| exact-135m | Clang | smallest | 4 | 13 | 964 | 97.22 | 152.65 |
| exact-135m | GCC | smallest | 4 | 13 | 1023 | 94.69 | 142.23 |
| exact-135m-fast | Clang | none | 4 | unknown | 714 | 3.07 | 5.46 |
| exact-135m-fast | GCC | none | 4 | unknown | 730 | 3.18 | 5.70 |
| exact-135m-fast | Clang | none | 1 | unknown | 2767 | 8.62 | 13.97 |
| exact-135m-fast | GCC | none | 1 | unknown | 2823 | 10.63 | 16.57 |

* The peak includes the pages of the program and of its libraries. Linux does not give this number without the pages of a mapped
  weight file.
* With the smallest limit the disk of the machine decides the speed: every token reads 91 MB.
* These processors have no SME2. The program uses their dot product instructions.

## Exactness

What was checked for this version, beyond the tests of the repository:

* Exact files against version 0.9.7, which computes bit for bit like ONNX Runtime: 3,840 comparisons with the 135M and 360M files, both
  storages, all three sets of kernels and 1 to 10 threads. Prompts of 1 to 1,100 tokens with one scale for the whole prompt and with one
  per token, single tokens, the conversations, the best tokens and all 49,152 scores. No bit was different.
* Ten or eleven combinations of kernels, threads, limits and storages for each of the 135M files and the exact 360M file: the same
  bits every time. The bits of the exact files are also those of version 0.9.9.
* All tests of the repository, also with the compiler's checks for wrong memory accesses, undefined behaviour and races between
  threads.
* All tests of the repository with a build that uses only the portable code paths, on macOS, and all of them on Linux with Clang
  and with GCC. Those of the program and the server ran on Linux with the checks of the compiler, too.

`bench/bits.py` prints a digest of the results of a file for a prompt of 600 tokens and 40 more. It is the same for both storages,
for every option and on every computer:

| files | digest |
| --- | --- |
| 135M, exact | `3d0c4c95aa44df8885eb3723d47f61121bf27b9a7c12bb90bb9e8ed564596edc` |
| 135M, compact | `690f8442c750465fc0cb80d0d46bbe9240cfc612cf7fce23cfe0ef3512c4dd90` |
| 360M, exact | `92b1c0122397379e32a2972dd6058188f7dc917eedca26e13f061314a52df416` |
| 360M, compact | `8165599970fefdee1fdb79c52745a8c5906b18135cab37eb9018c1fddb881c25` |

## What is missing

* Other computers. The speed on Linux is that of a virtual machine that shares its processor with others, and no comparison with
  llama.cpp was made there.
* The traffic of the memory and the energy of the disk. macOS gives no counters for them to normal programs.
* The compact 360M file from the original weights, and a real 1.7B model.
