# Large models: state on 2026-12-23, 18:00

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

## The 30B, whole model (A100 80 GB on Colab, 13.1 units per hour)

24 test rows (4 of every source), loss of the original 1.6364, no tuning, 256 rows unless noted, 280 s per run:

| step / table | options | GB | bits | KL | loss | same first choice |
|---|---|---|---|---|---|---|
| 3e-5 / 2e-5 | | .677 | .177 | 3.868 | 5.146 | .337 |
| 7e-6 / 5e-6 | | 5.003 | 1.311 | .4000 | 1.8836 | .783 |
| 7e-6 / 7e-6 | floor 4e-6, dense 1.5 (d15) | 4.809 | 1.260 | .4212 | 1.9002 | .779 |
| 7e-6 / 7e-6 | floor 4e-6, prior 4096 (d1p) | 4.754 | 1.246 | .4601 | 1.9364 | .770 |
| 4e-6 / 3e-6 | | 8.340 | 2.185 | .1040 | 1.6869 | .893 |

KL goes with step^2. 256 rows overfit: error .012-.03 on the calibration texts, .13-.17 on new ones. Run A (next13.sh A
--data big2.npz --step 7e-6 --table 7e-6 --floor 4e-6 --dense 1.5) has 2,048 rows: 57-59 GB of GPU memory, 34 s per layer.
big2.npz = big.npz + 96 rows with 979 questions of MMLU (mmlu.py), counted by compare().

Real routes (ahead.py, policy.cpp): see the comments there. With room for 5/10/20/30/50 % of the experts a token reads
231/165/89/46/11 of its 384. Half-life of the uses 10*P^.6 tokens for passes of P tokens. Router 3 layers early: 81 % of its
first 8 are right, 91 % of the right ones are in its first 12.

Mac (mock one.zdram, everything in memory): 13.0 ms per token with 10 threads, 14.4 with 8; passes with 2/3/4/8 rows take
1.72/2.21/2.71/4.61 times as long as one, so guesses hardly pay (random routes: real ones share more experts).
Limit of 300 MB: 194 ms, 1,500 MB: 61 ms (random routes; random weights of 1 bit, .64 MB per expert).

### 23 December, evening

big2.npz: 24 test rows and 979 questions of MMLU (original .788 to .792 right). "all" does not include mmlu.

| weights | GB | KL | loss | same first choice | KL mmlu | right answers |
|---|---|---|---|---|---|---|
| GGUF UD-TQ1_0 | 8.09 | .2426 | 1.7322 | .820 | .2723 | .724 |
| GGUF UD-IQ2_M | 10.84 | .0815 | 1.6862 | .899 | .0946 | .763 |
| GGUF UD-Q2_K_XL | 11.79 | .0801 | 1.6747 | .899 | .0866 | .767 |
| A: 2,048 rows, 7e-6/7e-6, floor 4e-6, dense 1.5 | 4.485 | .4351 | 1.9686 | .783 | .8758 | .459 |

A is too lossy to be of use: quality first, the file may have 8 to 10 GB, since the experts stay on the disk. MMLU is unlike
the sample texts, its KL is 1.2 to 1.5 times as high as it should be. 2,048 rows instead of 256: only 8 % less KL.

Leaving out weak experts (drop.py, original weights, 24 texts, 248 questions, original .794). Share below: experts per token,
KL, right answers. .05: 7.78, .0031, .806. .07: 6.90, .0120, .794. .08: 6.16, .0227, .794. .09: 5.35, .0406, .786. .10: 4.58,
.0642, .794. .11: 3.91, .0965, .786. .12: 3.35, .1470, .782. Shares of the others stay as they are (renormalised: worse).
The rule "the last ones that have together less than x" is 7 % better, not worth it. Reads per token with room for
5/10/20/40 % of the experts: 164/89/46/23 without the rule, .08: 171/119/63/34 of 6.28 per layer (other texts), .10:
118/80/41/21.

The sample texts are fitted too closely. 12 layers, 4e-6/5e-6, 256 rows: error .0092 on the sample texts, .0425 on new ones,
.0768 on mmlu. next16.sh compares --hold .3 (.0094/.0374/.0769), --broad .2, --damp .1, --correct 0, --damp .01. --honest 1:
every sample gets the error of a fit that has not seen it (leave one out), so later layers see errors of the usual size.
data3.py: sample texts from more sources.

Results of 12 layers (4e-6/5e-6, floor 4e-6, dense 1.5; error on sample texts / new texts / questions, bits per weight):

| run | texts, rows | options | errors | bits |
|---|---|---|---|---|
| q0 | big2, 256 | damp .03 | .0092/.0425/.0768 | 2.146 |
| q1 | big2, 256 | hold .3 | .0094/.0374/.0769 | 2.143 |
| q2 | big2, 256 | broad .2 | .0096/.0348/.0777 | 2.140 |
| q3 | big2, 256 | damp .1 | .0086/.0316/.0718 | 2.219 |
| q4 | big2, 256 | correct 0 | .0160/.0374/.0823 | 2.135 |
| q5 | big2, 256 | damp .01 | .0095/.0349/.0787 | 2.124 |
| v0 | big3, 256 | damp .03 | .0096/.0428/.0494 | 2.141 |
| q8 | big3, 256 | damp .1 | .0089/.0392/.0451 | 2.213 |
| v1 | big3, 256 | damp .1, usage .5 | .0091/.0338/.0460 | 2.269 |
| v2 | big3, 1,024 | damp .1 | .0139/.0289/.0383 | 2.226 |
| w0 | big3, 256 | damp .1, apart | .0581/.0598/.0680 | 2.171 |

Errors at equal bits: times 2^(2*difference). So the mix of the sample texts (big3.npz, data3.py) and their number matter, the
other options hardly do. The new texts have the sources of big2.npz.

apart (branch `apart`): every sample text gets the results of a fit without it (leave one text out, computed exactly from
the moments). The errors on the sample texts are then as large as those on new texts, as intended, but both are larger than before:
the later layers learn to correct errors that nobody can predict. Not used.

More of these, with 1,024 rows of big3 and damp .1: pull 1, hold .3 (x0) .0161/.0303/.0410, 2.203 bits: no gain. Inputs without
rounding to 8 bits (x2) .0129/.0275/.0369, 2.228 bits: the 8 bits cost 5 % of the error, so they stay.

Whole model, 256 rows of big2, 4e-6/5e-6 (e1, 8.13 GB): KL chat/world/code/math/web/wiki .0436/.0941/.0863/.1344/.1117/.1790,
mmlu .2560, right answers .680. With prior 4096 (e2, 8.10 GB): .0449/.0905/.0844/.1377/.1120/.1854, .2660, .678.
GGUF Q4_K_M (18.55 GB): KL chat/world/code/math/web/wiki .0127/.0321/.0104/.0096/.0131/.0183, all .0161, same first choice .955, loss
1.6445 (original 1.6375), mmlu .0194, right answers .785 (original .788).
GGUF UD-Q3_K_XL (13.83 GB): KL .0375, same first choice .933, loss 1.6516, mmlu .0428, right answers .785.

The first whole file (A.zdram, 4.57 GB) opens and writes sensible text. Its token table had columns longer than 65,504
quarter steps: the lengths have a unit now.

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

## The final file (B)

Statistics s3.pt: 384 rows of big3 (the last ones), and 2,048 rows for the tuning, 22 minutes. Compression with next21.sh: 2,048 rows of
big3, step 3.2e-6, tables 5e-6, floor 4e-6, dense 1.5, share .07, damp .1, pull .3.

Kernels for AVX-512 (x86.sh, Xeon with 12 threads, A.zdram, 434 tokens with random numbers): 8.8 to 10.2 s, AVX2 12.8 s; with 6 threads 11.2,
AVX-VNNI 15.7, AVX2 17.0 s. The same digests. Opening took 5.5 s without SHA instructions, now .18 s (CRC-32C of every mebibyte).

Result of B: 10.05 GB of weights, file 10.13 GB, 2.633 bits per weight, 26 minutes. KL chat/world/code/math/web/wiki
.0239/.0875/.0422/.0407/.0490/.2465, all .0816, same first choice .909, loss 1.6921 (original 1.6374). MMLU: KL .0835, right answers
.774 of 979 (original .791). Better than UD-Q2_K_XL (11.78 GB) in everything but `wiki`. rows.py shows why: the four texts of
`wiki` have .046 (Russian), .407, .389 (Chinese) and .144 (Japanese). The new mix had less than 3 % of Chinese, and Qwen has many experts
for it. An expert that is rarely used gets few bits: a third of the weight is .8 bits less. So the share of a language
in the sample texts decides about its quality. e1 had 20 % `wiki` and was better there (.179) with an eighth of the texts and less bits.

New mix (texts.py in `large/` of the main repository, texts4.npz): 11 % in Chinese (web, Wikipedia, chats), Wikipedia in 30 and web pages in
28 languages, the ten main ones twice as often, less English chat. Statistics s4.pt, then run C with the published compressor.

The published programs (large/) against the lab: texts.py gives big3.npz exactly, compress.py the same numbers on two layers (not the
same bytes: some sums on the GPU have no fixed order).

B0.zdram (B without tuning) on the A100 machine: digest 0f5dc08468f759f0 with AVX-512, on the GPU, with a limit of 3 GB. 434 tokens with random
numbers: 10.0 s on 10 threads, .58 s on the GPU, 22.9 s with 3 GB. join takes 50 s, opening .23 s.
b.zdram on the Mac (mock2.py: random weights with the widths of B, 1.62 MB per expert): 22 ms per token, prompt 404 tokens per second.

Whole answers with B0 on the A100 machine (speed.sh, 8 questions, 1,128 tokens, engine of 24ba8fd, the same text in all variants, another
program used some of the processor): GPU without limit 87.8 tokens per second, first token after 54 ms. --gpu-memory 8000: 46.8, 4000:
27.1, 2000: 14.1. RAM 4000 and GPU 4000: 18.9, 4,040 MB for the process. Without the GPU 14.5. The local disk there reads .74 GB/s with
any number of threads, so tests with little RAM belong on the Mac.
With 4,000 MB on the GPU about 33 experts per token are missing. One thread copied each of them to the pinned memory (about .2 ms). Since
e3cfa83 up to eight threads do it. To be measured again.

parts.sh FILE FOLDER: parts for a download through the browser, with their SHA-256.

## Dec 23, 21:20 (20:20 UTC): state when the work stopped (usage limit)

* `compare --file` was hopeless (zd_scores decoded a panel for every column). Now all scores of many states at once: 2 minutes.
* B0 (untuned), the engine itself on unused texts (`--after 4`): KL chat .0608 world .0864 code .0296 math .0496 web .0510
  wiki .2609 mmlu .0928, all .0897, loss 1.4667 -> 1.5231, same first choice .896, right answers .768 (original .788).
  GGUF UD-Q2_K_XL on the same: all .0732, loss 1.5086, .898, .767. Others: /content/cmp*.log.
* Open question: the simulation gave .0835 for the same mmlu texts, the engine .0928. /content/checkB.log compares both with the same
  original (check.py). If the engine is really worse, find out why before the release.
* On Colab: window 1 run C (starts when 63 GB of the GPU are free), window 4 `chain.sh`: C0.zdram, tuning, C.zdram, check, comparisons,
  logs in /content/{C,tuneC,checkC,cmp_*}.log. Two hours after the end it gives the machine back. `touch /content/stay` prevents that.
* NEXT IN THE ENGINE (not started): conversations in memory within the limit. With --memory all records are read from the temporary
  file in every pass, 41 KB per token of the conversation with the 30B: 2,000 tokens = 81 MB per token written. Plan: `held` first
  panels of a session in `ram` (own(), read(), fetch(), rewind(), fork), Spill::load/store only from `held` on (start rounded down
  to a page), without a file access if all are held. `Store::lend(bytes)` takes the room from the experts (never below the least
  buffer) and `give` returns it. Grow `held` at the start of a pass while before/R <= held. Then the automatic limit can use it too
  (main.cpp: a.ram = true is not needed any more).
* Review of the 2.0 code finished except tests/cuda.hpp. main.cpp, cuda.cu, tokenizer fixes are pushed (large e695be4).

## Dec 23, 20:47 UTC: run C (new mix texts4, final settings)

* 10.636 GB of weights, 2.787 bits, 1,801 s. Layer 47: a 5.48 o 4.59 r 8.35 m 2.54 m* 3.00 d 2.90 d* 3.40, 6.61 experts per token,
  error .0143 / new .0256 / exam .0549.
* First 24 test texts (simulation): KL chat .0248 world .0543 code .0375 math .0397 web .0476 wiki .0646, all .0447 (B: .0816), loss
  1.6364 -> 1.6569, same first choice .926; mmlu KL .0844, right answers .760 (original .790). The encyclopedia in other languages is
  as good as the rest now.
* GGUF on the unused texts (--after 4): UD-IQ2_M all .0718, loss 1.5139, .901, right .763; UD-Q3_K_XL chat .0363 world .0516 code .0214
  math .0186 web .0265 wiki .0530 mmlu .0428, all .0346, loss 1.4868, .930, right .785 (original 1.4667, .788).
* check.py on B0 (320 places): engine against simulation median .0107, simulation against the original .0120, KL engine .0732,
  simulation .0657. The engine agrees with the numpy reference of the tests, which has the same rounding, so this is probably how
  strongly routes react to any small change; the simulation has 16-bit states (--fast). To be settled with an exact simulation.

## Dec 23, from 21:00 UTC

* The tuning of C ran out of GPU memory (74.7 GB of 79.3 before the first step was done). tune.py keeps the weights as whole numbers of 8 bits
  now: 34.8 GB instead of 62.3, 54.7 GB with 16 rows, products are exact like those of the engine. 14.2 s per step next to a comparison of
  a GGUF.
* C0 (untuned) by the engine on the unused texts (--after 4): KL chat .0635 world .0765 code .0296 math .0447 web .0471 wiki .1023 mmlu
  .0949, all .0606, loss 1.4667 -> 1.4972, same first choice .910, right answers .773 (original .788). UD-IQ2_M (10.84 GB) .0718 / .763,
  UD-Q2_K_XL (11.78 GB) .0732 / .767.
* Exact simulation of C0 on the first 24 texts (whole-number products, bf16 states): all .0443, mmlu .0836, right .768. With 16-bit products it was
  .0447. So the products are not the reason for the difference between engine and simulation.
* Engine: conversations in memory within the limit (a2c15b0). one.zdram, 4,096 tokens, limit 2.5 GB: 103.4 -> 60.6 ms per token; with 6 GB at
  1,024 tokens no difference (the disk of the Mac reads 39 MB in less time than the layers take).
* Download through the browser: one part 2 to 4 MB/s, two together 6.5, three 7.3 (the line). patch.py: C differs from C0 only in scales and
  biases, so only this difference has to be downloaded.

## Dec 23, 21:50 to 22:15 UTC

* Tuning of C, 300 steps of 16 rows, rate 1e-3 (68 minutes, 56 GB, partly next to other work): first 24 texts KL chat .0239 world .0488 code .0328
  math .0322 web .0388 wiki .0572, all .0389 (untuned .0443; step 100 .0428, step 200 .0395), mmlu .0718 (.0836), loss 1.6363 -> 1.6212, right
  answers .790 -> .777 (untuned .768). The second half of the steps gave little.
* GGUF Q4_K_M (18.55 GB) on the unused texts: all .0138, loss 1.4797, same first choice .956, right .785.
* C0 on the Mac (one.sh, uncached clone, 150 tokens, raw disk 1.8 GB/s): 6 GB 17.5 tok/s (35.8 reads per token), 4 GB 14.8 to 19 (61 to 79), 2 GB
  6.9 to 7.6 (185 to 195), 1 GB 3.2 (355), 500 MB 1.9, 200 MB 1.5 with a peak of 142 MB. First token after 1.5 s in all cases.
* Linux: `ram` was rounded to pages of 4 KB but given back in units of 16 KB (test_room_in_the_limit failed only there). Rosetta has 4-KB pages, too, so
  test changes of the memory with it before a push.
* One read at a time already uses the whole SSD of the Mac (1.87 GB/s for pieces of 1.6 MB, split.cpp; two or more threads for one piece are
  slower). With 4 GB, 80 tokens: 1 reader 14.3 to 16.3 tok/s, 2 readers 18.0 to 18.6, 3 readers 16.9 to 18.0, 5 readers 15.1. One reader makes the first
  token late (2.35 s instead of 1.5), because a prompt has so many reads. Foresight 0/1/2/3/5 layers: 12.1/15.0/15.3/15.6/14.9 tok/s.
  Asking early only for experts whose share would be above 1.25/1.5/1.75 times the limit: 15 % fewer reads at the same speed (795dc70).

### Qwen4-35B-A3B

* q4check.py and q4whole.py: q4net.py is the same net as the one of transformers 5.27.1. One layer: relative error (energy) 1e-14, for all 40 layers on real
  texts. The n-gram constants and rows are the same.
* The net reacts strongly to tiny changes. When one token gets another expert (the 8th and the 9th nearly equal), that changes the whole text: in
  q4whole.py one such event in layer 3 (1e-6) grows to 6.6e-3 in layer 39, KL .0033 for that text. So the KL has a floor for any other
  arithmetic: other block sizes of the recurrence .0018, 16-bit inputs of the convolution .0153, keys .0140, new values .0137, states .0109
  (loss + .003 to .005, right answers the same). KL is a poor measure below .1 for this model: use the loss and the exam, too.
* n-gram table (error = part of the energy): .3 -> KL .147, .1 -> .095, .03 -> .067; loss 2.0618 -> 2.0753 with .3, right .764 -> .785 (242 questions).
  Without the table 1.83, loss 3.25. So 1 to 1.5 bits per number are enough.
* The original: loss 2.06 on the first 24 texts (more characters per token than the 30B), right answers .764 of 242.
* 42 texts (loss 2.0869, right .764 of 242): experts below a share of .07 left out (7.66 of 8 stay) KL .060, loss 2.0916, right .752; experts with 5 % error
  .247, **loss 2.0598**, right .789; 10 % .405, **2.0510**, .764. Everything else with 1 % error .186, 2.0940, .731; 3 % .470, 2.2483, .723. So the
  experts take 5 to 10 % (about 2 bits) without harm, the weights that every token uses need less than 1 % (4.5 to 6 bits).

## Dec 23, from 22:15 UTC: the final file of the 30B (C, tuned)

* qwen3-30b.zdram, 10,718,756,864 bytes, SHA-256 5d4b427219d60009fd7b51024a218a1a7b9cf24f99b1ad18ab411d99000b1de1.
* By the engine on the unused texts (--after 4): KL chat .0606 world .0649 code .0283 math .0375 web .0417 wiki .0962 mmlu .0816, all .0549, loss 1.4667 ->
  1.4657, same first choice .914 (.906 .903 .955 .953 .905 .864 .901), right answers .788 -> .775 of 979.
* The files of others by kind (chat world code math web wiki mmlu): Q4_K_M .0172 .0166 .0097 .0091 .0103 .0195 .0194; UD-Q3_K_XL .0363 .0516 .0214 .0186
  .0265 .0530 .0428; UD-Q2_K_XL .0842 .1145 .0360 .0393 .0522 .1129 .0866; UD-IQ2_M .0773 .1026 .0396 .0435 .0545 .1133 .0946. So ours is closer than
  both files of about its size in every kind.
* Digest of the results (bits.cpp) edacbd5107602ae4 on the A100 (all in its memory), with 3 GB + 2 GB and 1 GB + 1 GB, on the Xeon (AVX-512) without a limit and
  with 3 GB, on the Mac (SME2) with 4 GB.

## Dec 24: what is in 2.1, and why

### Speed of the final 30B file (Mac M4, 16 GB)

* bench: prompt of 1,024 tokens 3,433 ms with 4 GB and 3,306 ms with 8 GB, next token 41.5/38.3 ms at 32 and 38.7/39.1 ms at 1,024, opening .93 s. Text of
  2,707 tokens: first token after 10.8/11.4 s, then 8.1/21.3 tok/s.
* Whole answers with 2.0, a new process each: 8 GB 15.85 tok/s (first token 1.8 s, 50 MB read per token), 4 GB 15.27 (124 MB), 2 GB 6.87 (338 MB), 1 GB
  2.80 (776 MB), 400 MB 1.47, 200 MB 1.32. --skip .1: 21.75, 9.57, 3.79 tok/s with 4, 2, 1 GB; KL .0955 instead of .0549, exam .769 instead of .775.
* Colab: A100 87.9 tok/s, with --gpu-memory 8000/4000/2000 48.6/32.7/19.4; Xeon with 8 threads 14.5.

### Memory that macOS keeps without counting it

* Replacing or unmapping only a PART of an anonymous mapping lowers the footprint of the process, but the old pages stay until the whole VM object is gone.
  2.0 did this with the buffer for experts: 1.80 GB reported with a limit of 2 GB, 8.25 GB missing on the computer; 10.9 GB with a limit of 4 GB; 10.1 with 8.
  Remedy: every frame of the buffer is a mapping of its own. A test compares what the system has before and after. Linux was never affected.
* "Breathing": while pages are taken away by the system (macOS: compressed_lifetime of the task), the buffer gives back four times as much, at most an eighth of
  itself, looks again after 250 ms, and grows by 1/64 per second after 10 quiet seconds (doubling up to 64 times that). While the buffer grows itself by at least a
  quarter of what the system took, it is enough that it stops growing (c4db161). Another program that needs 4 GB for 45 s, server at 8 GB: nothing swapped,
  12 to 15 tok/s meanwhile; without breathing 7.5 GB swapped out and 5.5 to 13 tok/s.
* Open server, final program (8 questions, tok/s, first token, memory that comes back at the end): see results/raw/large-open-v2.1.0.jsonl.

### Reading the popular experts ahead

* The low 14 bits of an expert's place say how often it is used (format 7). An open server fills its buffer with the most popular ones while nobody asks. Only the
  empty buffer profits: in the eviction rule popularity and size do not help (simulation decay.py; half-life of 10 passes stays best).

### Models without experts: a few tokens with huge states

* The first token (and some others) of a text has a state with 100 to 1000 times the norm of the others ("massive activations"). With squared errors they rule
  every fit, and the covariance is so badly conditioned that Cholesky fails. Remedy: weight 1/rms^2 of the state after the layer. For R1 that changed the KL from
  useless to .09 at the same size.
* 1,024 sample rows is what 80 GB allow with 8B models and 1,024 tokens each.

### DeepSeek-R1-0528-Qwen3-8B (step 1.35e-5, table 1.1e-5, 1,024 rows, 1,273 s)

* 3,592,101,888 bytes, 3.495 bits per weight. YaRN: the table of cosines is in the file, the engine did not need a change.
* Unused texts (KL, loss from 1.6958, same first choice, exam from .689): ours .1221, 1.7458, .860, .682; UD-IQ3_XXS 3.40 GB .2120, 1.7629, .820, .659; Q3_K_M 4.12 GB
  .1166, 1.7229, .871, .677; Q4_K_M 5.02 GB .0342, 1.7085, .926, .697.
* So for models without experts we save about 13 % of the bytes at equal quality around 3.5 bits, much less than for models with experts. Q4_K_M is a hard
  opponent there: from 3.5 to 4.9 bits the KL falls by a factor of 3.6, that is 2.5 per bit.

### Nemotron-Cascade-8B

* Same net as Qwen3-8B. Same options give 4.156 bits: its outputs react more strongly. In matrix D of layers 0, 4 and 5 single columns had sums of |numbers| that
  could leave 32 bits (a sum times 255 above 2^31 - 1); the file writer refused them. fcee2ae: such columns are rounded again with larger steps.
* Chat: ChatML, " /think" or " /no_think" at the end of every user message, "You are a helpful and harmless assistant." as default system prompt.
* The first two files had a KL of .275 on unused texts. My first explanation (layers 0, 4 and 5 made again alone) was WRONG: a complete new run was as bad.
  The cause: the file keeps the vectors n1 z1 n2 z2 ao zo zd and the scales of the columns in half precision, and in real models they are 1e-7 to 1e-5. Below 6e-5
  the step of half precision is 6e-8 for all numbers, so `ao` had errors of 13 % rms, and half of the columns of M up to 1.7 %. The simulation keeps 32 bits and
  did not see it. student.py (the net in torch from the parts, every vector rounded alone): exact .1860, all rounded .2703, only the scales of M .2352, only ao
  .2183; bfloat16 states and TF32 products in the simulation do not matter (.1845, .1890). ranges.py shows the ranges. Repair in the writer only
  (next d60753e): vectors times a power of two, the units of the matrices divided by it; `halves` uses the range up to 2^15. The engine did not change.
  The 30B file of 2.0 has the same mistake (ao: 4 to 19 steps). Lesson: always compare the engine with the simulation on the same texts (check.py).
* Unused texts (KL, loss from 2.5778, same first choice, exam from .708): Q3_K_M 4.12 GB .2759, 2.6245, .818, .697; IQ4_XS 4.56 GB .1113, 2.6002, .886, .707;
  Q4_K_M 5.02 GB .0651, 2.6009, .908, .711. Ours: results/raw/large-nemotron-v2.1.0.txt.

### DeepSeek-V4-Flash-0731 (284 B numbers, 166.9 GB)

* large/deepseek.py check: our net gives the same states as the reference code in kernels and in one layer.
* Statistics with 64 rows; trials of the first layers: step 1e-6 with 3 times as much for the matrices that every token needs. A first run stopped in layer 18
  ("weights out of range"): `valid` finds such columns and rounds them again with doubled steps.
* The engine part (kind 3, format 8): src/deep.hpp, src/past.hpp. Records of 32 tokens per block, copies of the running sums every 256 tokens to go back.
* Tokenizer: the names have the lowest numbers in the original; in our file all names come last, so tokens are renumbered when the file is written.
* The patterns in tokenizer.json of V4 contain real line breaks, not escapes (from_deepseek accepts both since 72e8811).
* Conversations of kind 3 live in the buffer of the experts and nowhere else. Those that do not fit together: idle ones go, then the one that began last
  waits (Scheduler::less, 776eecf). Test: 8 long prompts, 3 sessions, smallest limit, the answers are those without a limit.
* laps.py puts stop watches into a layer. Real layer 0 on the Xeon (8 threads): 5.7 ms per token, 3.5 of them for the 7 experts, .4 b, .6 o, .4 x, .3 attention, .3 mixing
  of the branches. Synthetic layers of the real size on the M4 (4 threads): 3.7 ms per layer. So 43 layers take about 160 ms per token on the M4: with little
  memory the disk decides (about 1.5 GB per token).

## Dec 24, morning: speed of the engine (2.2, branch deep)

### Where the time goes, 30B on the M4, everything in memory, 8 threads

* 2.1: 31.2 ms per token. Stop watches in a copy of the tree (`$S/big/try/prof.sh`), kernels alone (`micro.cpp`), instructions of the loops (`count.py`).
* With a memory limit every matrix was split into pieces of 512 KB, also those that stay: 1,800 jobs per token, the threads waited for each other. Neighbours
  that stay are one piece now. Also saves the padding between them.
* Routers of the next three layers: layers x panels tasks instead of 3. Head: 8 parts per thread instead of 4.
* clang turns `vbslq_u8` with a constant mask into and/and/orr (3 instructions instead of 1) inside of loops, also with an opaque mask, because it moves the NOT
  out of the loop. Inline assembly `bif`: 25 % less time for all blocks with 3 bits or more (3.85 to 2.87 ns per block).
* Result, bench with 9,000 MB: 8 threads 29.0 to 20.6 ms, 4 threads 34.5 to 27.2, 1 thread 100 to 79. The memory traffic is 60 to 80 GB/s now, near the limit
  of the M4. What is left: experts 8.6 ms, attention in 3.9, head 2.8, attention out 2.5, serial 1.3, attention 1.3, foresee .8, routers .25.
* No gain: prefetch instructions, four 2-bit numbers per lookup for B = 2 (1.5 % with one thread, nothing with four).

### Memory that waits for long prompts

* A pass with many rows needs up to 176 MB (4,096 rows, 8 threads) of the limit, and one with a few rows nothing of it. It was reserved all the time.
  Now the experts have it, and a long pass borrows it back (`borrow`, `loan`, Store::ROWS). Three kinds of borrowers, each leaves the parts of the later ones,
  so a long pass can never fail because of a conversation.

### Which experts stay: how much is left to gain (Dec 24, bound.cpp, learn.py, play.cpp)

Reads per token of the 30B model (384 uses) with room for 5/10/20/30/50 % of the experts. Counts that fade with a half life of 10
tokens, as in the engine: 231/165/89/46/11. A rule that knows the future: 161/95/43/21/4.5, so 30 to 55 % less would be possible
in theory. Tried to come closer with what is known (24 texts that the fit has not seen, 273/179/101/56/17.5 with the rule of the
engine there): four half lives per expert with weights of its own 272/176/99/55/16.9; and a linear guess from the counts of all
other experts, all 6,144 x 6,144 numbers: 271/173/93/51/15.3, rank 64: 272/175/95/52/15.0, rank 16: nothing. So 5 to 8 % fewer
reads for about 1 MB more in the file. Not worth it. Fewer reads need fewer uses (sticky.py).

### Weak experts only if they were needed just before (Dec 24, stickysim.py, measured with sticky.py; sticky4.py has not run)

Rule a:b:W: an expert is asked if its share is at least a, or at least b and it was among the best 8 of one of the last W tokens (q: and was
asked). Depends on the text only, never on the memory. From the routes of drop.py, divergence guessed from the squares left out:

| rule | asked | divergence | reads with room for 5/10/20/30/50 % |
|---|---|---|---|
| .07 (now) | 336 | .0120 | 195 137 74 39 10 |
| .08 / .09 / .10 for all | 302 / 263 / 225 | .0227 / .0406 / .0642 | 171 120 64 33 9 / 144 100 52 27 7 / 118 81 40 21 5 |
| .1:.07:32q | 313 | .0208 | 173 116 54 23 5 |
| .1:.07:32 | 326 | .0160 | 185 127 64 30 7 |
| .12:.05:32 | 356 | .0113 | 204 139 69 30 7 |

With 4 GB (30 %) 40 % fewer reads for +.009, which costs +.04 with the plain rule. With 2 GB and less hardly better than the plain rule. A good
next step for `--skip`: needs the best 8 of every token and layer in the session (384 bytes per token), two passes in Decoder::experts, the GPU part,
the NumPy reference. The library came first.

Measured on the 30B with sticky.py (loss of the original 1.6371, exam .794 of 248 for the rule of the file):

| rule | asked per token and layer | reads per token with room for 5/10/20/30/50 % | KL | loss | same first choice | exam |
|---|---|---|---|---|---|---|
| all | 8.00 | 230 163 90 49 13 | | | | |
| .07:.07:0 (now) | 6.90 | 194 137 74 39 10 | .0120 | 1.6419 | .964 | .794 |
| .1:.07:32q | 6.40 | 172 116 54 23 5.4 | .0242 | 1.6458 | .951 | .790 |
| .12:.07:32q | 5.97 | 151 96 38 12 3.1 | .0412 | 1.6519 | .933 | .782 |
| .1:.1:0 | 4.58 | 116 79 40 20 5.2 | .0642 | 1.6665 | .913 | .794 |

So for the same reads the rule costs a third to a half of the divergence of the plain limit, if there is room for 20 % of the experts or more.

### Files of which only a part is on the disk (Dec 24, branch qwen4: source.cpp, --disk, --local)

* `often.py FILE`: from the uses in the file, how much of the uses is covered if the most used experts are on the disk. V4 (258 uses per token of 10 MB): 50 %
  of the file 77 %, 75 % 92 %, 90 % 98 %. The 30B: 50 % 66 %, 75 % 87 %, 90 % 96 %. Keeping what was used just before is about ten times better on real texts.
* From the network (shelf.py: 6 MB/s, .3 s for every request; the 30B with 90 % of its file on the disk, 4 GB of memory): the first question loads 261 experts,
  388 MB: 51 s to the first word, then .6 tokens per second. So this is for the experts that are missing now and then, not for half of a model.
* `--local`: the missing experts are not asked, the best ones that are there take their place. Same idea as pruning by use (REAP and others). Quality: below.

  The 30B without the network, always the most used experts, 8 texts of 128 tokens of each kind, divergence and same first choice against the whole file:

  | part on the disk | chat | English books | other languages | Python | tables | mean | same first choice |
  |---|---|---|---|---|---|---|---|
  | 50 % | 3.56 | 2.99 | 2.89 | 4.88 | 2.13 | 3.29 | .30 |
  | 60 % | 2.20 | 2.06 | 1.91 | 3.62 | 1.15 | 2.19 | .42 |
  | 75 % | .89 | .73 | .81 | 2.09 | .54 | 1.01 | .63 |
  | 90 % | .34 | .63 | .43 | .92 | .27 | .52 | .74 |

  Bad, although with 90 % only 4 % of the uses are missing: the experts that are rarely asked matter very much when they are. Three experts that react to the first
  token (layer, expert: 1,68 2,92 3,82) always kept: 75 % 1.07 .31 .59 1.99 .52, no real help. So --local is for emergencies, and the program begins to use a file
  from three quarters on.
* With a fast network (50 MB/s, .05 s for every request), limit 4 GB, 60 tokens each: with 90 % of the file first word after 8.4, 7.4, 5.0, 3.7 s, then 4.0, 1.5, 4.7,
  8.3 tokens per second; with 75 % 22.4, 20.4, 13.7 s and 1.4, .65, 1.5 tokens per second.
* V4 on a computer with less than 114 GB of free disk: no way that is worth it. An SSD at the USB port is.

### Qwen4-35B-A3B (Dec 24)

113.6 GB in 55 files -> 12.6 to 13.5 GB and the n-gram table (3.84 GB with 8 numbers per row). Layers with the weights of the original before them, texts of 9 kinds.

| | size | KL | loss | same first choice | exam |
|---|---|---|---|---|---|
| trial A: step 1e-5, dense 2, table 2e-5, 128 rows | 10.889 GB, 2.485 bits | .3300 | 2.0646 -> 2.1159 | .804 | .770 -> .758 of 265 |
| trial B: 3e-5, 2, 3e-5 | stopped at layer 20: error .1685, same experts .595 | | | | |
| 8e-6, 2, 1.6e-5, 1024 rows | 12.583 GB, 2.871 bits | .2395 | 2.0606 -> 2.0928 | .841 | .777 -> .755 of 489 |

The last one kind by kind (KL, loss, same first choice): chat .1018 1.6712 -> 1.6929 .897; other languages .4047 3.1241 -> 3.1778 .770; code .2163 1.3655 -> 1.3420 .910;
math .1427 1.0301 -> 1.0659 .906; web .1696 2.3503 -> 2.3935 .819; wiki .4017 2.8226 -> 2.8845 .742; exam .2465 1.7028 -> 1.8093 .840. The divergence of this model is large
even where the loss hardly changes (hyper-connections and gates multiply small errors), so loss and exam count.

## Long prompts (Dec 24)

`tilebench.cpp`: products of 256 rows with a panel, T products per second of all threads together. s: matrix unit (SME2), n: sdot, m: usmmla.
s 1.92, ss 2.31, 8 s 2.29; n .20, 8 n .98; m .24, 8 m 1.16, 10 m 1.24; s and 7 m 2.12; smmmsmmm 3.01. One thread per cluster keeps the matrix unit busy.

The 30B, 4,096 tokens, limit 4.5 GB, 8 threads (`stopwatch.py` puts stop watches into a copy of the source):

| ms | in | attention | out | experts | whole, ms per token |
|---|---|---|---|---|---|
| experts wait for their turn (2.3) | 1446 | 4109 | 940 | 8811 | 3.89 |
| results that come too early are put aside | 1424 | 4082 | 932 | 3856 | 2.64 |

Before, 52 of 70 seconds of the threads went into waiting for the turn. Now the products reach 1.8 T per second, 80 % of what the matrix unit can do, attention 1.6.
What is left:

* Matrix unit and other cores at the same time (smmmsmmm): up to a quarter less time, but the threads would have to know their cluster.
* Attention, real texts: of the weights in two digits, 63 % of the groups of 4 positions x 16 rows have no first digit and 6 % none at all. A kernel with a list of groups
  would save a fifth of the products of the attention: 6 % of the time with 4,096 tokens, perhaps 15 % with 16,384.
* Passes of 4,096 instead of 1,024 rows for the kind of Qwen4: 7 % less time for four times the memory. No.

## Single tokens after long texts (Dec 24)

`step.cpp`: a prompt, then single tokens, also with other settings after the same prompt. The 30B, 8 threads, limit 6 GB, experts of the text in memory, median ms per token:

| | after 4,096 tokens | attention | after 8,192 | attention |
|---|---|---|---|---|
| before | 35.0 | 11.7 | 40.4 | 21 |
| softmax shared by the threads, next records asked for ahead | 33.0 | 9.7 | | |
| products on the matrix unit | 28.0 | 6.25 | | |

Best tenth: 30.9 -> 28.7 -> 24.2. Parts of a head for 8 threads: 2 26.5, 4 24.1, 6 24.4, 8 23.6 ms (40 repeated steps).

`look.cpp`, one fast core, 128 positions x 128 numbers x 8 queries of two digits, ns: unpack the keys 208 to 330, products 1,309 with sdot and 146 with the matrix
unit, scores and the largest one 83, powers 255, unpack the values 210, digits 73, 16 rows side by side 24, values 1,264 to 1,345 and 178. smmla (7.5 G per second) is no
faster than sdot (16 G per second) on an M4.

* A lambda with `__arm_streaming` but nothing about ZA makes the compiler save and restore the unit around every use, in calls: 13.6 ns each, more than the products.
  A function with `__arm_preserves("za")` does not.
* Two traps. (1) The unit adds to 16 rows at a time, so the sums of a part need room for a multiple of 8 queries: with 3 or 4 queries per head two threads wrote to the same
  place. (2) A scale beyond the end of the text can be any bits if the record lies in memory that held an encrypted layer before, also infinite, and 0 times infinite is no
  number: the mask has to come after the product. Only conversations on the disk showed it; the quick digests now have a run with them.
* Left: threads share heads only if they do not divide evenly (4 threads: never), kinds 3 and 4 still use sdot for single tokens.

## Qwen4 with little memory (Dec 24, evening)

`walk.cpp` (a prompt, then single tokens; COLD=1 drops the file from the cache first, TELL=s prints the memory, PREFER=x), `ahead.cpp` (simulator of what is read ahead and of what stays),
`rows.cpp` (passes with several tokens), `cached.cpp` (costs of file pages). MacBook Air M4, 8 threads, English text after a prompt of 512 tokens.

Where a token goes with everything in memory, ms: table of n-grams 1.9, forecast 1.9, gates 5.4, matrix in 7.0, recurrence .9, attention .6, matrix out 2.8, router .5, experts 6.3; 28 together, 24.8 at the end of the day.
The parts that wait for the memory already run at 83 to 95 GB/s.

* **Forecast.** The four states of this model change fast. Three layers ahead: 46 experts read per token at 6 GB, only 15 of them were needed and absent. Now one layer ahead, plus the mean of what
  the forecasts missed so far (per layer, rate 1/8): 27. Precision for absent experts .51 one layer ahead, .45 two, .41 three (before .40, .26, .20). The same correction for the 30B: 160.4 -> 158.3 read per token
  at 2 GB, no gain in time, taken back. One layer ahead for the 30B: fewer reads (157), but 173 ms instead of 145, as its layers are shorter than a read.
* **Who stays.** Uses with a half-life of 10 tokens + .1 x uses with a half-life of 200: 3 to 5 % fewer reads in the simulator, 38.5 instead of 42 at 5 GB. The place in the file (prior) and the size do not help.
* **macOS packs programs before it drops files.** It keeps about 37 % of the uncompressed memory for pages of files (`vm.vm_page_filecache_min`). An anonymous buffer of 6 GB is packed as a whole within 2 s when free memory runs
  out, and packed experts have the same size. Growing only into free memory: 2.4 to 3.8 GB of 8 used, 65 to 115 ms per token. Now the buffer consists of pages of the mapped file: F_RDADVISE + touching
  reads 2.2 GB/s with two threads, as fast as reads past the cache; msync(MS_INVALIDATE) drops an expert in 25 to 38 us; mincore of one page .6 us tells whether the system has taken it. 8 GB: 29.8 ms per token, 10 read.
* **Do not trust compressed_lifetime** with such a buffer: when it fills up, macOS packs a few idle pages of the process, and the engine gave half of its buffer back (server: 14 to 18 tokens/s instead of 25 to 27).
  `kern.memorystatus_vm_pressure_level` > 1 is the word of the system.
* **Searching the worst expert** looked at 7,500 frames with the lock held, once per read. One search now remembers 16. The disk is asked for the new expert before the old one is dropped. 73.1 -> 69.0 ms at 3.5 GB.
* Rows of the n-gram table asked for when the pass begins: 25.6 -> 24.8 ms.

### Groups of experts instead of waiting (idea of the user)

Tokens take what is in memory if the better expert is not much better. Qwen4, 4 GB, 160 tokens, divergence from the states with the best experts:

| rule | ms per token | divergence |
|---|---|---|
| best experts | 59.5 | 0 |
| absent experts with a share < .1 left out | 50.1 | .031 |
| ... < .13 / replaced by the best ones there | 42.9 / 42.7 | .067 / .058 |
| ... < .2 / replaced | 34.4 / 35.5 | .155 / .143 |
| absent ones need a score higher by .2 / .4 / .8 | 47.4 / 41.7 / 37.5 | .043 / .062 / .094 |
| the same, and the forecast follows the rule | 45.4 / 40.7 / 38.4 | .032 / .044 / .078 |
| `--skip` .1 / .12 | 46.6 / 34.3 | .085 / .230 |

The scores of the 30B are spread twice as wide (deviation 1.2 to 1.5, Qwen4 .57), so the margin is in deviations: 1 is a good value for both. 30B at 3 GB: 86.7 -> 48.7 ms, divergence .039; 1.5: 37.0 ms, .127;
`--skip .12` 44.0 ms, .159. The experts that a token went without are read when nothing else is to do, by one reader only: with two, a needed one waits (43.8 instead of 39.4 ms).
A profile of the subject is not necessary: the prompt is read with the best experts, so its group is in memory when the answer begins. The first 60 tokens are as fast as the later ones.

## A server instead of one text (Dec 24, night)

`talk.cpp` (eight different conversations, single tokens, a hash of all tokens), `stay.cpp` (simulator of who stays, from recorded uses), `busy.sh` (a program that reads large files next to the engine).
One English text (`walk`) had made the engine look better than it was: a server answers questions about different subjects, one after another.

* **Who stays.** The second, slow count (.1 x half-life 200) keeps the experts of the last subject. Reads per token over eight conversations:

  | rule | 30B, 3 GB of buffer | Qwen4, 2.4 GB | Qwen4, 1 GB | Qwen4, 5 GB |
  |---|---|---|---|---|
  | half-life 10 + .1 x 200 (3.0 until now) | 63.4 | 75.5 | 145.5 | 25.2 |
  | half-life 10, a pass counts at most ... (2.1) | 46.1 | | | |
  | half-life 8, a pass of n tokens counts n^.7 (now) | 44.4 | 55.5 | 120 | 20.7 |
  | the best possible, which knows the future | 23.2 | 32.0 | | |

  Half-lives of 4 to 11 are within 5 %. A long text about one thing would like 11 to 16 (44.8 instead of 46.5). The chances that the routers give to all experts, not only to the ones they take, do not help.
  In the real server with 4 GB: 30B 15.3 -> 17.8 tokens/s, Qwen4 12.8 -> 14.2.
* **Room for conversations.** Kinds 3 and 4 keep their states in the buffer, and the engine had set aside room for as many conversations as the server may have. With 3 GB the weights that every token needs did not fit any more, and
  215 MB of them were read per token. Now room for one with 8,192 tokens: Qwen4 with 3 GB 5.1 -> 10.7 tokens/s.
* **Conversations that wait** for the next question may have an eighth of the memory (a conversation of Qwen4 has about 50 MB), the oldest is forgotten first. Later: write them to the encrypted file instead.
* **Guesses with 4 GB** cost as much as they bring (30B: 17.84 with them, 18.09 without, four questions), and the scheduler knows that: nothing to gain.
* **Holding pages.** macOS drops pages of files that nobody has used for one or two seconds as soon as another program reads much (2 GB/s: grep, a backup). An expert is used every few seconds, so half of the buffer was gone all the time:
  1 to 3 tokens/s. `mlock` for what is in the buffer, while the engine works (user_wire_limit is 13 GB of 16); an expert that was used less than 250 ms ago is not held (two thirds of those come and go). `munlock` before `msync(MS_INVALIDATE)`.
  Next to such a program, 8 GB: 30B 31.4 tokens/s (2.1.0: 2.2), Qwen4 6.6. Nothing is held five minutes after the last pass.
* **When does macOS want memory back?** `kern.memorystatus_vm_pressure_level` rises when pages that are neither held nor packed get fewer than those of the packer. Held pages make this come earlier. Then the engine holds half as many, so that the system can
  take the others, and gives back an eighth per second as long as the level is up. `scarce.cpp`, `eat.cpp`, `level.cpp`, `watch8.py`.
* **Two short cuts in a row** (taking back tokens twice within 32 of them) could leave a wrong state in kind 4: `reach` in `flow.hpp`. Found with `wander` over 230 random histories, not by the test suite; it is in the tests now.

## Reading pictures: candidates (Dec 24, web search only, nothing tried)

| model | size | licence | score as reported |
|---|---|---|---|
| DeepSeek-OCR 2 (arXiv 2601.20552) | SAM compressor 80 M + encoder from Qwen2-0.5B 500 M + decoder with experts 3 B, 500 M in use; 256 to 1,120 tokens for a page | not checked | 91.1 on OmniDocBench 1.5 |
| GLM-OCR | .9 B | MIT | 94.6 on OmniDocBench 1.5 |
| PaddleOCR-VL-1.6 | .9 B, with a second model for the layout | Apache-2.0 | 96.3 on OmniDocBench 1.6 |
| LightOnOCR-2-1B | 1 B | Apache-2.0 | 83.2 on olmOCR-Bench |

The decoder of DeepSeek-OCR has experts and a plain attention, so it is near to kind 2. The two parts that see are new work for the engine: windows of attention, two-dimensional positions, convolutions.

## V4 with little memory, on Linux (Dec 24, 21:37 to 22:13 UTC)

* Colab machine without a GPU, 8 threads of an EPYC 7B12, 55 GB, disk 230 to 250 MB/s for one reader at random places. `bits` with 24 GB: fe868e8b1a454c4d, 434
  tokens in 938 s. `open.py`, 2 questions, 32 tokens each: 24 / 16 / 8 / 4 GB: 3.9 / 3.2 / 3.6 / 4.2 s per token, first token 69 / 55 / 53 / 46 s. More memory does
  not help within two short answers: opening leaves the buffer empty, and the answers end before the experts repeat.
* **4 GB work**: VmHWM 3.997 GB, all of it anonymous. Always needed are 3.3 GB, so .7 GB are left for experts: about 70 of 11,008.
* On Linux there is more than the limit: after 16 tokens 2.2 GB of the file are in the cache of the system, after 64 tokens 2.6 GB. Probably read-ahead past the
  end of an expert, which `POSIX_FADV_DONTNEED` for the range does not reach. The system takes it back when it needs it. To try for 3.1: `POSIX_FADV_RANDOM` for
  the descriptor that reads experts, or `O_DIRECT` (frames begin at multiples of 16 KB already). Measure the speed with a fast disk, too.

## A fault that only GitHub's machines showed (Dec 24, 22:18 UTC)

`test_network` failed once on ubuntu-24.04 with g++: the connection was back, and the next pass still ended with "(52) Empty reply from server". Two readers of
the buffer wait for the network. When it fails both hear of it; the first one ends the pass, and the second one, if it wakes up late, wrote the old error into the
next pass. With a reader that is 30 ms late on purpose: 163 of 175 rounds wrong, after the correction 0 of 58. The store now counts passes, and an error of an
older pass makes the reader ask again. Way to look for such things: 404 instead of a dead connection, it fails at once and hundreds of rounds take seconds.

## Three faults that the picture for the front page showed (Dec 24, 23:25)

* **Qwen4 stopped after its thoughts.** Its tokenizer marks `<think>` and `</think>` as special, that of Qwen3 does not. A special token ends an answer here, so
  the page, which lets the model think at first, showed thoughts and nothing else. All quality and speed tests of Qwen4 had asked for answers without
  thoughts, and the synthetic model of the server tests marked the two as ordinary text. Now they are text in every file, whatever the tokenizer says, and the
  synthetic models mark them as Qwen4 does. Lesson: look at one whole answer of every new model in the real page before anything is written about it.
* The panel showed NaN tokens per second: two questions for the numbers within the same millisecond, 0 / 0.
* The page knew only the kind "large", not "deep" and "hybrid": the limit read "no limit" where the program chooses half of the memory.

Qwen4 also runs with less than the 3 GB that the texts named as the least: 5.5 tokens per second with 2 GB, 1.5 with 1 GB. Below about 1.3 GB the weights that
every token needs do not fit: 1.4 GB are read for every token. The engine accepts limits from 384 MB (1.2 tokens per second for a short answer).
Idea for 3.1: at 1 GB the attention, the recurrence and the routers could get the memory first, the experts only what remains, or fewer rows per pass.

## 3.0.1: tables, and what a real conversation showed (Dec 25, 00:30)

* The first long conversation of a user in the app (a spreadsheet with a quiz, Qwen4) showed three faults of tables: no blank line between a line of text and the
  table (Qwen4 writes that often) left it as text; `overflow-wrap: anywhere` of the text is inherited by the cells, and an automatic table layout then makes
  columns one letter wide; the last row's line and `---` right below looked like an empty row. The page had tests for tables, but only with blank lines, and
  nobody had looked at a table with nine columns. The check that finds it: one `Range` per word of every cell, more than one line box means broken (24 before, 0 after).
* The README's example for curl had no `Content-Type` and got HTTP 415. Idea for 3.1: a test that takes the examples out of both READMEs and runs them.
* `test_pressure` failed once on GitHub's Intel Mac (6,804,480 held, less than 5,783,859 wanted), and passed twice with the same code. `zd_press` moves the clock of
  the store by itself, but the real watcher goes on next to it; on a machine that needs 936 s for the tests it may report "no pressure" in between. For 3.1:
  the watcher should rest after the first call of `zd_press`.
* GitHub had no Mac with an Apple chip for two hours ("not acquired by Runner"): such a job counts as cancelled, and the whole run as failed.
* Not cleaned up on the Mac: `ZeroDRAM-v0.9.2-Quantum.zip` cannot be made online-only while iCloud is busy.

## 3.1: long texts are read faster (Dec 25, 01:30 to 03:46)

Text of 3,485 tokens, Qwen4 35B, MacBook Air M4, time until the first token of the answer. Stop watches in 3.0.1 with 8.59 GB: attention and recurrence 45 %,
experts 35 % (of which a third was waiting for the disk), n-grams 6 %.

* **Read-ahead of two layers and a fixed set of the experts used most.** A pass of 1,024 tokens wants nearly all experts of a layer. Least recently used is the
  worst rule then: a sliding window in which every expert leaves just before it is needed again. Now those that the text uses most stay, the others pass through.
  17.65 -> 15.96 s with 8.59 GB, 20.11 -> 16.65 with 4 GB, 20.7 -> 19.1 with 2 GB.
* **Attention over groups of four tokens** (`quads.hpp`): -> 13.93 s. **Recurrence in blocks** of 32 tokens, on the matrix unit where there is one: -> 13.20 s.
* The next pass of the same text is announced (`soon`): its n-grams and experts are fetched before their turn. It must have its exact size, so all passes of a
  prompt have the same.
* In turns on a warm Mac: 18.59, 19.61 (3.0.1) against 14.42, 15.12 s with 8.59 GB; 19.05 against 16.43 with 4 GB; 20.72, 20.71 against 18.51, 19.49 with 2 GB.
* `bench/document.py`, 4,131 tokens, 3.0.1 against 3.1: 21.1 -> 15.8 s with 8 GB, 23.2 -> 20.6 with 4 GB, 24.7 -> 24.4 with 2 GB. Writing is as fast as before
  (`bench/open.py`: 27.0 and 26.8 tokens per second with 8 GB, 14.9 and 15.1 with 4 GB).
* Qwen3 30B: 11.30, 10.34 against 10.31, 11.37 s with 8 GB, 13.10 against 11.11 with 4 GB, 13.12 against 13.25 with 2 GB. So nothing that is worth a word.
* Not worth it: matrix unit and NEON cores at the same time (the clock goes down as much as the work is shared); passes of 2,048 or 4,096 tokens with 2 GB
  (19.7, 19.2 against 17.5 s, and with 4 GB 18.6 against 16.4).
* **The GPU of the Mac.** Products of 7-bit and 8-bit numbers with exact sums, as the engine needs them, kernels in `gpu.mm` (not in the project): .30 trillion per
  second as whole numbers, .88 as matrices of 8 x 8 floats whose sums stay below 2^24. The matrix unit of two cores does 2.3. With perfect sharing and no costs
  for waiting the products of a long text would be a quarter faster, less than 10 % of the whole time, and the chip has one budget of heat for both. For writing,
  one token at a time, the disk and the memory decide, not the products. No.

## 3.1: conversations that never get full (Dec 25, 02:00 to 04:30)

* The notes are written as a continuation of the conversation that is already in the cache: nothing is read twice, only written (480 tokens or so).
* The wording decides. "Say that you no longer have it instead of guessing" made the model deny facts that were in the notes: 17 of 24. "What follows is your
  memory of the earlier part of this conversation": 20, and longer notes that go through the conversation in order: 22 to 23.
* Passages of old messages, word for word: 23 to 24 of 24. An old passage contradicted a later decision until the label said that the notes are right, and a
  question of the model without the reply of the user to it was misleading, so both come together now.
* Tried and taken back: passages only for words that the notes do not have. A third less waiting, but 45 instead of 48 of 48.
* **Fault, since 3.0: a question was sometimes read again from the beginning (7 to 17 s instead of 1 to 2).** Several conversations of one user begin alike. The
  scheduler took the one with most tokens in common, but those of kind 4 can only go back to the ends of their last two prompts, and that one could not. Now the
  conversation counts that needs the least reading, and `cached_tokens` says what is really used again. It hits edited questions and several answers at once, too.
* The fair test is a conversation written after all of this: 27 of 28 with notes and passages, 27 with the notes alone, 28 with the whole chat.
* Known limit: with an old long file in a compressed chat the page first asks the model for words to look for. That took 7 s with Qwen3 30B.
* **Fault, since 3.0: with a limit below 3 GB a long conversation of kind 4 failed after minutes** ("does not fit into the memory limit" at 18,900 tokens with 2 GB),
  while the page counted on 65,536. `Scheduler::fits` is the longest that has room with four states: 8,256 tokens with 1 GB, 12,384 with 2, 52,576 with 2.5, all with 3.
  With 2 GB in the app: 9,293 -> 2,868 tokens by itself, but the notes took 205 s, as it writes 4 to 5 tokens per second.
* A long chat hardly slows Qwen4 down (8.59 GB): 26 to 30 tokens per second at 840 tokens, 23 to 25 at 8,800, 20 to 24 at 28,000, 19.5 to 20 at 47,000. About 20 KB per token.
* The Intel half of the app under Rosetta gives the same answer with the real Qwen4, but it needs 35 s for what the other half does in 2.3.
* Next: marks every 8,192 tokens or so for kind 4 (30 MB each), so an edited question far back in a long chat is not read from the beginning.

## 3.2: DeepSeek V4 on a Mac with 16 GB (Dec 25, 07:20 to 11:00)

All with a part of the file (45 to 65 % of the experts, `--local`), limit 6.5 GB, one text or two, programs in `v32/`. Not the whole model.

* **Only the bytes per token count.** The SSD gives 2.2 GB/s for data that has been there for a while, and the engine gets 2.13. Data that has just been written
  comes with 3.2, in one piece or not, written fast or slowly: a file rewritten in one piece is not faster for long. Exact: 200 reads, 2.1 GB, 1.0 s per token,
  12 % of the reads are forecasts that nobody used. Products are 78 ms of it.
* Lossless: experts in tight form 0.898 of the size (3.4 ms per expert on a fast core), a reader stops in the middle of one that has become useless (`vain`).
* **Who stays in memory** (`policy.cpp`, 344 experts, reads per token): last use 161, uses with a half-life of 8 tokens (the engine) 143, 4 or 16: 144, two half-lives 141,
  with those that were nearly chosen 142, with the turn of the layers 140, with all forecasts for the next 20 layers right 137, perfect foresight 91. Nothing to gain.
* **Rules for experts that are not in memory** (`sim.py`, imagined memory): leave out below a share, the same with the rest scaled up, the best ones in memory instead,
  a margin for the scores as in zd_prefer, combinations, tilts, thresholds by layer: all on one curve, reads against divergence. In the engine the best ones instead
  below a share of 0.15 and `--prefer 1` give the same: 0.64 s, 129 reads, divergence 0.066. So no new option.
* In an answer that the model has written itself the divergence is higher than in a text (0.08 for 0.05 at 91 of 160 reads), so `--prefer` costs more than it seemed.
* Two speeds (`two.py`: a loose rule, once more with a strict one where the best next token has less than 0.9): the divergence of sure tokens is 6 to 8 times lower,
  but half of the tokens needed the second pass. 100 reads and 0.058 against 0.065 on the curve. No.
* Stand-ins for absent experts: the mean result explains 4 to 21 % of the power, linear maps of rank 8 7 to 47 %, half of the hidden units leaves 12 to 24 %. No.
* **Prompts: half of the experts serve a token or two.** Without those that have the smallest sum of shares (5, 10, 20 % of all shares; the best of the others
  take their place) 61, 48, 33 % of 95 experts per layer are left for 512 tokens, the divergence of the next 256 is 0.010, 0.016, 0.034. In the engine: 27 tokens
  13.1 -> 9.3 s and 0.011 in the 128 tokens of the answer, 64 tokens 17.5 -> 10.4 s but 0.12 at the beginning of a text.
* **The GPU of the Mac, second try** (`one.mm`): one 32-bit product for two inputs, 8 blocks for 32 threads, sums all right: 0.108 ms per expert against 0.170 with four
  fast cores and 0.585 with one, 0.100 with both (85 GB/s, the memory is the limit). An empty round trip takes 0.08 ms with a shared event, 0.16 without. For V4
  that is 3 to 5 % of a token, for prompts the matrix unit is faster (see above).

## 3.2: a GPU beside the computer (idea of the user; Dec 25, 09:50 to 12:10)

The question was how to use a GPU for a model that does not fit there without waiting for the bus all the time. Answer: move the inputs of an expert (4 KB) and its
results (16 KB), not its weights (10 MB), and let every expert be computed where it is. Branch v33, programs in `v33/`.

* **Who is on the GPU**: those with the most uses over a longer time (half-life 128 tokens and 16 x the usual share), while the memory of the computer follows the last
  tokens (half-life 8). With both half-lives at 8, or without exchanges, the disk reads 30 to 60 % more. `tiers.cpp` with a trace of the complete V4 (768 tokens of README.it.md):

  | experts in memory | on the GPU | MB from the disk per token |
  | --- | --- | --- |
  | 4.4 GB (limit 8) | - | 1,438 |
  | 7.4 GB (limit 11) | - | 1,190 |
  | 20.5 GB (limit 24) | - | 680 |
  | 20.5 GB | 11.5 GB | 435 |
  | 32 GB | - | 461 |
  | 20.5 GB | 23 GB | 291 |
  | 36 GB | 21 GB | 143 |

  So a GPU with 12 GB is worth as much as 12 GB more memory. 57 % of the uses are on the GPU, 1.6 experts move per token. Hardly anything changes with the margin (1.2 to 3),
  the half-life (64 to 256), the prior (4 to 16) or the number of moves (4 to 100 per token; 2 is a bit worse).
* **On a real one** (NVIDIA L4, PCIe 3, 12 threads of a Xeon with 2.2 GHz, disk 0.5 GB/s; `card.py`, `warm.py`, results in `v33/results.txt`): all tests right, the
  states of the complete V4 have the same checksum with and without the GPU. If everything a token needs is at hand: 197 ms without, 144 ms with 12 GB of the GPU, 136 ms with 21 GB.
  So 130 ms are not experts but the rest, which the processor does alone. On a real text 1.47 s and 71 reads, all of it waiting for this slow disk.
* The next step for PCs would be the attention on the GPU, too: 3.3 GB, and then a token takes perhaps 30 ms and the disk.
* The units of Colab were nearly gone (1.03), so there was no time for more.

## 3.2: experts that know each other, habits, forecasts that learn (Dec 26; `v32b/dna`, `v32b/hab`)

Ideas of the user: a "fingerprint" of every expert, prediction of whole groups 5 to 10 layers ahead, a profile of the person, partial downloads.

* **Which experts go together** (counts of pairs within a layer and between layers, from texts of other kinds): of the experts that a token really asks, .45 to .55 are among the
  guesses. The forecast that the engine has (the router of the next layer with the state of this one) gives .83 one layer ahead, .70 two, .61 three. Mixing both adds < .01.
  Five to ten layers ahead nothing is better than how often an expert is used.
* **Forecasts learn**: every layer keeps a running estimate of its error per expert score (mean and size) and subtracts it: .86/.75/.68. With 4 GB 14 % fewer bytes, but the same speed,
  because the bytes arrive while others are computed anyway.
* **Habits** (`MODEL.uses`, 44 KB for Qwen4): with 8 GB the first question after a start 1.30 -> .96 s, English .83 -> .81, code 1.31 -> .95. With 5 GB nothing (-9, +3, -7 %).
* Experts specialise by the kind of text, not by the person: likeness of the use (cosine) of V4 for Italian and the mean of all texts .52, English .90, code .86.
* **A profile does not make V4 smaller**: the best 60 GB of experts for a kind of text cover 68 % (English), 77 % (code) and 83 % (mathematics) of its uses. The rest would come over the network.

## 3.2: heat (Dec 26; `v32b/joule`, `v32b/cool`)

* A fast core of the M4 takes 5 W at 4 GHz, a slow one .55 W at 2.8 GHz, and needs 2.7 times less energy for the same work. The chip gets about 2.1 °C warmer per watt.
* First regulator: steps by the watts of the last seconds. It kept 6 to 7 W and still came to 62 to 65 °C, because other programs heat as well. So the engine asks the sensors now
  (IOKit, 24 places called tdie, 17 ms for all, from a thread of its own once per second). Law: watts = away + .3 (58 - hottest), away moves slowly with the same difference, steps
  follow the watts. 53 to 59 °C from the second ten seconds on, no pauses.
* **Waiting costs as much as working**: threads that wait for each other in a loop take full power. `ldaxr` + `wfe` instead: 9 % less energy for the same speed (10, 50 and 300 µs before that
  make no difference).
* A slow core gets hardly any work done when a fast one waits for it, so the shares of a pass are taken from one counter, never given out before.

## 3.2: lighter copies (Dec 26; `v32b/light`, `v32b/four`, `v32b/kinds`)

* The harm of a coarser step and its size are the same function of the bits for all experts, so a table is enough and the weights are never read twice.
* I expected a divergence of .04 to .11 for V4 at 70 to 85 GB and measured .48 to .81: the estimate added the harm of single experts, but errors of many layers grow with each other.
  Always measure a whole copy.
* Qwen4 35B at 15.4 GB: .55, with subjects .51, for texts like the counted ones .19. V4 (experts on the disk only, six texts): 85 GB .48, 70 GB .81, 60 GB 1.19, 50 GB 1.69.
  Italian suffers twice as much as the mean, and the statistics of V4's compressor had no Italian at all (its own divergence there is .18, in chats .012).
* So V4 below 104 GB needs a new compression on a GPU, with several languages among the samples: 20 to 30 units, and even then 82 GB would be about .15 and 70 GB .25.
* 250 real experts of V4 packed and unpacked: the same bytes, .898 of the size, so 102.8 GB for the whole file.

## gpt-oss (Dec 26; `oss`, branch v34)

* The experts have 4 bits (0 1 2 3 4 6 8 12 times a power of two for 32 inputs) and stay as they are. Everything else is ours. First file: divergence .086 in four texts of 160 tokens.
* **What causes it** (`parts.py`: all variants at once through the original in FP32): the first table .072 (!), inputs of the attention .026, its weights .017, inputs of the experts .010,
  keys and values .009, inputs of the second matrices .007, last table .0005.
* **The states begin at a size of 2.6 and end at 520.** The first layers hear every error in the token vectors, above all in dimensions that hardly change. A step for every dimension
  after its spread: .072 -> .008 with the same bits, .0035 with 1.6 bits more.
* **63 % of the energy of what the attention gets is constant**: a few dimensions are always far from zero. Without their mean and with steps after the spread .026 -> .004.
* All together .013.
* The real file: .0067 in the answers of 16 conversations (`check3.py`), .055 in the marks and questions before them, .023 all together. The estimate of .013 came from the ends of
  conversations, so it was too good for whole ones. A model hardly learns to expect a question, so differences there say little.
* **Who stays in memory** (`routes.py`, `policy.cpp`: 14,320 tokens, 390 of 768 experts fit): a half-life of 8 tokens gives 8.4 reads per token, LRU 8.7, 16 tokens 9.4, perfect foresight 3.4.
  Mixtures and the subject of the conversation bring nothing.
* The 4-bit numbers have an entropy of 3.78 bits, stored 4.16 with their scales (`entropy.py`): packing without loss would save 8 to 9 % and cost 5 to 6 ms of a fast core per expert. Not done.
* **Forecasts that learn** (`walk.py`, one token after the other, a fixed text): 8 GB 38.7 -> 33.2 ms and 5.8 -> 3.0 reads per token, 6 GB 84.3 -> 68.4 and 16.0 -> 10.5, 4 GB 173 -> 151 and
  35 -> 27. In **whole answers of the server** only 6 % (8 GB) and 4 % (6 GB), with 46 % and 31 % less reading: the misses come later, so the processor waits for more of them.
  Measure answers, not only tokens. What could bring more: read the sure ones earlier, not fewer.
* **The same file on a free Colab machine** without a GPU (2 cores, 12 GB): `colab.sh`, 15 minutes and the same SHA-256; on the MacBook Air 2.3 minutes. `hf download --include A B` takes B for a file name: write
  `--include` before every pattern. A `git pull` in the terminal is quick, but tmux still shows its name while the next command runs.
* The tests on GitHub took 46 minutes on the Mac with an Intel processor, 2,380 seconds of them tests. In shares (`tests/share.py`) three machines need about 20.
