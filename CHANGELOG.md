# Changes

Weight files of an older version have to be made again: every version up to 1.0 changed the format. The engine refuses files of another
format with a message.

## 3.3.0

* **gpt-oss-20b by OpenAI**, 20.9 billion weights in 11.5 GB. Its experts are those of the original, bit by bit, and in the answers of 16 conversations it
  predicts the texts as well as the original: the most likely token is the same for 97%. It thinks first or answers at once.
  With a limit of 8 GB it writes 31 tokens per second on a MacBook Air, with 6 GB 13. [Results](docs/results.md#gpt-oss-20b).
* **Its file can be made on any computer**, in minutes and without a GPU: `large/gptoss.py`. It should also work for gpt-oss-120b, but that has not
  been tried.
* **Answers are not cut any more.** The page had a limit of 4,096 tokens, and thoughts counted: long ones left nothing for the answer. Now there is no limit for
  the answer, and thoughts have one of their own. After 1,000 tokens, or 8,000 if you choose *in depth*, the engine ends them with the line, and the model answers.
  Programs say `thinking_budget`, on the command line it is `--thoughts`.
* **No emojis**, unless you write or ask for one: where the model wants an emoji, the best other token follows. A switch in the settings brings them back.
  Programs say `"emoji": false`, on the command line it is `--no-emoji`.
* `run` and `chat` have no limit of 1,024 tokens any more, except with `--raw`.
* **Forecasts learn from their errors with all models that have experts**, now also with Qwen3-30B and gpt-oss. gpt-oss then
  reads 46% less from the disk with 8 GB and 31% less with 6 GB. Its answers come 4 to 6% faster. Qwen3-30B has not been measured again.
* `bench/open.py --pause` waits between the questions, so a computer without a fan does not get hot.
* Corrected: if a lighter copy was interrupted between its last byte and its new name, the program crashed when it should go on.

## 3.2.0

* **DeepSeek V4 in 104 instead of 114 GB,** with the same weights and the same answers: `zerodram get deepseek-v4-flash --light 104000`, or a click in the
  list of models. Your computer packs its experts better while they arrive.
* **Still lighter copies**, for experiments: `zerodram get NAME --light MB --for it,en,code` rounds the experts again that the chosen kinds of texts hardly
  ask for, while the original comes from the network. That costs more quality than we had hoped, so the page does not offer it.
  [What it costs](docs/large.md#lighter-copies).
* **A cool Mac without pauses.** `--power auto` keeps the hottest place of the chip at 58 °C, `cool` at 52: the engine asks the sensors, measures its own
  power, and uses as many fast and slow cores as that allows. The app does so by itself on a notebook. On a MacBook Air without a fan Qwen4 then
  writes 26 tokens per second at first and 17.6 on average over two minutes, never above 58 °C; at full power it is 30 at 76 °C. The answers are the
  same, bit for bit. [Power and heat](docs/results.md#power-and-heat).
* **Threads that wait for each other let their cores sleep.** That saves 9% of the energy, at the same speed.
* **It gets to know what you do.** A small file next to a model remembers how often this computer has used every expert, and nothing about the texts. The
  experts of your own subjects are in memory first: with 8 GB the first word of Qwen4 comes after 0.96 instead of 1.30 seconds. With 4 or
  5 GB there is hardly a difference.
* **The engine wastes less time.** Its threads wait less for each other: with 8 GB one pass of Qwen4 takes 27.5 instead of 30.3 milliseconds, and the
  choice of the token 3.7 instead of 3.9.
* **Forecasts learn from their errors.** Every layer finds out by how much its forecasts of the next experts usually miss, corrects them, and
  reads early only what is sure enough. With 4 GB Qwen4 reads 14% less from the disk, at the same speed.
* **A complete model can give back room on the disk.** With `get NAME --disk MB`, or in the page, the experts that are used least leave the disk. They
  come back from the network when an answer needs them.
* **Packed experts.** The same weights in 8 to 11% fewer bytes, without changing any: `python -m zerodram repack`, both ways. Expert by expert the engine
  unpacks them while the rest is on its way from the disk. For DeepSeek V4 and on slow disks that is a gain. Qwen4 on a Mac does not get faster by it, so its
  file stays as it is.
* **NVIDIA GPUs help with Qwen4 and DeepSeek V4.** The experts that are used most stay on the card and are computed there, and only their inputs and results
  travel. When all that a token needs is at hand, an L4 with 12 GB for experts brings a token of DeepSeek V4 from 197 to 144 milliseconds. Otherwise the
  room on the card counts like more memory. The answers are the same, bit for bit.
* **Downloads wait for the network.** When it is away for some minutes, a download goes on by itself afterwards, also while a model is used that
  is not complete yet.
* **A preview of pages and pictures.** Next to HTML and SVG in an answer there is a button that shows the result, in a frame that can reach neither the
  chat nor the network.
* `bench/power.py` and `bench/heat.m` measure energy, speed and temperature, for everybody with a Mac.

## 3.1.0

* **Chats never get full.** When a chat has used 70% of its room, the model writes notes about the old messages, by itself and while nobody
  waits. Then it goes on with the notes and the last messages. What a question needs of the old messages, or of the files among them, comes
  back word for word. You still see everything, can read the notes, and can undo it. In a chat that was not used to tune this, Qwen4 35B
  then answered 27 of 28 questions about names, numbers and decisions right, and 28 with the whole chat, see
  [server.md](docs/server.md#long-chats).
* **What takes the room.** A ring below the text shows how full the chat is. Behind it are the tokens of the instructions, the notes, the
  files, your messages and the answers, a button to compress at once, and at how much the page does it by itself, or never.
* **Messages wait in line.** What you send while an answer is being written goes to the model afterwards.
* **Qwen4 reads long texts faster:** 4,131 tokens in 15.8 instead of 21.1 seconds with 8 GB, and in 20.6 instead of 23.2 with 4 GB. With 2 GB
  the disk decides, and little changes. The answers are the same, bit for bit. Experts are read two layers ahead, those
  that a text uses most stay in the buffer from one part of it to the next, and the rows of the table for word sequences are fetched before
  their turn. The attention scores four tokens at once, and on Apple chips from the M4 on the matrix unit also computes the recurrences.
* **Corrected:** Qwen4 sometimes read a whole chat again from the beginning, 7 to 17 seconds instead of 1 to 2. It happened after edited
  questions and other branches: of several conversations that begin alike the engine took the one with most in common, although that one
  could not go back to the place. `cached_tokens` now counts only what is really used again.
* **Corrected:** With a limit below 3 GB a long conversation of Qwen4 ended with an error after it had been read for minutes, because its
  states did not fit. Now the server knows how long one can be (12,384 tokens with 2 GB), says so at once, and the page compresses before.
* `POST /engine/tokens` counts the tokens of texts and conversations, for programs. `longest` in `GET /engine`: the longest conversation that
  the model and the memory allow.

## 3.0.1

* **Tables in the chat page.** A table right below a line of text, a list or a quote is a table now, no longer the text with its bars. Words and numbers in
  narrow columns are not broken in the middle any more; a table that needs more room can be moved sideways. The line under the last row is gone, which
  together with a rule below it looked like an empty row.

## 3.0.0

* **Qwen4-35B-A3B**, in 17.8 GB instead of 114: 76.9% of 489 questions, 77.7% for the original. With a limit of 8 GB it
  writes 21 to 25 tokens per second on a MacBook Air, 15 with 4 GB, 11 with 3 GB, 5.5 with 2 GB, and 1.5 with 1 GB.
* **DeepSeek-V4-Flash, 284 billion parameters**, in 114 GB instead of 167: 83.1% of right answers in an exam of 498 questions, 84.9% for the
  original. It ran with a limit of 4 GB, at 4.2 seconds for a token from a slow disk, and with the whole file in memory at 0.23 seconds.
* **An app for the Mac**, for Apple chips and Intel: `ZeroDRAM.app` has the engine, the chat page and a list of models inside. It downloads
  a model, goes on after an interruption, checks the file and opens it. [docs/server.md](docs/server.md) describes it. `zerodram get` does the
  same in a terminal, on Linux too, and `./app.sh` makes the app from the source.
* **Files.** Drop a PDF, a scan, a picture, or a document from Word, Excel, PowerPoint or LibreOffice on the page. The words are read out of
  it on this computer, with the text recognition of macOS or with Tesseract, and the page shows what the model gets to read.
* **Files that are longer than the conversation.** With every question go the passages that have most to do with it, and the page shows which
  ones. The model proposes more words to look for, also in the language of the file.
* **Answers read aloud** with the voices of the computer, and the address for other programs in the panel of the engine.
* **The models are on [Hugging Face](https://huggingface.co/dgjy)**, ready to use: Qwen4 35B, DeepSeek V4 Flash, Qwen3 30B, DeepSeek R1 8B,
  Nemotron Cascade 8B and SmolLM2.
* The library knows two more kinds of large files. Format 8 is for the layers of DeepSeek V4: short keys that are values at the same time,
  groups of older tokens, an index that chooses among them, four mixed states, and experts by table. Format 9 is for those of Qwen4:
  recurrences, an attention that chooses 2,048 tokens, and a table for the last two or three tokens. The arithmetic is as strict as everywhere:
  every processor, thread count and limit gives the same bits. `large/deepseek.py` and `large/qwen4.py` make such files from the published
  weights.
* **A model answers before its file is complete.** What is missing comes from the network when it is needed, and stays. On a disk that is
  too small for the file, a part of it is enough, slowly.
* **The first word comes sooner.** The model reads files and the chat while the question is still being written: with a document of 4,116
  tokens the first word came 0.3 seconds after the question instead of 16.5. And long prompts take less time: if the same document comes
  together with the question, it takes 13.6 seconds.
* **Qwen3-30B-A3B writes faster**: 30 to 40 tokens per second instead of 22 to 27 with a limit of 8 GB, measured in turns, 18 to 19 instead
  of 15 to 16 with 4 GB, 6.9 instead of 6.4 with 2 GB, and 2.9 instead of 2.5 with 1 GB. None of this changes a bit of the results:
  * Weights that stay in memory were multiplied in pieces of 512 KB, as if they came from the disk, and all threads waited for each
    other after every piece. Now neighbours are one piece, and the routers and the last matrix are split better, too.
  * The kernels for packed weights got one instruction in place of three for the bits that a block does not store. Small models profit
    most: with one thread the plain compact files need 21% less time for a token.
  * The part of the limit that long prompts need, up to 180 MB, holds experts as long as there is no long prompt. With 4 GB the disk has
    to read 11% less for a token.
  * After long texts the matrix unit of Apple chips does the attention of single tokens, too: 28 ms for a token after 4,096 others instead
    of 35.
  * On a Mac the experts in memory are pages of the file now, not copies. macOS keeps a third of its memory for such pages and packs the
    memory of programs instead, so with other programs open the engine often had much less than its limit, and got slower.
* **Backups, downloads and searches slow it down much less.** They fill the memory of a Mac with pages of files, and these pushed the
  experts out. Now the system holds the experts while the engine works. Next to a program that reads 2 GB per second, Qwen3-30B-A3B writes
  16 to 31 tokens per second with a limit of 8 GB, and version 2.1 wrote 2.2 to 2.4. If a program needs the memory itself, it still gets it.
* **The group in memory**, a new option for computers with little memory (`--prefer 1`, or the slider in the panel of the engine): a token takes
  the experts that are there already, unless another one is clearly better. With a limit of 4 GB Qwen3-30B-A3B writes 28 tokens per second
  like that instead of 19, and Qwen4-35B-A3B 21 instead of 15. This changes the answers a bit, so it is off at
  first. [docs/large.md](docs/large.md#the-group-in-memory)
* An answer that was cut off can go on (`continue_final_message`), and the page has a button for it. `max_tokens: 0` only reads a prompt.
* The number `process` contains the pages of the weight file that the engine keeps in memory, which a Mac does not count for a process.
* **Fixed:** when the model was changed while answers were being written, the server could free the old one a moment too early.

## 2.1.0

* **A chat page** inside of the program: `zerodram serve … --open`. It shows the engine at work, with a map of the experts in memory, and
  changes the memory limit and the model while it runs. Up to four answers at once share the work, answers and questions can branch, and
  thoughts, code, tables and formulas are shown as such. It needs no network, and conversations stay in the browser.
  [docs/server.md](docs/server.md) describes the page and the server.
* **Fixed: on a Mac, large models took more memory than `--memory` allows.** The engine gave back the memory of experts that had to
  leave, but macOS kept it without counting it for the process. After three answers with a limit of 2 GB the program reported 1.8 GB,
  and the computer missed 8.3 GB. With 8 GB it ran out of memory after some answers and got slower. Now this memory really returns:
  1.7 GB are missing with a limit of 2 GB, and at most 7.4 GB with 8. Small models and Linux did not have this problem.
* **Other programs come first.** When the system runs short of memory, the buffer for experts gives a part back, and it grows again when
  there is room. The limit is still the upper end.
* **Models and limits can be changed without a new start**, with the page or with `POST /engine`. `zerodram serve` also takes a folder.
* **DeepSeek-R1-0528-Qwen3-8B and Nemotron-Cascade-8B by NVIDIA**, two models that think before they answer, in 3.6 and 4.3 GB
  instead of 16.4. Their chat formats and longer positions (YaRN) are parts of the files.
* **Thoughts.** The terminal shows them in grey, the server sends them as `reasoning_content`. For models that leave the choice there are
  `--think` and `reasoning_effort`.
* **A head start.** While nobody asks anything, the engine reads the experts ahead that most texts need. The weight files of large models
  say how often each one is used (format 7). Files of 2.0 still work, without this.
* The server reports how far it is with a long prompt, and what an answer took.
* **Fixed: the compressor rounded small scales too much.** The files keep the scales of the inputs and of the columns in half precision.
  It has few steps for numbers below 0.00006, and real models have many of those. Now a common factor brings them into the range where
  half precision is exact. The format and the engine are the same, files that are made again are better: the divergence from the original
  falls from 0.122 to 0.096 for DeepSeek-R1-0528-Qwen3-8B, from 0.275 to 0.169 for Nemotron-Cascade-8B, and from 0.055 to 0.054 for
  Qwen3-30B-A3B.
* **The compressor for large models** also takes models without experts that have a few tokens with very large states, like the first
  one of a text: the error of a token counts in proportion to its state. A matrix whose numbers leave the range is rounded again with
  larger steps.

## 2.0.0

* **Large models.** The engine runs Qwen3-30B-A3B-Instruct, a model with 30 billion parameters, from a file of 10.7 GB, and with
  `--memory` in much less memory than that: 200 MB is enough, with 4 GB it writes 15.3 tokens per second on a
  MacBook Air M4. Most of these parameters belong to experts, of which a token needs few. They are read from the disk
  when a token needs them, the next ones are foreseen, and the memory goes to those that are used most. Models of the
  same family without experts work, too. [docs/large.md](docs/large.md) explains it.
* **A file format for one to three bits per weight** (kind 2). Every block of 128 weights has a width and a step of its own, or is not
  stored at all. Existing files keep their format and their results.
* **NVIDIA GPUs** (`--gpu`), for large models. The weights stay packed in the memory of the GPU, `--gpu-memory` limits it, and the
  results have the same bits as those of the CPU.
* **x86-64.** The engine runs on processors with AVX2, and faster on those with AVX-VNNI or AVX-512. The bits are those of arm64.
* `--skip X` leaves out experts whose share of the result is below X. This is faster and the only option that changes answers.
* The tokenizer and the chat format of Qwen.
* With `--memory` the conversations of large models stay in memory while the limit has room for them, in place of the experts that are
  used least.
* Without `--memory`, a file that is larger than half of the memory of the computer gets a limit of that half.
* The structure of `zd_info` has more numbers, so programs that use the C interface must be compiled again.

## 1.1.0

* **Guesses form a tree.** A pass can check alternatives for the next tokens and what follows each of them. The rows of a pass see
  only their own way, and one way is kept without another pass (`zd_run_tree` and `zd_keep` in C, `Session.tree` and `Session.keep` in
  Python).
* The table of likely next tokens knows up to four tokens for a context. The format of the file is the same: tables of 1.0 work, but
  a new one guesses more often right. If a memory limit leaves room for the table, it stays in memory. With the smallest limit the
  tree and this table save 8% to 18% of the passes. Answers do not change.
* **Less memory.** The selection of the token keeps far fewer candidates, and a pass keeps its buffers and copies nothing.
* **Threads suit processors with fast and slow cores.** A step waits for its blocks instead of its threads, and slow cores leave the
  last blocks to fast ones. More than four threads now help, also while other programs are busy. The number of threads follows from the
  computer and the memory limit, unless `--threads` gives one.
* **The right number of guesses.** The scheduler also counts the time for the choice of a token. In memory it looks a row up only
  when it needs or expects to need it, and starts with an estimate for passes that it has not measured yet. A draft model writes only
  where that is faster than the other guesses.
* **Faster.** Softmax, normalisation and the matrix kernels of compact files need fewer steps, and without a limit a pass takes up to
  1,024 tokens of a prompt. The last bits of the results of compact files differ from 1.0, their quality is the same. Results of
  exact files do not change.
* Together, measured with the eight files in `docs/results.md`: whole answers come 18% to 47% faster than from 1.0.0 without a limit,
  and 12% to 25% faster with the smallest one, with 3% to 21% less memory at the peak.
* `bench/` measures disk reads and the energy of the processor cores, and compares speed, memory and quality with llama.cpp.
* `run --json` and the report of the server count the guesses of the draft model separately.
* The library can be found by programs that link to it on macOS: its name was a relative path.
* Linux: the tests pass with GCC and Clang, the results are those of macOS bit for bit (`bench/bits.py` prints a digest), and files open
  15 times faster than before, because the checksum uses the instructions of the CPU there, too. With a limit the program knows its peak.
* The tests compare the sampling with a second implementation of its rules.

## 1.0.0

* **Conversations of exact files take less than half the memory.** Their cache keeps the integers behind the keys and values, with the
  bits they need, instead of FP32 numbers. Nothing is lost: all results are the same bits. With `--memory` this cache also leaves
  memory for the encrypted temporary file, which only compact files could do before.
* **A table of likely next tokens** can be a part of the weight file (`python -m zerodram guesses`). A model makes it alone, from text that
  it writes itself. It costs no memory and saves about a quarter of the passes for new text. Answers do not change.
* Passes with two to eight tokens and the selection for up to four use packed weights too. They were up to two times slower before, and
  guesses make them frequent.
* Weight file format 5: the numbers of a panel lie next to its weights and are read with them, so less of the file stays in memory.
* `python -m zerodram repack` turns the two storages of a compact file into each other. `samples` lets a model write its own
  calibration chats, including the questions. `tools/make.sh` makes all weight files from public sources, with checksums.
* Repaired: `python -m zerodram convert` stopped with a TypeError in 0.9.9 when a name was given.
* Repaired: the base of the rotary embedding was an option with the value of the small models. It now comes from the source file.
* All code was formatted and rewritten in plain steps. The documents describe the present state.

## 0.9.9

* **Compact files**: integers with a step in proportion to the harm of their error, error feedback, and a trellis code. The 135M model
  takes 65 MB instead of 135 MB and is closer to the original than the INT8 export.
* **`--memory`**: weights that do not fit are read again in every pass; conversations go to an encrypted temporary file.
* **One program without dependencies**: chat, single answers, an OpenAI-style server, measurements. A weight file is one file with
  checksum and tokenizer.
* A pass unpacks one panel of 32 columns per thread instead of half a layer. The working space no longer depends on the size of a
  layer: for the shape of a 1.7B model 58 MB became less than 2 MB.
* `--draft MODEL`: a small model writes ahead and the large one checks many tokens in one pass. Both use the same random numbers, so
  the small one is right more often, also with a temperature.
* The number of guesses follows from the measured time of passes.

## 0.9.8

A new engine and a new weight file, as a library. Results are those of 0.9.7, bit for bit.

* Every block of 4 × 32 weights is stored with the bits that it needs and unpacked just before its use.
* All rows of a prompt share the steps of a layer, up to 512 at a time.
* Certified selection: the best tokens without computing 49,152 scores, proven equal to the full evaluation.
* Results of a token do not depend on how a prompt is split or on the company in a pass (`ZD_ROW`), or are those of the original export
  with one scale for the whole prompt (`ZD_PROMPT`).

Versions up to 0.9.7 were research code with a macOS application and are not a part of this repository.
