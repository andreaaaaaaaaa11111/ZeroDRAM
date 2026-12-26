# The app, the chat page and the server

They are one thing: `zerodram serve` starts a server for this computer only, its page is the chat, and ZeroDRAM.app for the Mac is a
window with that page and the program inside.

```bash
zerodram serve --open                                    # the folder of the downloads
zerodram serve models --open                             # another folder
zerodram serve qwen4-35b.zdram --memory 4000 --open      # one model at once
```

The page is one file inside of the program. It loads nothing from anywhere, needs no account, and works without a network. Its language is
English, or Italian if the browser prefers that.

## Models

The page *Models* lists those that can be downloaded, with the memory they need, compared with that of this computer, and their licence.
They come from Hugging Face, each as one file. A download can be stopped and goes on later from where it was, also after a restart. At the end
the checksum (SHA-256) of the whole file has to be the one in the program. If it is not, the damaged experts come once more; if this does not
help, the file is deleted. `zerodram get` does the same in a terminal, and both use the same folder:

* on a Mac `~/Library/Application Support/ZeroDRAM/models`,
* on Linux `~/.local/share/zerodram/models`, or below `$XDG_DATA_HOME`,
* another one with `ZERODRAM_FOLDER`.

Weight files that you put there yourself appear as well. Deleting a model on the page deletes its file.

### A part of a model is enough

Models with experts work before their file is complete. First comes what every token needs, then the experts, the ones that are used most
first. An expert that is missing when a token needs it comes from the network at once, before everything else, and is checked with its own
checksum before it is used. So the answers are the same, only slower. The page offers such a model as soon as three quarters of it are there.

In the same way a model can be used that is larger than the free disk:

```bash
zerodram get deepseek-v4-flash --disk 90000      # at most 90 GB of its 114 GB stay on the disk
zerodram chat deepseek-v4-flash
```

The same command makes a complete file smaller: the experts that this computer uses least leave the disk. In the page it is the button with
the sliders next to a model. The experts that are used least make room for those that are needed now. Without `--disk` this happens if the disk cannot take the whole file,
but at least three quarters of it; then 10 GB of the disk stay free. How slow this is depends on the network and on how much is missing:
[results](results.md#a-part-of-the-file). `zerodram get` without `--disk` completes the file later.

**A packed copy** of DeepSeek V4 has the same weights in 104 instead of 114 GB, and gives the same answers. The computer packs the experts
again while they arrive, and keeps nothing else:

```bash
zerodram get deepseek-v4-flash --light 104000
```

In the page it is the first choice behind the button with the sliders. A smaller number, or another large model, gives a lighter copy: its experts are rounded
again, and that costs more quality than it seems. The page does not offer that. How it works and what it costs: [large.md](large.md#lighter-copies).

Without a network, `--local` (or the box on the page) uses only the experts that are on the disk: the best ones of them take the place of
those that are missing. This is for emergencies. The answers get clearly worse, even if 90% of the file are there.

Until it is complete the file has the name `NAME.zdram.part`. It ends with a map of what has arrived, in units of 16 KB, and the disk only holds
those. The system must support files with holes: APFS on a Mac, ext4, XFS or Btrfs on Linux.

## Files

Up to 256 MB each: click on the paper clip, drop them on the page, or paste a picture.

| | read by |
| --- | --- |
| text, code, CSV, Markdown, JSON | the page |
| docx, xlsx, pptx, odt, ods, odp | the page: text, tables with their cells, slides |
| PDF | `zerodram-reader`. Pages that are only pictures are recognised |
| PNG, JPEG, TIFF, WebP, on a Mac also HEIC | `zerodram-reader`: text recognition, and on a Mac also codes and a few words about what the picture shows |
| doc, rtf | `zerodram-reader`, only on a Mac |

**The models cannot see.** They get the words that were recognised, marked as such, and nothing else of the picture. Click on a file to see what
the model gets. A chart, a drawing or handwriting that is hard to read stays unknown to it, and the model may guess: ask it only for what is
written there.

`zerodram-reader` is a program of its own beside `zerodram`. On a Mac it uses the text recognition of the system. The first picture after an
installation can take half a minute, because macOS prepares the recognition for the computer, the next ones less than a second. On Linux it
calls `pdftotext`, `pdftoppm` (package `poppler-utils`) and `tesseract` (`tesseract-ocr`, and a package for each language, such as
`tesseract-ocr-ita`), if they are installed. Files may come from anywhere, so on a Mac this program runs without network and can write
nothing but its cache. No file leaves the computer, and none is stored by the server.

A file counts like text: about 500 tokens per page. Files that take most of the conversation, or more than all of it, are not read as a
whole: with every question the page gives the model the passages that have most to do with it. It looks for the words of the question, and
for a few more that the model proposes after it has seen how the text begins, so a question in Italian finds its answer in an English
document. Up to 4,500 tokens go with the first question and 2,500 with each of the next ones, which leave out what was given before. The
line below the question says how many passages and which pages these are; click on it to read them. This is a search, not a reading: a
summary of a whole book, or a question about everything that is *not* in it, needs the whole text, so choose a longer conversation in the
panel of the engine if it fits. All of it happens on the page, without another model and without an index on the disk.

## The chat

* **The engine at work.** The button with the memory opens a panel: the memory of the whole program against its limit, and for models with
  experts a map: a row for every layer, a cell for every expert. Lit cells are in memory, the bright ones were used a moment ago. Below are
  the tokens per second, how many experts were found in memory, and what was read from the disk.
* **Limits while it runs.** One slider sets the memory limit, from the smallest that is possible to all of the computer. The answers stay
  the same, only the speed changes. For models with experts a second one goes from precise to fast (`--prefer`, or `--skip` if all weights are on a GPU). The longest conversation
  can be changed below. The model is opened again for that, which takes a second or two.
* **Power.** On a Mac with an Apple chip the panel also sets how much power the engine draws: *full*, *cool*, or *automatic* as in the app
  on a notebook. The engine asks the sensors of the chip for its temperature, and uses as many fast and slow cores as keep it at about 58 °C
  (automatic) or 52 °C (cool). Automatic runs at full speed until the chip is that warm. So a short answer is fast, a long one does not
  heat the computer, and there are no pauses. The answers are the same.
  [What it changes](results.md#power-and-heat).
* **Preview.** A block of code with a page in HTML or a picture in SVG has a button that shows it. It runs in a frame without a network, without
  the conversations and without access to the rest of the page.
* **Several answers at once.** ×2 to ×4 answers to the same question share every pass over the weights and the memory of the question, so
  they take much less time than one after another. The arrows below an answer show them.
* **Branches.** Another answer or an edited question starts a new branch, and the old one stays. The engine keeps what both have in common.
* **Reading ahead.** As soon as a file is there, or somebody begins to write, the model reads the file and the chat. So the answer to a document
  of 4,116 tokens began after 0.3 seconds instead of 13.6 (Qwen3-30B-A3B, MacBook Air M4), because writing the question took longer than reading.
* An answer that was stopped, or that reached its longest length, can go on.
* **Messages wait in line.** What is sent while an answer is being written waits below it and goes to the model afterwards.
* Thoughts of models that think are folded above the answer. While a long text is read, a bar shows how far the model is.
* Tables, lists, code with colours, and formulas. All of it is built as text and plain elements: whatever a model writes, it cannot run
  anything on the page, and it cannot load pictures.
* Conversations can be renamed, searched, saved as Markdown and deleted, or not be kept at all.
* Light and dark, on the telephone too.

### Long chats

There is a longest conversation, and a model needs time to read a long one again. For Qwen4 it has 65,536 tokens, about 120 pages, and with a
memory limit below 3 GB less: 12,384 with 2 GB. So a chat that gets long is compressed.

* When 70% of the room is used and nobody waits, the model writes notes: what you want, what was decided, names, numbers, dates, code that is
  in use, what is open. It has the chat in mind at that moment and only has to write, which takes half a minute to a minute with Qwen4, and
  more than three minutes with a limit of 2 GB. Then it reads the notes and the last messages ahead, so the next answer begins as quickly
  as ever.
* From then on it gets the notes and the last messages, whole. The page looks for each question into the older messages and the files among
  them, and puts what has to do with it next to the question, word for word. It begins with that while you write: then the first word of the
  answer came after 0.7 seconds, and after 2.3 when the question was pasted and sent at once.
* Nothing is deleted. You see the whole chat. A line shows where it was compressed; a click on it opens the notes, and there it can be undone.
  A branch from before that line still has all of its messages.
* If you write while the model makes notes, your question goes first, unless there is no room for it.
* The ring below the text shows how much of the room is used. A click on it shows by what: instructions, notes, files, your messages, answers.
  There is also a button to compress at once, and at how much the page does it by itself, or never.

![A compressed chat, and the panel behind the ring](room.jpg)

How much does the model remember after that? Qwen4 35B, invented conversations with 14 questions each, then questions about names, numbers and
decisions in them:

| conversation | tokens before | after | right with all messages | with the notes and the passages | with the notes alone |
| --- | --- | --- | --- | --- | --- |
| renovating a flat, in Italian | 4,809 | 1,670 | 24 of 24 | 24 of 24 | 22 of 24 |
| moving a database, in English | 4,520 | 1,783 | 24 of 24 | 24 of 24 | 23 of 24 |
| both in one, compressed twice | 9,312 | 3,416 | 48 of 48 | 48 of 48 | 45 of 48 |
| opening a shop, in Italian | 4,368 | 2,057 | 28 of 28 | 27 of 28 | 27 of 28 |

The words for the notes and the search for passages were improved with the first two, so only the last one is a fair test: it was written
after that. The mistake there was already in the chat: asked for the markup, it named the factor in the code that it had written instead of the 220% that it had been told.

Notes are never complete. Moods, wordings and side remarks are lost first, and a small model writes worse notes than a large one. If every word
counts, switch it off and choose a longer conversation in the panel of the engine.

Keys: Enter sends, Shift+Enter starts a line, Escape stops the answer, ↑ in an empty field edits the last question, ⌘K or Ctrl+K searches,
⇧⌘O or Ctrl+Shift+O starts a new chat.

**Where the conversations are.** The page stores them in the browser (IndexedDB), and the server stores nothing. The browser does not encrypt
them. A temporary chat is forgotten when the page is closed.

## The interface for programs

`/v1/chat/completions`, `/v1/completions` and `/v1/models` follow the OpenAI API, with streaming. Requests can also have these fields:

| field | meaning |
| --- | --- |
| `max_tokens: 0` | the prompt is only read. The next request that begins like it finds this in the cache, and the page uses that to read ahead |
| `continue_final_message` | `true`: the last message, by the assistant, is the beginning of the answer, and it goes on from there |
| `reasoning_effort` | for models that leave the choice: `none`, or nothing, answers at once, every other value begins with thoughts. Thoughts come as `reasoning_content`, apart from `content` |
| `thinking_budget` | after so many tokens of thoughts the engine ends them, at the end of a line if one comes soon, and the model writes its answer. 0: no limit |
| `emoji` | `false`: the engine leaves out tokens with emojis, except for those that the messages of the user have |
| `stream_options.include_progress` | while a prompt is read: pieces with `"progress": {"done": 512, "total": 2048}` in tokens |
| `stream_options.include_usage` | the last piece has `usage`, and `zerodram` with the time to the first token and in total, passes, experts used and read, and bytes read |
| `user` | only requests with the same value use each other's cache |

And there is the engine itself:

| address | meaning |
| --- | --- |
| `GET /health` | memory, sessions and work of the engine. In `memory`, `process` is what the process takes now, and `returned` what the engine has given back of its buffer because other programs needed it |
| `GET /engine` | the same, with the model and the settings. `context`: the longest conversation in tokens, `longest`: the longest that the model and the memory allow |
| `POST /engine` | changes any of `model` (a file of the folder), `memory` in bytes (0: automatic), `prefer`, `skip`, `threads`, `context`, `power` (`full`, `auto`, `cool`). The answer is that of `GET /engine` |
| `GET /engine/models` | the weight files in the folder |
| `GET /library` | the models that can be downloaded, the folder, its free space, and how far the downloads are. `copy`: this is a lighter copy with so many bytes, and `kinds` is what it is for |
| `POST /library` | `{"get": "qwen3-30b"}` begins a download or goes on with it, with `"disk"` at most so many bytes stay on the disk. `{"light": "deepseek-v4-flash", "bytes": 104000000000}` makes a [packed or lighter copy](large.md#lighter-copies), with `"kinds": ["it", "code"]` for these texts. `{"stop": …}` stops both, `{"remove": "qwen3-30b.zdram"}` deletes the file |
| `GET /view` | the empty frame for previews |
| `POST /read` | the text of the document or picture in the body. The header `X-Name` has the name of the file, encoded as in an address. The answer is a line of JSON for each page, as soon as it is read: `{"page": 1, "pages": 3, "text": "…", "seen": true}`, with `seen` if the text was recognised in a picture |
| `POST /engine/tokens` | how many tokens texts have: `{"texts": ["…", "…"]}` gives `{"tokens": [12, 7]}`. With `messages`, as for a chat, also `prompt_tokens`, the whole conversation as the model gets it |
| `GET /engine/experts` | one byte for each expert, layer by layer. The highest bit: in memory. The others: how many passes used it, modulo 128 |

A change ends the answers that are being written, because the model is opened again. If that fails, for example with a damaged file, the
model from before comes back and the reply says why.

A program that starts the server can pass `--tied`: the server then ends when its standard input ends, so it never outlives the program.

## Who can use it

The server listens on this computer only. `--host` allows other computers, and then a key in `ZERODRAM_KEY` is required, which clients send as
`Authorization: Bearer …`; the page asks for it. Such a server cannot be changed from outside: `POST /engine` and `POST /library` are refused.
The app always sets a key, new at every start, so that other programs and users of the computer cannot use its server.

Web pages of others cannot use the server: requests with a foreign `Origin` or `Host` are refused, so a page in the same browser cannot reach it, not
even with a name that suddenly points to this computer. There is no encryption of the connection. For use over a network put
a server with TLS in front of it.
