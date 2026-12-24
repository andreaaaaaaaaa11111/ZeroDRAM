# The chat page and the server

```bash
zerodram serve models/qwen3-30b.zdram --memory 4000 --open
```

This starts a server for this computer only and opens its page in the browser. With a folder instead of a file, the page offers all
models in it.

## The page

It is one file inside of the program. It loads nothing from anywhere, needs no account, and works without a network. Its language is
English, or Italian if the browser prefers that.

* **The engine at work.** The panel on the right shows the memory of the whole program against its limit, and for models with experts a
  map: a row for every layer, a cell for every expert. Lit cells are in memory, the bright ones were used a moment ago. Below are the
  tokens per second, how many experts were found in memory, and what was read from the disk.
* **Limits while it runs.** One slider sets the memory limit, from the smallest that is possible to all of the computer. The answers stay
  the same, only the speed changes. For models with experts a second one goes from precise to fast (`--skip`). The longest conversation
  can be changed below. The model is opened again for that, which takes a second or two.
* **Several answers at once.** ×2 to ×4 answers to the same question share every pass over the weights and the memory of the question, so
  they take much less time than one after another. The arrows below an answer show them.
* **Branches.** Another answer or an edited question starts a new branch, and the old one stays. The engine keeps what both have in common.
* Thoughts of models that think are folded above the answer. While a long text is read, a bar shows how far the model is.
* Tables, lists, code with colours, and formulas. All of it is built as text and plain elements: whatever a model writes, it cannot run
  anything on the page, and it cannot load pictures.
* Text files can be added to a question. Conversations can be renamed, searched, saved as Markdown and deleted, or not be kept at all.
* Light and dark, on the telephone too.

Keys: Enter sends, Shift+Enter starts a line, Escape stops the answer, ↑ in an empty field edits the last question, ⌘K or Ctrl+K searches,
⇧⌘O or Ctrl+Shift+O starts a new chat.

**Where the conversations are.** The page stores them in the browser (IndexedDB), and the server stores nothing. The browser does not encrypt
them. A temporary chat is forgotten when the page is closed.

## The interface for programs

`/v1/chat/completions`, `/v1/completions` and `/v1/models` follow the OpenAI API, with streaming. Requests can also have these fields:

| field | meaning |
| --- | --- |
| `reasoning_effort` | for models that leave the choice: `none`, or nothing, answers at once, every other value begins with thoughts. Thoughts come as `reasoning_content`, apart from `content` |
| `stream_options.include_progress` | while a prompt is read: pieces with `"progress": {"done": 512, "total": 2048}` in tokens |
| `stream_options.include_usage` | the last piece has `usage`, and `zerodram` with the time to the first token and in total, passes, experts used and read, and bytes read |
| `user` | only requests with the same value use each other's cache |

And there is the engine itself:

| address | meaning |
| --- | --- |
| `GET /health` | memory, sessions and work of the engine. In `memory`, `process` is what the process takes now, and `returned` what the engine has given back of its buffer because other programs needed it |
| `GET /engine` | the same, with the model and the settings |
| `POST /engine` | changes any of `model` (a file of the folder), `memory` in bytes (0: automatic), `skip`, `threads`, `context`. The answer is that of `GET /engine` |
| `GET /engine/models` | the weight files in the folder |
| `GET /engine/experts` | one byte for each expert, layer by layer. The highest bit: in memory. The others: how many passes used it, modulo 128 |

A change ends the answers that are being written, because the model is opened again. If that fails, for example with a damaged file, the
model from before comes back and the reply says why.

## Who can use it

The server listens on this computer only. `--host` allows other computers, and then a key in `ZERODRAM_KEY` is required, which clients send as
`Authorization: Bearer …`; the page asks for it. Such a server cannot be changed from outside: `POST /engine` is refused.

Web pages of others cannot use the server: requests with a foreign `Origin` or `Host` are refused, so a page in the same browser cannot reach it, not
even with a name that suddenly points to this computer. There is no encryption of the connection. For use over a network put
a server with TLS in front of it.
