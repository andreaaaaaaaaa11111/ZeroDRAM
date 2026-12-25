"""python -m zerodram: makes weight files. The program `zerodram` uses them.

  convert  SOURCE.onnx OUT.zdram       exact file: an INT8 model of Hugging Face, every integer unchanged
  samples  MODEL.zdram OUT.npy [TEXT]  rows of tokens for compress, from text files and from chats that the model writes
  compress SOURCE OUT.zdram --samples ROWS.npy
                                       compact file: smaller, not identical. SOURCE: .gguf (Q8_0, F16, F32) or .onnx
  repack   MODEL.zdram OUT.zdram       the same compact or large file in the other storage, every number unchanged
  guesses  MODEL.zdram OUT.zdram       adds a table of likely next tokens: more tokens per pass, the same answers"""
import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np


def log_from(start):
    return lambda *x: print(f'{time.time() - start:6.0f} s', *x, file=sys.stderr, flush=True)


def tokenizer(args):
    from . import text
    path = Path(args.tokenizer or Path(args.source).with_name('tokenizer.json'))
    if path.exists():
        return text.from_json(path, args.tokenizer_config)
    if args.tokenizer:
        raise SystemExit(f'{path} does not exist')
    if args.source.endswith('.gguf'):
        from .teacher import metadata
        return text.from_gguf(metadata(args.source))
    print('no tokenizer.json next to the source: the file will work from Python only', file=sys.stderr)


def note(args):
    items = dict(source=args.name or Path(args.source).name, license=args.license, origin=args.origin)
    return {k: v for k, v in items.items() if v}


def convert(args):
    from .convert import convert as make
    result = make(args.source, args.out, args.positions, not args.plain, tokenizer(args), note(args))
    print(json.dumps(result))


def samples(args):
    from . import Model, chats
    rng, length, rows = np.random.default_rng(args.seed), args.length + 1, []
    with Model(args.model) as m:
        for path in args.text:
            ids = m.encode(Path(path).read_text(errors='replace'))
            windows = [ids[a:a + length] for a in range(0, len(ids) - length + 1, length)]
            rows += [windows[i] for i in rng.permutation(len(windows))[:args.windows]]
        if args.chats:
            ask = [x for x in Path(args.prompts).read_text().splitlines() if x.strip()] if args.prompts else ()
            rows += list(chats.write(m, args.chats, length, ask, (1.,), args.seed, log=log_from(time.time())))
    if not rows:
        raise SystemExit('nothing to write: name text files, or use --chats')
    rows = np.array(rows, 'i4')[rng.permutation(len(rows))]
    np.save(args.out, rows)
    print(json.dumps(dict(rows=len(rows), tokens=int(rows.size))))


def compress(args):
    from .compress import build
    from .teacher import load
    log = log_from(time.time())
    text, model = tokenizer(args), load(args.source)
    rows = np.load(args.samples)[:, :-1]
    if rows.ndim != 2 or len(rows) < 64:
        raise SystemExit('at least 64 rows of samples are needed, 1000 and more are better')
    size = build(args.out, model, rows, args.layers, args.table, args.cache, small=not args.plain,
                 positions=args.positions, text=text, note=dict(kind='compact', **note(args)), log=log)
    print(json.dumps(dict(bytes=size)))


def repack(args):
    from .convert import HEADER, read_compact, write_compact
    with open(args.model, 'rb') as f:
        if struct.unpack_from(HEADER, f.read(4096))[2] > 1:
            from .large import repack as other
            return print(json.dumps(dict(bytes=other(args.model, args.out, not args.plain))))
    from .guesses import attach, section_of
    model, positions, text, info = read_compact(args.model)
    size = write_compact(args.out, model, positions, not args.plain, text, info)
    table = section_of(args.model)
    if table:
        size = attach(args.out, args.out, table)
    print(json.dumps(dict(bytes=size)))


def guesses(args):
    from . import Model, chats
    from .guesses import attach, pack
    with Model(args.model, args.threads) as m:
        vocab = m.vocab
        if args.rows:
            rows = np.concatenate([np.load(r) for r in args.rows])
        else:
            length = min(m.positions, 513)
            rows = chats.write(m, max(1, args.tokens // length), length, log=log_from(time.time()))
    if args.save:
        np.save(args.save, rows)
    section = pack(rows, vocab, args.most)
    size, words = attach(args.model, args.out, section), int((rows >= 0).sum())
    print(json.dumps(dict(bytes=size, table=len(section), text_tokens=words)))


def main():
    p = argparse.ArgumentParser('python -m zerodram', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True, metavar='COMMAND')

    def command(run, text, *files):
        q = sub.add_parser(run.__name__, help=text, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        q.set_defaults(run=run)
        for f in files:
            q.add_argument(f)
        return q

    a = command(convert, 'exact file from an INT8 .onnx', 'source', 'out')
    s = command(samples, 'token rows for compress', 'model', 'out')
    b = command(compress, 'compact file', 'source', 'out')
    r = command(repack, 'other storage of a compact or large file', 'model', 'out')
    g = command(guesses, 'table of likely next tokens', 'model', 'out')
    for q in (a, b, r):
        q.add_argument('--plain', action='store_true', help='larger and faster storage instead of the coded one')
    for q in (a, b):
        q.add_argument('--tokenizer', help='tokenizer.json, if it is not next to the source')
        q.add_argument('--tokenizer-config', help='tokenizer_config.json with the chat template')
        q.add_argument('--positions', type=int, default=8192, help='longest conversation')
        q.add_argument('--name', help='name of the model, for `zerodram info`')
        q.add_argument('--license')
        q.add_argument('--origin')
    b.add_argument('--samples', required=True, help='rows of tokens [N, 257], .npy')
    b.add_argument('--layers', type=float, default=1.114e-4,
                   help='step of the layer weights: four times larger is one bit less')
    b.add_argument('--table', type=float, default=1.83e-4, help='the same for the token table')
    b.add_argument('--cache', type=float, default=5.25, help='bits per number in the cache')
    s.add_argument('text', nargs='*', help='text files')
    s.add_argument('--windows', type=int, default=24, help='rows from one text')
    s.add_argument('--chats', type=int, default=0, help='rows that the model writes')
    s.add_argument('--prompts', help='file with one question per line. Without it the model also writes the questions')
    s.add_argument('--length', type=int, default=256)
    s.add_argument('--seed', type=int, default=0)
    g.add_argument('--tokens', type=int, default=1000000, help='length of the text that the model writes, some minutes')
    g.add_argument('--rows', nargs='+',
                   help='use this text instead: .npy files [texts, tokens], -1 after the end of a text')
    g.add_argument('--save', help='keep the text, for other files of the same model family')
    g.add_argument('--most', type=int, default=1 << 18, help='entries, 5 bytes each')
    g.add_argument('--threads', type=int, help='by default a good number for the computer')
    x = p.parse_args()
    x.run(x)


if __name__ == '__main__':
    main()
