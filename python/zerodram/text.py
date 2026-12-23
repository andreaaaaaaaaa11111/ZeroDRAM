"""The tokenizer as a section of the weight file, see src/text.hpp. Supported: byte-level BPE with single digits and the
chat format of SmolLM2, whose tokens are numbered as special tokens, single bytes, then merges by rank."""
import json
import re
import struct
from pathlib import Path

import numpy as np


def need(ok, message):
    if not ok:
        raise ValueError('unsupported tokenizer: ' + message)


def characters():
    """The byte for every printable character that stands for one in GPT-2 vocabularies."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    other = [b for b in range(256) if b not in keep]
    return {chr(b): b for b in keep} | {chr(256 + i): b for i, b in enumerate(other)}


def section(tokens, merges, special, start, end, template):
    """tokens: strings by number, merges: pairs of strings by rank, special: set of numbers."""
    byte, number = characters(), {t: i for i, t in enumerate(tokens)}
    specials, joins = len(special), len(merges)
    singles = len(tokens) - specials - joins
    first = specials + singles  # the token of the first merge
    need(special == set(range(specials)) and specials > 0, 'special tokens must come first')
    need(0 < singles <= 256 and all(len(t) == 1 and t in byte for t in tokens[specials:first]),
         'single bytes must follow the special tokens')
    need(all(a + b == t for (a, b), t in zip(merges, tokens[first:])), 'merges must be numbered by rank')
    wide = len(tokens) > 65536
    pairs = np.array([[number[a], number[b]] for a, b in merges], '<u4' if wide else '<u2').reshape(joins, 2)
    need((pairs.max(1) < np.arange(first, len(tokens))).all() and pairs.min() >= specials, 'a merge uses later tokens')
    chat = re.search(re.escape(tokens[start]) + r'system\n(.*?)' + re.escape(tokens[end]), template or '', re.S)
    need(chat and "message['role']" in template, 'only the chat format of SmolLM2 is known')

    def string(s):
        return struct.pack('<H', len(s.encode())) + s.encode()

    body = bytes(byte[t] for t in tokens[specials:first]) + bytes(-singles % 4) + pairs.tobytes()
    body += b''.join(string(t) for t in tokens[:specials]) + string(chat[1])
    return struct.pack('<6i', specials, singles, joins, start, end, 24 + len(body)) + body


def from_json(path, config=None):
    """tokenizer.json and tokenizer_config.json of the Hugging Face release."""
    path = Path(path)
    data = json.loads(path.read_text())
    config = json.loads(Path(config or path.with_name('tokenizer_config.json')).read_text())
    model, steps = data['model'], (data.get('pre_tokenizer') or {}).get('pretokenizers', [])
    need(model['type'] == 'BPE' and not data.get('normalizer') and [s['type'] for s in steps] == ['Digits', 'ByteLevel']
         and steps[0]['individual_digits'] and not steps[1]['add_prefix_space'],
         'expected byte-level BPE with single digits')
    tokens = [None] * len(model['vocab'])
    for s, i in model['vocab'].items():
        tokens[i] = s

    def number(key):
        name = config[key]
        return model['vocab'][name if isinstance(name, str) else name['content']]

    merges = [tuple(x) if isinstance(x, list) else tuple(x.split(' ')) for x in model['merges']]
    special = {a['id'] for a in data['added_tokens']}
    return section(tokens, merges, special, number('bos_token'), number('eos_token'), config.get('chat_template'))


def from_gguf(meta):
    """The metadata of a GGUF file, see teacher.py."""
    get = lambda key: meta['tokenizer.ggml.' + key]
    need(get('model') == 'gpt2' and get('pre') == 'smollm', 'expected the smollm type')
    merges = [tuple(x.split(' ')) for x in get('merges')]
    special = {i for i, t in enumerate(get('token_type')) if t == 3}
    return section(get('tokens'), merges, special, get('bos_token_id'), get('eos_token_id'),
                   meta.get('tokenizer.chat_template'))
