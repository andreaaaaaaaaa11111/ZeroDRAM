"""The tokenizer as a section of the weight file, see src/text.hpp. Supported: byte-level BPE with single digits and the
chat format of SmolLM2, whose tokens are numbered as special tokens, single bytes, then merges by rank, and that of Qwen
2 and 3, with special tokens at the end, also with other chat formats, like that of DeepSeek."""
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


DEEPSEEK = (r'\p{N}{1,3}', '[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+',
            r'''[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|'''
            r'\s*[\r\n]+|\s+(?!\S)|\s+')
QWEN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|"
        r"\s+(?!\S)|\s+")
QWEN4 = QWEN.replace(r'?\p{L}+', r'?[\p{L}\p{M}]+').replace(r'[^\s\p{L}\p{N}]', r'[^\s\p{L}\p{M}\p{N}]')
CAPITALS, OTHERS, SHORT = r'[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]', r'[\p{Ll}\p{Lm}\p{Lo}\p{M}]', r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
OPENAI = (rf'[^\r\n\p{{L}}\p{{N}}]?{CAPITALS}*{OTHERS}+{SHORT}|[^\r\n\p{{L}}\p{{N}}]?{CAPITALS}+{OTHERS}*{SHORT}|\p{{N}}{{1,3}}|'
          r' ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+')


def named(tokens, merges, names, start=0, end=0, system='', frames=(), rules=1, others=()):
    """The section for tokens that are numbered as single bytes, merges, then those with a name. tokens: strings of the
    first two, by number. names: (number, name, is it special?), without gaps. start, end: numbers of those around the
    messages of a chat like that of Qwen. system: the message in front of a chat without one. frames, for other chats: the
    nine or ten texts that src/text.hpp describes. rules: how a text is split, 1: like Qwen, 2: like DeepSeek, 3: like Qwen 4, where
    a merge can use later tokens, and None instead of a merge is a token for one whole word, 4: like gpt-oss, also with others:
    more pairs of strings that make a token."""
    byte, number = characters(), {t: i for i, t in enumerate(tokens)}
    singles = len(tokens) - len(merges)
    words = [t for t, m in zip(tokens[singles:], merges) if m is None]
    need(rules in (3, 4) or not words, 'a token without a merge')
    need(0 < singles <= 256 and all(len(t) == 1 and t in byte for t in tokens[:singles]), 'single bytes must come first')
    need(all(m is None or m[0] + m[1] == t for m, t in zip(merges, tokens[singles:])), 'merges must be numbered by rank')
    place = {t: i for i, t in enumerate(words)}
    pairs = np.array([[0xFFFFFFFF, place[t]] if m is None else [number[m[0]], number[m[1]]]
                      for m, t in zip(merges, tokens[singles:])], '<u4').reshape(-1, 2)
    need(rules in (3, 4) or (pairs.max(1) < np.arange(singles, len(tokens))).all(), 'a merge uses later tokens')
    first = names[0][0]
    need(first >= len(tokens) and [n for n, *_ in names] == list(range(first, first + len(names))),
         'names must follow each other')

    def string(s, spoken=False):
        return struct.pack('<H', len(s.encode()) | spoken << 15) + s.encode()

    body = bytes(byte[t] for t in tokens[:singles]) + bytes(-singles % 4) + pairs.tobytes()
    if rules == 4:
        body += struct.pack('<I', len(others)) + np.array([[number[a], number[b], number[a + b]] for a, b in others], '<u4').tobytes()
    need(rules == 4 or not others, 'more than one pair for a token')
    body += b''.join(string(name, not special) for _, name, special in names)
    body += b''.join(string(s) for s in (*frames, system))
    body += b''.join(struct.pack('<H', len(t)) + bytes(byte[c] for c in t) for t in words)
    need(len(frames) in (0, 9, 10), 'nine or ten texts around the messages')
    mark = {0: -1, 9: -2, 10: -3}[len(frames)]
    return struct.pack('<9i', mark, singles, len(merges), first, len(names), start, end, rules, 36 + len(body)) + body


def deepseek(first, last):
    """The texts around the messages of DeepSeek V4, which has no template. first, last: names of the tokens at the
    beginning and after an answer."""
    ways = '<｜Assistant｜></think>', '<｜Assistant｜><think>'
    return first, '', '', '<｜User｜>', '', ways[0], last, *ways


def harmony(low='low', high='medium'):
    """The texts around the messages of gpt-oss, whose messages have channels. Its template also tells the date, which is left out
    here. low, high: how much it thinks when it shall answer at once, and otherwise."""
    first = ('<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n\n'
             'Reasoning: %s\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>')
    answer = '<|start|>assistant<|channel|>final<|message|>'
    return (first % low, '<|start|>developer<|message|># Instructions\n\n', '\n\n<|end|>', '<|start|>user<|message|>', '<|end|>', answer,
            '<|end|>', answer, '<|start|>assistant<|channel|>analysis<|message|>', first % high)


def halves(rank):
    """How tokens come together for tiktoken, where every pair of tokens whose bytes are a token can become it, the smallest number
    first, and a word that is a token stays whole. rank: number of the bytes of every token. Returns one pair of numbers for every
    number, None for single bytes and for tokens that no pairs make, and all other pairs."""
    def merged(word):
        parts = [word[i:i + 1] for i in range(len(word))]
        while len(parts) > 1:
            best, at = min((rank.get(a + b, len(rank)), i) for i, (a, b) in enumerate(zip(parts, parts[1:])))
            if best == len(rank):
                break
            parts[at:at + 2] = [parts[at] + parts[at + 1]]
        return parts
    first, others = {}, []
    for word, number in rank.items():
        pairs = [(rank[word[:i]], rank[word[i:]]) for i in range(1, len(word)) if word[:i] in rank and word[i:] in rank]
        if pairs and len(merged(word)) == 1:
            pairs.sort(key=max)
            first[number] = pairs.pop(0)
        others += pairs
    return first, others


def from_openai(path):
    """tokenizer.json of gpt-oss."""
    data = json.loads(Path(path).read_text())
    model, steps = data['model'], data['pre_tokenizer'].get('pretokenizers', [])
    need(model['type'] == 'BPE' and not data.get('normalizer') and model.get('ignore_merges') and len(steps) == 2 and
         steps[0].get('pattern') == {'Regex': OPENAI} and steps[1]['type'] == 'ByteLevel' and not steps[1]['add_prefix_space'],
         'expected the pattern of gpt-oss')
    names = {a['id']: (a['content'], a['special']) for a in data['added_tokens']}
    tokens = [None] * min(names)
    for s, i in model['vocab'].items():
        if i < len(tokens):
            tokens[i] = s
    need(None not in tokens, 'tokens without a number')
    pairs, others = halves({s: i for i, s in enumerate(tokens)})
    singles = sum(len(t) == 1 for t in tokens)
    merges = [tuple(tokens[i] for i in pairs[t]) if t in pairs else None for t in range(singles, len(tokens))]
    names = [(i, *names.get(i, (f'<|reserved_{i}|>', True))) for i in range(min(names), max(names) + 1)]
    return named(tokens, merges, names, frames=harmony(), rules=4, others=[(tokens[a], tokens[b]) for a, b in others])


def around(template, names):
    """The texts around the messages of a chat, and the system message of a chat without one, found by filling in the
    template of the model. They are nine, or ten if a chat with thoughts begins in another way. names: of the tokens that it uses, like bos_token."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    world = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.loopcontrols'])

    def refuse(message):
        need(False, message)
    world.globals['raise_exception'] = refuse
    for tag, plain in ('generation', 'if true'), ('endgeneration', 'endif'):  # marks what the model writes, for training
        template = re.sub(r'(\{%[-+]?\s*)' + tag + r'(\s*[-+]?%\})', rf'\1{plain}\2', template)
    page, words = world.from_string(template), ('-one-', '-two-', '-three-', '-four-')

    def show(*chat, think=False):
        return page.render(messages=[dict(role=r, content=c) for r, c in chat], add_generation_prompt=True,
                           enable_thinking=think, **names)

    def pieces(*roles, **more):
        x = re.split('|'.join(words), show(*zip(roles, words), **more))
        need(len(x) == len(roles) + 1, 'the template changes the messages')
        return x

    def shared(*x):
        """How many characters at the end are the same."""
        n = 0
        while n < min(map(len, x)) and len({s[-1 - n] for s in x}) == 1:
            n += 1
        return n
    roles = 'system', 'user', 'assistant', 'user'
    (start, a, answer, b, plain), (other, *others, deep) = pieces(*roles), pieces(*roles, think=True)
    need(others == [a, answer, b], 'thoughts change earlier messages')
    head, _ = pieces('user')
    n = shared(a, b, head)
    user, after, end, head = head[len(head) - n:], a[:len(a) - n], b[:len(b) - n], head[:len(head) - n]
    system, first = '', head
    if head.startswith(start) and head.endswith(after) and len(head) > len(start + after):  # it has a message of its own
        system, first = head[len(start):len(head) - len(after)], ''
    need(start.startswith(first), 'the first text depends on the system message')
    if deep == plain:
        deep = ''
    elif '<think>' not in deep:
        deep += '<think>\n'  # what the model writes itself
    texts = first, start[len(first):], after, user, '', answer, end, plain, deep
    if other != start:
        need(deep and other.endswith(texts[1]), 'thoughts change the system message')
        texts += other[:len(other) - len(texts[1])],
    for think in (False, True)[:1 + bool(deep)]:
        for chat in roles[1:2], roles[1:], roles:
            said = show(*zip(chat, words), think=think)
            need((filled(texts, system, zip(chat, words), think)).startswith(said), 'unusual template')
    return texts, system


def filled(texts, system, chat, think=False):
    """The text of a conversation, as src/text.cpp puts it together."""
    first, chat = texts[9 if think and len(texts) > 9 else 0], list(chat)
    around = dict(system=texts[1:3], user=texts[3:5], assistant=texts[5:7])
    if system and chat[0][0] != 'system':
        chat.insert(0, ('system', system))
    return first + ''.join(around[r][0] + c + around[r][1] for r, c in chat) + texts[8 if think and texts[8] else 7]


def from_deepseek(path):
    """tokenizer.json of DeepSeek V4: the section for the file, and the new number of every token. The names come last
    there, in the original three are the first ones."""
    data = json.loads(Path(path).read_text())
    model, steps = data['model'], data['pre_tokenizer']['pretokenizers']
    # The line breaks in the patterns are characters there, not escapes.
    rules = [s.get('pattern', {}).get('Regex', '').replace('\r', r'\r').replace('\n', r'\n') for s in steps]
    need(model['type'] == 'BPE' and (data.get('normalizer') or {}).get('normalizers', []) == [] and
         rules == [*DEEPSEEK, ''] and steps[-1]['type'] == 'ByteLevel' and not steps[-1]['add_prefix_space'],
         'expected the patterns of DeepSeek')
    names = sorted((a['id'], a['content'], a['special']) for a in data['added_tokens'])
    known = {i for i, *_ in names}
    plain = sorted((i, s) for s, i in model['vocab'].items() if i not in known)
    new = np.empty(len(plain) + len(names), '<i8')
    order = [i for i, _ in plain] + [i for i, *_ in names]
    need(sorted(order) == list(range(len(new))), 'tokens without a number')
    new[order] = np.arange(len(new))
    merges = [tuple(x) if isinstance(x, list) else tuple(x.split(' ')) for x in model['merges']]
    texts = {i: s for i, s, _ in names}
    return named([s for _, s in plain], merges, [(int(new[i]), s, special) for i, s, special in names],
                 frames=deepseek(texts[0], texts[1]), rules=2), new


def from_json(path, config=None):
    """tokenizer.json and tokenizer_config.json of the Hugging Face release."""
    path = Path(path)
    data = json.loads(path.read_text())
    config = json.loads(Path(config or path.with_name('tokenizer_config.json')).read_text())
    model, steps = data['model'], (data.get('pre_tokenizer') or {}).get('pretokenizers', [])
    composed, pattern = (data.get('normalizer') or {}).get('type') == 'NFC', steps[0].get('pattern') if steps else None
    if composed or pattern == {'Regex': QWEN4}:
        need(model['type'] == 'BPE' and len(steps) == 2 and pattern == {'Regex': QWEN if composed else QWEN4} and
             steps[1]['type'] == 'ByteLevel' and not steps[1]['add_prefix_space'], 'expected the pattern of Qwen 2 or 4')
        merges = [tuple(x) if isinstance(x, list) else tuple(x.split(' ')) for x in model['merges']]
        tokens = [None] * len(model['vocab'])
        for s, i in model['vocab'].items():
            tokens[i] = s
        if not composed:  # some tokens are whole words that no merge makes
            need(model.get('ignore_merges') and len({a + b for a, b in merges}) == len(merges), 'expected whole words first')
            ranks = [model['vocab'][a + b] for a, b in merges]
            need(ranks == sorted(ranks), 'merges must be numbered by rank')
            made = dict(zip(ranks, merges))
            merges = [made.get(i) for i in range(sum(len(t) == 1 for t in tokens), len(tokens))]
        names = sorted((a['id'], a['content'], a['special']) for a in data['added_tokens'])
        number = {name: i for i, name, _ in names}
        template = config.get('chat_template') or ''
        if not template and path.with_name('chat_template.jinja').exists():
            template = path.with_name('chat_template.jinja').read_text()
        if '<think>' in template or '<｜Assistant｜>' in template:
            known = {k: x if isinstance(x, str) else x['content'] for k, x in config.items()
                     if k.endswith('_token') and isinstance(x, (str, dict))}
            texts, system = around(template, known)
            return named(tokens, merges, names, system=system, frames=texts, rules=1 if composed else 3)
        need(composed, 'only a chat with thoughts is known for Qwen 4')
        chat = re.search(r"<\|im_start\|>system\\n(You are .*?)<\|im_end\|>", template)
        need('im_start' in template, 'only the chat format of Qwen is known')
        return named(tokens, merges, names, number['<|im_start|>'], number['<|im_end|>'], chat[1] if chat else '')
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
