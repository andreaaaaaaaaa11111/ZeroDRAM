"""A table of likely next tokens, made from text that the model wrote itself.

A pass over the weights can carry guesses for the tokens after the next one. The model checks every guess in the same
pass, so the table changes the speed and never an answer. It stays in the file: the engine reads 4 KB per question, so
it costs no memory.

An entry belongs to the last one, two or three tokens. It is a number of 32 bits: the token in the low bits, then 3 bits
for the chance that the guess is right, then a check of the context. Sixteen entries form a set and 64 sets a page. The
hash of the last two tokens selects the page for contexts of two and of three tokens, so one read answers both. See
zd_model::likely in src/engine.cpp."""
import shutil
import struct
from pathlib import Path

import numpy as np

from .convert import HEADER, need, seal

PAGE, SETS, SLOTS = 4096, 64, 16
FULL = 0.8  # share of the slots that are in use
U = np.uint64


def mix(key):
    """The hash of the engine."""
    key = (key ^ key >> U(30)) * U(0xBF58476D1CE4E5B9)
    key = (key ^ key >> U(27)) * U(0x94D049BB133111EB)
    return key ^ key >> U(31)


def chance(count, total):
    """How often a token that followed a context `count` times out of `total` is right, measured on other text."""
    return np.maximum(count - 0.5, 0) / (total + 2)


def following(rows, order):
    """What follows contexts of `order` tokens in rows [texts, tokens], -1 after the end of a text.

    Returns the contexts, how often they occur, the best next token of each and its count, and a function that returns
    the count of another token after every context.
    """
    line = np.concatenate([np.full((len(rows), order), -1), rows], 1).astype('i8').ravel()
    key, known = np.zeros(len(line), 'i8'), line >= 0
    for back in range(order, 0, -1):
        before = np.roll(line, back)
        known &= before >= 0
        key = key << 20 | np.maximum(before, 0)
    key, token = key[known], line[known]
    order_ = np.lexsort((token, key))
    key, token = key[order_], token[order_]
    first = np.flatnonzero(np.r_[True, (key[1:] != key[:-1]) | (token[1:] != token[:-1])])
    count = np.diff(np.r_[first, len(key)])
    key, token = key[first], token[first]
    start = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    group = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(key)]))
    best = np.lexsort((token, -count, group))[start]

    def count_of(other):
        """How often other[i] followed context i."""
        both = np.lexsort((np.r_[token, other], np.r_[group, np.arange(len(start))]))
        size, value = len(token), np.r_[count, np.zeros(len(start), count.dtype)]
        rank = np.empty(len(both), 'i8')
        rank[both] = np.arange(len(both))
        # An equal pair of the text sorts directly before the question, because lexsort is stable.
        before = both[np.maximum(rank[size:] - 1, 0)]
        same = (before < size) & (rank[size:] > 0)
        before = np.where(same, before, 0)
        same &= (token[before] == other) & (group[before] == np.arange(len(start)))
        return np.where(same, value[before], 0)

    return key[start], np.add.reduceat(count, start), token[best], count[best], count_of


def entries(rows):
    """All useful entries: order, context, token, chance, and how many more guesses would have been right in the
    rows."""
    out, lower = [], None
    for order in (1, 2, 3):
        key, total, token, count, count_of = following(rows, order)
        sure = chance(count, total)
        gain = count.astype('f8')
        if lower is not None:  # compare with the guess of the shorter context
            short, guess, trust = lower
            at = np.searchsorted(short, key & ((1 << 20 * (order - 1)) - 1))
            guess, trust = guess[at], trust[at]
            gain -= count_of(guess) + 2 * trust
            use = (gain > 0) & (guess != token)
            out.append((order, key[use], token[use], sure[use], gain[use]))
            lower = key, np.where(use, token, guess), np.where(use, sure, trust)
        else:
            out.append((order, key, token, sure, gain))
            lower = key, token, sure
    order = np.concatenate([np.full(len(o[1]), o[0]) for o in out])
    return order, *(np.concatenate([o[i] for o in out]) for i in range(1, 5))


def pack(rows, vocab, most=1 << 18):
    """The section for the file, with the `most` best entries."""
    order, key, token, sure, gain = entries(np.asarray(rows))
    need(len(key), 'no text')
    keep = np.argsort(-gain, kind='stable')[:most]
    order, key, token, sure = order[keep], key[keep], token[keep], sure[keep]
    pages = int(np.ceil(len(key) / (SETS * SLOTS * FULL)))
    bits = 16 if vocab <= 1 << 16 else 20
    with np.errstate(over='ignore'):
        code = mix(order.astype(U) << U(60) | key.astype(U))
        near = np.where(order == 3, key & (1 << 40) - 1, key).astype(U)
        near |= np.where(order == 3, 2, order).astype(U) << U(60)
        page = (mix(near) >> U(32)) * U(pages) >> U(32)
    place = (page * U(SETS) + (code & U(SETS - 1))).astype('i8')
    check = code >> U(6) & U((1 << 29 - bits) - 1)
    entry = check << U(bits + 3) | np.minimum(sure * 8, 7).astype(U) << U(bits) | token.astype(U)
    turn = np.argsort(place, kind='stable')  # the best entries of a set come first
    place, entry = place[turn], entry[turn].astype('<u4')
    first = np.searchsorted(place, place)
    slot = np.arange(len(place)) - first
    fits = slot < SLOTS
    table = np.zeros((pages * SETS, SLOTS), '<u4')
    table[place[fits], slot[fits]] = entry[fits]
    head = struct.pack('<4I', pages, bits, int(fits.sum()), 0)
    return head.ljust(PAGE, b'\0') + table.tobytes()


def section_of(path):
    """The table of a weight file, or nothing."""
    with open(path, 'rb') as f:
        at = struct.unpack(HEADER, f.read(struct.calcsize(HEADER)))[29] * PAGE
        f.seek(at)
        return f.read() if at else b''


def attach(source, target, section):
    """Copies a weight file with another table, or with none if section is empty."""
    source, target = Path(source), Path(target)
    temporary = target.with_suffix('.tmp')
    shutil.copyfile(source, temporary)
    with open(temporary, 'r+b') as f:
        head = list(struct.unpack(HEADER, f.read(struct.calcsize(HEADER))))
        need(head[0] == b'ZDARBOR\0' and head[1] == 5, 'not a ZeroDRAM weight file of this version')
        size = head[29] * PAGE or head[11]  # an old table is the last item
        f.seek(size)
        f.write(section)
        f.truncate()
        head[29] = size // PAGE if section else 0
        head[11] = size + len(section)
        f.seek(0)
        f.write(struct.pack(HEADER, *head))
    seal(temporary)
    temporary.replace(target)
    return head[11]
