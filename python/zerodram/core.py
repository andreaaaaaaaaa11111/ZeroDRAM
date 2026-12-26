"""Models and sessions on top of the C library. Sessions are thread-safe; calls on one session run one at a time."""
import ctypes as C
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np

NEON, SCALAR, FAULT, DISK, LOCAL, LEARN = 1, 2, 4, 8, 16, 32  # flags of Model


class Error(RuntimeError):
    pass


class Cancelled(Error):
    pass


class Lane(C.Structure):
    _fields_ = [('session', C.c_void_p), ('token', C.c_int64), ('hidden', C.c_void_p)]


# The functions of include/zerodram.h without zd_: result, then arguments.
# p pointer, i int, l int64, f float, d double, s string, - nothing
FUNCTIONS = dict(
    error='s', open='psiil', open_gpu='psiilil', close='-p', skip='ipf', prefer='ipf', rough='ipf', info='ipp', tier='sp', names='ippp',
    note='sp', stats='ipp', moved='lp',
    session_open='ppi', session_close='-p', fork='pp', length='ip', size='lp', filed='lp', truncate='ipi',
    append='ippiipp', run='ipi', run_tree='ippi', keep='ippi', select='ippiiipp', scores='ippip', guess='ipplipp', export_kv='ipiip',
    encode='lpslipl', decode='lpplpl', chat='lpppipl',
    unfold='ipiip', pack='lpiiiipppilppp', blocks='lppiipilpp', tight='llliiplpl', lighten='llliffplpl', checksum='upl', press='-ll', power='ii', warm='-df', round='-piipppip')
KINDS = {'p': C.c_void_p, 'i': C.c_int, 'u': C.c_uint32, 'l': C.c_int64, 'f': C.c_float, 'd': C.c_double, 's': C.c_char_p, '-': None}

_library = None


def library():
    global _library
    if _library is None:
        name = 'libzerodram.' + ('dylib' if sys.platform == 'darwin' else 'so')
        path = Path(os.environ.get('ZERODRAM_LIBRARY') or Path(__file__).with_name(name))
        if not path.exists():
            raise Error(f'{path} is missing: run ./build.sh first')
        loaded = C.CDLL(str(path))
        for name, (result, *arguments) in FUNCTIONS.items():
            f = getattr(loaded, 'zd_' + name)
            f.restype, f.argtypes = KINDS[result], [KINDS[a] for a in arguments]
        _library = loaded
    return _library


def last_error():
    return library().zd_error().decode()


def check(status):
    if status:
        message = last_error()
        raise (Cancelled if message == 'cancelled' else Error)(message)


def power(mode=None):
    """How much power the engine draws in this process: 'full' as at the beginning, 'cool' or 'auto', see zd_power in
    zerodram.h. The results stay the same. Returns whether it works with less power now."""
    return bool(library().zd_power(-1 if mode is None else ('full', 'auto', 'cool').index(mode)))


class Cancel:
    """Set from any thread to stop a running append. The session keeps its previous length."""

    def __init__(self):
        self.flag = C.c_int32(0)

    def set(self):
        self.flag.value = 1


class Model:
    """Read-only weights, shared by all sessions.

    threads: used by one call, by default a good number for the computer. The result never depends on it.
    memory: 0, or a limit in bytes for weights and working space. The other weights are read from the file in every
    pass. flags=DISK: conversations stay in an encrypted temporary file, those of models with experts only when the
    limit has no more room. gpu: number of an NVIDIA GPU, for large models. Those of the kinds deep and hybrid keep only
    the experts there that are used most, and the processor does the rest. gpu_memory: 0, or a limit in bytes for what
    is there. skip: experts with a smaller share in a result are left out, which gives up some quality for speed. The
    file names a share as well, and the larger one counts. prefer: an expert that is not in memory must be better by so
    much, for example 1. rough: one with a smaller share is read without the last bits of its weights, if they are packed.
    With these two, results depend on what is in memory."""

    def __init__(self, path, threads=None, flags=0, memory=0, gpu=None, gpu_memory=0, skip=0, prefer=0, rough=0):
        self.path = Path(path)
        self.dll = library()
        self.h = self.dll.zd_open_gpu(str(path).encode(), threads or 0, flags, int(memory), -1 if gpu is None else gpu,
                                      int(gpu_memory))
        if not self.h:
            raise Error(last_error())
        if (skip and self.dll.zd_skip(self.h, skip) or prefer and self.dll.zd_prefer(self.h, prefer)
                or rough and self.dll.zd_rough(self.h, rough)):
            message = last_error()
            self.close()
            raise Error(message)
        a = np.zeros(13, 'i8')
        self.dll.zd_info(self.h, a.ctypes.data)
        (self.layers, self.dim, self.hidden, self.kv_heads, self.heads, self.vocab, self.positions, self.bytes, kind,
         cache, self.head, self.experts, self.top) = a.tolist()
        self.kind = ('exact', 'compact', 'large', 'deep', 'hybrid')[kind]
        self.cache_bytes = cache / 32  # of one token of a conversation
        self.tier = self.dll.zd_tier(self.h).decode()

    def session(self, capacity=2048, domain='row'):
        return Session(self, capacity, domain)

    def select(self, hidden, k=1, exact=True):
        """The k best tokens and scores of each row, identical to scoring the whole vocabulary.

        exact=False: quick scores for sampling."""
        x = np.ascontiguousarray(np.atleast_2d(hidden), 'f')
        if x.shape[1] != self.dim or not len(x):
            raise Error('invalid state')
        tokens, scores = np.empty((len(x), k), 'u4'), np.empty((len(x), k), 'f')
        check(self.dll.zd_select(self.h, x.ctypes.data, len(x), k, exact, tokens.ctypes.data, scores.ctypes.data))
        return tokens, scores

    def scores(self, hidden):
        """The scores of all tokens for a state, or for some of them."""
        x = np.ascontiguousarray(hidden, 'f')
        if x.shape[-1:] != (self.dim,) or not x.size:
            raise Error('invalid state')
        out = np.empty((*x.shape[:-1], self.vocab), 'f')
        check(self.dll.zd_scores(self.h, x.ctypes.data, x.size // self.dim, out.ctypes.data))
        return out

    def _fill(self, f, kind, size):
        """The array that f(address, room) writes. f returns the size it needs."""
        while True:  # the first guess of the size is nearly always enough
            a = np.empty(size, kind)
            n = f(a.ctypes.data, size)
            if n < 0:
                raise Error(last_error())
            if n <= size:
                return a[:n]
            size = n

    def encode(self, text, special=False):
        """Token numbers of a text. special: strings such as <|im_end|> count as the token of that name."""
        b = text.encode('utf8', 'surrogatepass') if isinstance(text, str) else bytes(text)
        return self._fill(lambda p, n: self.dll.zd_encode(self.h, b, len(b), special, p, n), 'i8', len(b) + 1)

    def decode_bytes(self, ids):
        a = np.ascontiguousarray(ids, 'i8')
        text = self._fill(lambda p, n: self.dll.zd_decode(self.h, a.ctypes.data, len(a), p, n), 'u1', 16 * len(a) + 1)
        return text.tobytes()

    def decode(self, ids):
        return self.decode_bytes(ids).decode('utf8', 'replace')

    def chat(self, messages):
        """Prompt for the next answer. messages: dicts with role and content."""
        k = len(messages)
        roles = (C.c_char_p * k)(*[m['role'].encode() for m in messages])
        texts = (C.c_char_p * k)(*[m['content'].encode() for m in messages])
        room = 256 + sum(len(t) for t in texts)
        return self._fill(lambda p, n: self.dll.zd_chat(self.h, roles, texts, k, p, n), 'i8', room)

    def guess(self, tokens, most=1):
        """Likely next tokens from the table in the file, each with the chance that it is right. The model is not
        asked."""
        ids, token, chance = np.ascontiguousarray(tokens, 'i8'), np.empty(most, 'i8'), np.empty(most, 'f')
        n = self.dll.zd_guess(self.h, ids.ctypes.data, ids.size, most, token.ctypes.data, chance.ctypes.data)
        if n < 0:
            raise Error(last_error())
        return list(zip(token[:n].tolist(), chance[:n].tolist()))

    def note(self):
        """What the maker of the file wrote about it."""
        return json.loads(self.dll.zd_note(self.h) or b'{}')

    def stats(self):
        a = np.zeros(12, 'i8')
        self.dll.zd_stats(self.h, a.ctypes.data)
        names = ('file', 'scratch', 'scratch_sets', 'selections', 'exact_scores', 'weights_held', 'disk_workspace',
                 'least', 'experts', 'experts_read', 'gpu', 'experts_copied')
        return dict(zip(names, a.tolist()), moved=self.dll.zd_moved(self.h))

    def close(self):
        if self.h:
            self.dll.zd_close(self.h)
            self.h = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class Session:
    """Token history of one conversation.

    domain='row' (default) gives results that do not depend on how the tokens are split into calls. domain='prompt'
    reproduces the quantisation of the original ONNX graph."""

    def __init__(self, model, capacity=2048, domain='row', handle=None):
        self.h = None
        if domain not in ('row', 'prompt'):
            raise Error('domain must be row or prompt')
        if not model.h:
            raise Error('the model is closed')
        self.model, self.capacity, self.domain, self.dll = model, capacity, domain, model.dll
        self.lock = threading.RLock()
        self.h = handle or self.dll.zd_session_open(model.h, capacity)
        if not self.h:
            raise Error(last_error())

    def _live(self):
        if not self.h:
            raise Error('the session is closed')

    def __len__(self):
        with self.lock:
            self._live()
            return self.dll.zd_length(self.h)

    def append(self, ids, cancel=None):
        """Append tokens and return the hidden state of the last one. A failed or cancelled call changes nothing."""
        a = np.asarray(ids)
        if a.ndim != 1 or a.dtype.kind not in 'iu' or not len(a):
            raise Error('expected a list of token numbers')
        a, x = np.ascontiguousarray(a, 'i8'), np.empty(self.model.dim, 'f')
        flag = C.addressof(cancel.flag) if cancel else None
        with self.lock:
            self._live()
            check(self.dll.zd_append(self.h, a.ctypes.data, len(a), self.domain == 'prompt', x.ctypes.data, flag))
        return x

    def tree(self, ids, parents):
        """The states after tokens with alternatives, [tokens, dim], from one pass.

        Token i follows token parents[i] < i. The first one follows the history, with parent -1. A state is the same as
        if the tokens on the way to it had been appended one at a time. The session does not change, see `keep`."""
        return run([(self, ids, parents)])[0]

    def keep(self, way):
        """Append tokens of the last `tree` without another pass. way: their numbers, 0 first, each one the parent of
        the next."""
        a = np.ascontiguousarray(way, 'i4')
        with self.lock:
            self._live()
            check(self.dll.zd_keep(self.h, a.ctypes.data, len(a)))

    def size(self):
        """Bytes of its cache."""
        with self.lock:
            self._live()
            return self.dll.zd_size(self.h)

    def filed(self):
        """How many of them are in the temporary file, see DISK."""
        with self.lock:
            self._live()
            return self.dll.zd_filed(self.h)

    def rewind(self, n):
        """Forget all tokens after the first n."""
        with self.lock:
            self._live()
            check(self.dll.zd_truncate(self.h, n))

    def fork(self):
        """Independent session with the same history. On macOS memory is shared until one side writes."""
        with self.lock:
            self._live()
            h = self.dll.zd_fork(self.h)
            if not h:
                raise Error(last_error())
            return Session(self.model, self.capacity, self.domain, h)

    def kv(self):
        """All keys and values [layers, 2, heads, tokens, dimensions of a head] as floating point numbers."""
        m = self.model
        with self.lock:
            out = np.empty((m.layers, 2, m.kv_heads, len(self), m.head), 'f')
            for layer in range(m.layers):
                for values in (0, 1):
                    check(self.dll.zd_export_kv(self.h, layer, values, out[layer, values].ctypes.data))
        return out

    def close(self):
        if not self.h:
            return
        with self.lock:
            if self.h:
                self.dll.zd_session_close(self.h)
                self.h = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def run(jobs):
    """One pass over the weights for the tokens of several sessions, at most 256 in total. jobs: [(session, tokens)].

    Returns one [tokens, dim] array per job, equal to appending the tokens one at a time. A session may appear once. A
    job (session, tokens, parents) does not append, see Session.tree."""
    n = sum(len(job[1]) for job in jobs)
    if not 0 < n <= 256 or any(not len(job[1]) for job in jobs) or len({id(job[0]) for job in jobs}) != len(jobs):
        raise Error('expected 1 to 256 tokens and distinct sessions')
    lanes, before, out, held, i = (Lane * n)(), np.arange(-1, n - 1, dtype='i4'), [], [], 0
    try:
        for session in sorted((job[0] for job in jobs), key=id):  # one global order: no deadlock
            session.lock.acquire()
            held.append(session)
        for session, ids, *parents in jobs:
            session._live()
            x = np.empty((len(ids), session.model.dim), 'f')
            out.append(x)
            if parents:
                p = np.asarray(parents[0])
                if p.shape != (len(ids),) or p[0] != -1 or (p[1:] < 0).any():
                    raise Error('expected the number of an earlier token for every token but the first')
                before[i:i + len(ids)] = p + i
            before[i] = -1 if parents else -2
            for j, token in enumerate(ids):
                lanes[i] = Lane(session.h, int(token), x[j:].ctypes.data)
                i += 1
        check(held[0].dll.zd_run_tree(lanes, before.ctypes.data, n))
        return out
    finally:
        for session in held:
            session.lock.release()
