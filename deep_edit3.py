"""The writer for files of kind 3. Run once in the worktree deep."""
import sys
sys.path.insert(0, '/private/tmp/claude-501/s/054643510231/scratchpad/big/page')
from sub import sub

sub('python/zerodram/large.py',
    ('''"""Files of large models (kind 2, format 7). Their weights are in blocks of whole numbers with a step of their own
(src/grid.hpp), attention heads have 64 or 128 dimensions with normalised queries and keys, and a layer can have many
experts, which stay in the file until a token needs them. See docs/format.md."""
''', '''"""Files of large models (kind 2, format 7). Their weights are in blocks of whole numbers with a step of their own
(src/grid.hpp), attention heads have 64 or 128 dimensions with normalised queries and keys, and a layer can have many
experts, which stay in the file until a token needs them. DeepSeek V4 has other layers (kind 3, format 8). See
docs/format.md."""
'''),
    ("""VERSION = 7
""", """VERSION = 7
DEEP = 8
"""),
    ("""PAGE = 16384  # experts start at multiples of this
""", """DEEP_MORE = '<2q4f2q4i2f4i'  # and what it has in files of kind 3
DEEP_LAYER = '<' + 'q2f' * 12 + '3q2i'
PAGE = 16384  # experts start at multiples of this
"""),
    ("""    column. The columns of gate: 16 for gates, 16 for what they multiply, and so on. mean: is subtracted from the hidden
    units.\"\"\"
""", """    column. The columns of gate: 16 for gates, 16 for what they multiply, and so on. mean: is subtracted from the hidden
    units. In files of kind 3 the factors of the hidden units follow.\"\"\"
"""),
    ("""    ordinary layers) and cache [kv heads, streams, 16].
""", """    ordinary layers) and cache [kv heads, streams, 16].
    deep: files of kind 3 (kv is 1, head 512, and the last expert of every layer is the shared one). query, rank, choice,
    limit, scale: see DeepFile in src/model.hpp. mixer: the last mixing [4 dim, 4] and its base. speed: of layers with older
    vectors. Then the layers have 12 matrices, half and full (the vectors that the file holds with 16 and 32 bits, in the
    order of zd_model::open), ratio, and hash [tokens, top] or None.
"""),
    ("""        for l, parts in zip(layers, pool.map(lambda l: [packed(x) for x in l['m']], layers)):
            front = f.put(np.concatenate([np.asarray(l[k], '<f2').ravel() for k in VECTORS if k in l]))
""", """        for l, parts in zip(layers, pool.map(lambda l: [packed(x) for x in l['m']], layers)):
            front = 0 if deep else f.put(np.concatenate([np.asarray(l[k], '<f2').ravel() for k in VECTORS if k in l]))
"""),
    ("""    layers, wide = m['layers'], vocab > 65536
""", """    layers, wide, deep = m['layers'], vocab > 65536, m.get('deep')
"""),
    ("""        t = rotary(128 * ((positions + 127) // 128), m['speed'])[:, np.r_[:128, :positions:128]]
        head.update(cos=f.put(t[0]), sin=f.put(t[1]))
""", """        turns = lambda speed: rotary(128 * ((positions + 127) // 128), speed)[:, np.r_[:128, :positions:128]]
        t = turns(m['speed'])
        head.update(cos=f.put(t[0]), sin=f.put(t[1]))
        flat = lambda x, kind: np.concatenate([np.asarray(v, kind).ravel() for v in x])
        if deep:
            t, (mixer, base) = turns(deep['speed']), deep['mixer']
            last = f.put(np.asarray(mixer, '<f2')), *map(float, base), f.put(t[0]), f.put(t[1])
"""),
    ("""            matrices = [(f.put(at.view('u1')), u, v) for at, u, v in parts] + [(0, 1., 1.)] * (4 - len(parts))
            cache""", """            matrices = [(f.put(at.view('u1')), u, v) for at, u, v in parts] + [(0, 1., 1.)] * (4 - len(parts))
            if deep:
                b += struct.pack(DEEP_LAYER, *(x for y in matrices for x in y), f.put(flat(l['half'], '<f2')),
                                 f.put(flat(l['full'], '<f4')),
                                 0 if l['hash'] is None else f.put(np.ascontiguousarray(l['hash'], 'u1')), l['ratio'], 0)
                continue
            cache"""),
    ("""        head['layer'] = f.put(b)
""", """        head['layer'] = f.put(b)
        if deep:
            tail = struct.pack(DEEP_MORE, head.pop('layer'), *last, deep['query'], 8, deep['rank'], deep['choice'],
                               deep['limit'], deep['scale'], *[0] * 4)
"""),
    ("""        f.f.write(struct.pack(HEADER, MAGIC, VERSION, 2, 0, len(layers),""",
     """        f.f.write(struct.pack(HEADER, MAGIC, DEEP if deep else VERSION, 3 if deep else 2, 0, len(layers),"""),
    ("""        if m['top']:
            experts = iter(experts)
            count = m['count']
            directory = f.put(np.zeros((len(layers) * count, 2), '<i8'))
""", """        if m['top']:
            experts = iter(experts)
            count = m['count']
            number = len(layers) * (count + bool(deep))
            directory = f.put(np.zeros((number, 2), '<i8'))
"""),
    ("""            entries = np.zeros(len(layers) * count, [""", """            entries = np.zeros(number, ["""),
    ("""                                                          directory, m.get('share', 0), 0))
""", """                                                          directory, m.get('share', 0), 0)
                  + (tail if deep else b''))
"""),
)
