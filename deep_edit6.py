"""Writing the file of DeepSeek V4 from the finished layers. Run once in the worktree deep."""
import sys
sys.path.insert(0, '/private/tmp/claude-501/s/054643510231/scratchpad/big/page')
from sub import sub

sub('python/zerodram/text.py',
    ('''def from_json(path, config=None):
''', '''def from_deepseek(path):
    """tokenizer.json of DeepSeek V4: the section for the file, and the new number of every token. The names come last
    there, in the original three are the first ones."""
    data = json.loads(Path(path).read_text())
    model, steps = data['model'], data['pre_tokenizer']['pretokenizers']
    need(model['type'] == 'BPE' and (data.get('normalizer') or {}).get('normalizers', []) == [] and
         [s.get('pattern', {}).get('Regex') for s in steps] == [*DEEPSEEK, None] and steps[-1]['type'] == 'ByteLevel' and
         not steps[-1]['add_prefix_space'], 'expected the patterns of DeepSeek')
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
'''))
sub('large/deepseek.py',
    ("""    deepseek.py run MODEL --data TEXTS.npz --statistics FILE.pt --parts FOLDER
""", """    deepseek.py run MODEL --data TEXTS.npz --statistics FILE.pt --parts FOLDER
    deepseek.py join MODEL --parts FOLDER --out FILE.zdram
"""),
    ("""def main():
    p = argparse""", '''def join(o):
    """Writes the file from the finished layers."""
    from zerodram.large import write_large
    from zerodram.text import from_deepseek
    start, load = time.time(), lambda k: pickle.load(open(f'{o.parts}/{k}.pickle', 'rb'))
    m, (section, new) = load('whole'), from_deepseek(f'{o.model}/tokenizer.json')
    c, count = m['config'], len([x for x in os.listdir(o.parts) if x.endswith('.npy')])
    layers, often = [], []
    for i in range(count):
        x = load(i)
        half = [x['ha'][0], x['hf'][0]] + [x[k] for k in ('n1', 'z1', 'n2', 'z2', 'qn', 'zb', 'ao', 'zo', 'kn')]
        half += [x[k] for k in ('cn', 'place', 'icn', 'iplace') if k in x]
        full = [x['ha'][1], x['hf'][1], x['sink']] + ([x['bias']] if x['hash'] is None else [])
        table = x['hash']
        if table is not None:
            table = table.copy()
            table[new] = x['hash']
        layers.append(dict(m=[x['a'], x['b'], *x['o'], x['x'], x['r']], half=half, full=full, hash=table, ratio=x['kind']))
        often.append(x['often'])
    tables = [(w, kind, scale, new[tokens]) for w, kind, scale, tokens in (m['table'], m['first'])]
    m.update(kv=1, heads=c['n_heads'], head=c['head_dim'], hidden=c['moe_inter_dim'], eps=1e-6,
             top=c['n_activated_experts'], count=c['n_routed_experts'], share=o.share, often=np.stack(often), layers=layers,
             table=tables[0], first=tables[1], speed=m['speeds'][0],
             deep=dict(query=c['q_lora_rank'], rank=c['o_lora_rank'], choice=c['index_topk'], limit=c['swiglu_limit'],
                       scale=c['route_scale'], mixer=(m['mix'], m['base']), speed=m['speeds'][1]))

    def experts():
        for i in range(count):
            with open(f'{o.parts}/{i}.experts', 'rb') as f:
                yield from (f.read(n) for n in np.load(f'{o.parts}/{i}.npy'))
    note = dict(kind='large', source=o.name or os.path.basename(o.model), license=o.license, origin=o.origin,
                changes='weights rounded and fitted anew', options=m['note'])
    size = write_large(o.out, m, experts(), o.positions, section, note, os.cpu_count())
    log(f'{o.out}: {size / 1e9:.2f} GB, {time.time() - start:.0f} s')


def main():
    p = argparse'''),
    ("""    p.add_argument('what', choices=['check', 'statistics', 'run'])
""", """    p.add_argument('what', choices=['check', 'statistics', 'run', 'join'])
"""),
    ("""    p.add_argument('--every', type=int, default=1, help='layers between tests')
    o = p.parse_args()
""", """    p.add_argument('--every', type=int, default=1, help='layers between tests')
    p.add_argument('--out', help='the file')
    p.add_argument('--share', type=float, default=0, help='experts with a smaller part in a result are left out')
    p.add_argument('--positions', type=int, default=65536, help='longest conversation')
    p.add_argument('--name')
    p.add_argument('--license', default='MIT')
    p.add_argument('--origin', default='')
    o = p.parse_args()
    if o.what == 'join':
        return join(o)
"""),
)
