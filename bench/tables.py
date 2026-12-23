"""Raw results as Markdown tables, the ones in docs/results.md.

    tables.py RESULT.jsonl ..."""
import json
import sys


def mb(n):
    return f'{n / 1e6:.1f}'


def span(x, key, digits=1):
    """A median, with the range of all runs if there is one."""
    low, high = x.get(key + '_range', (x[key], x[key]))
    text = f'{x[key]:.{digits}f}'
    return text if low == high else f'{text} ({low:.{digits}f} to {high:.{digits}f})'


def limit(x):
    return {0: 'none', 1: 'smallest'}.get(x['limit_mb'], f"{x['limit_mb']:g} MB")


def name(x):
    return x['model'].removesuffix('.zdram') + (f" (v{x['program']})" if 'program' in x else '')


def program(rows):
    return (['file', 'limit', 'threads' if 'threads' in rows[0] else 'options', 'peak, MB', 'afterwards, MB', 'prompt of 1,024 tokens, ms',
             'next token after 32, ms', 'after 1,024, ms'],
            [[name(x), limit(x), x['threads'] if 'threads' in x else x['options'], mb(x['process_peak']),
              mb(x['process_bytes']), span(x, 'prompt_ms', 0), span(x, 'token_ms_at_32', 2),
              span(x, 'token_ms_at_1024', 2)] for x in rows])


def answers(rows):
    counted = 'disk_read' in rows[0]
    return (['', 'limit', 'tokens per pass', 'tokens per second', 'peak, MB'] +
            ['read per 1,000 tokens, GB', 'processor cores per token, mJ'] * counted,
            [[x['name'], limit(x), f"{x['tokens_per_pass']:.2f}",
              span(x, 'tokens_per_second', 0 if x['tokens_per_second'] > 100 else 1), mb(x['process_peak'])] +
             ([f"{x['disk_read'] / x['tokens'] / 1e6:.1f}", f"{x['energy_mj'] / x['tokens']:.1f}"] if counted else [])
             for x in rows])


def engine(rows):
    ways = dict(prompt='prompt of {} tokens', token='next token after {}', sessions='one token for each of {} sessions',
                selection='choice of the best token for {} states')
    return (['file', 'limit', 'threads', '', 'ms'],
            [[name(x), limit(x), x['threads'] or 'automatic', ways[x['what']].format(x['n']),
              f"{x['ms']:.2f} ({x['range'][0]:.2f} to {x['range'][1]:.2f})"] for x in rows])


def quality(rows):
    return (['text', 'file', 'MB', 'divergence from the original', 'loss above the original', 'same best token'],
            [[x['set'], name(x), f"{x['mb']:.1f}", f"{x['kl']:.4f} ± {x['kl_se']:.4f}",
              f"{x['dnll'] or 0:+.4f} ± {x['dnll_se']:.4f}", f"{x['top1']:.1%}"] for x in rows])


def main(*paths):
    for path in paths:
        with open(path) as f:
            rows = [json.loads(line) for line in f]
        kinds = dict(process_bytes=program, tokens_per_pass=answers, what=engine, kl=quality)
        for key, make in kinds.items():
            some = [x for x in rows if key in x]
            if not some:
                continue
            head, lines = make(some)
            print(f'\n{path}\n')
            for line in (head, ['---'] * len(head), *lines):
                print('| ' + ' | '.join(map(str, line)) + ' |')


if __name__ == '__main__':
    main(*sys.argv[1:])
