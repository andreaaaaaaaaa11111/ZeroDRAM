"""The chart of the README: peak memory of the process, from the results of program.py and llama.py.

    chart.py PROGRAM.jsonl LLAMA.jsonl OUT      writes OUT-light.svg and OUT-dark.svg"""
import json
import sys
from html import escape

# (model, limit in MB) of program.py, name in llama.py, and what the chart calls them.
BARS = [(('compact-135m', 1), 'ZeroDRAM', 'compact file, smallest limit'),
        (('exact-135m', 1), 'ZeroDRAM', 'exact file, smallest limit'),
        (('compact-135m-fast', 0), 'ZeroDRAM', 'compact file, no limit'),
        (('exact-135m-fast', 0), 'ZeroDRAM', 'exact file, no limit'),
        ('Q8_0 GPU', 'llama.cpp', 'Q8_0, GPU'),
        ('Q4_0 small buffers', 'llama.cpp', 'Q4_0, small buffers'),
        ('Q4_K_M', 'llama.cpp', 'Q4_K_M'),
        ('Q8_0', 'llama.cpp', 'Q8_0')]
COLORS = dict(light=dict(text='#191919', quiet='#666666', ours='#257de0', others='#c4c4c4'),
              dark=dict(text='#efefef', quiet='#9c9c9c', ours='#338ced', others='#565656'))
WIDTH, LEFT, TOP, ROW, BAR, LONGEST = 760, 268, 74, 32, 18, 420


def rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def draw(values, colors):
    height = TOP + ROW * len(values) + 14
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" '
           'role="img" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif" '
           f'font-size="13" fill="{colors["text"]}">',
           '<title>Peak memory of the whole process, in MB: '
           + escape('; '.join(f'{who}, {what}: {v:.0f}' for who, what, v in values)) + '</title>',
           '<text x="16" y="28" font-size="16" font-weight="600">Peak memory of the whole process</text>',
           f'<text x="16" y="49" fill="{colors["quiet"]}">SmolLM2-135M, a prompt of 1,024 tokens and the tokens after '
           'it. Shorter is better.</text>']
    most = max(v for *_, v in values)
    for i, (who, what, v) in enumerate(values):
        y, w = TOP + ROW * i, max(3, LONGEST * v / most)
        r = min(4, w / 2)
        middle = y + BAR / 2 + 4.5
        color = colors['ours' if who == 'ZeroDRAM' else 'others']
        weight = ' font-weight="600"' if who == 'ZeroDRAM' else ''
        out += [f'<text x="16" y="{middle}"><tspan{weight}>{who}</tspan>'
                f'<tspan fill="{colors["quiet"]}">  {escape(what)}</tspan></text>',
                f'<path fill="{color}" d="M{LEFT} {y}h{w - r:.1f}a{r:.1f} {r:.1f} 0 0 1 {r:.1f} {r:.1f}v{BAR - 2 * r:.1f}'
                f'a{r:.1f} {r:.1f} 0 0 1 -{r:.1f} {r:.1f}h-{w - r:.1f}z"/>',
                f'<text x="{LEFT + w + 8:.1f}" y="{middle}"{weight}>{v:.0f} MB</text>']
    return '\n'.join(out + ['</svg>', ''])


def main(program, llama, out):
    peak = {}
    for x in rows(program):
        if 'process_peak' in x:
            peak.setdefault((x['model'].removesuffix('.zdram'), x['limit_mb']), x['process_peak'] / 1e6)
    peak.update({x['model']: x['process_peak'] / 1e6 for x in rows(llama) if 'process_peak' in x})
    values = [(who, what, peak[key]) for key, who, what in BARS]
    for mode, colors in COLORS.items():
        with open(f'{out}-{mode}.svg', 'w') as f:
            f.write(draw(values, colors))


if __name__ == '__main__':
    main(*sys.argv[1:])
