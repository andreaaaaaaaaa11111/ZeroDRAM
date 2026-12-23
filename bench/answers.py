"""Complete answers to eight questions: what a draft model, a table of likely tokens or a limit changes. Every answer is
a new process, all configurations take turns, and all of one group must write the same text.

    answers.py OUT.jsonl NAME=MODEL[,MEMORY[,DRAFT[,PROGRAM[,OPTION...]]]] ...

MEMORY: limit in MB, 0 for none. PROGRAM: another build, to compare versions. OPTION: of the program, like --gpu.
in_cache: see program.py. Files that differ only in their storage or in their table belong together."""
import sys
import time

from common import append, cached, call, fields, machine, middle, turns

QUESTIONS = [
    'How does a bicycle stay upright?',
    'Write a short story about a lighthouse keeper.',
    'What is the capital of France and why is it famous?',
    'Write a Python function that checks if a number is prime.',
    'Give me three tips to sleep better.',
    'Scrivi una breve lettera di ringraziamento.',
    'Explain what inflation is to a child.',
    'List the planets of the solar system with one fact each.']


def main(out, *configs):
    runs, first, words = {}, machine(), 150
    for i, question in enumerate(QUESTIONS):
        texts = set()
        for c in turns(list(configs), i):
            name, rest = c.split('=', 1)
            path, memory, draft, program, *more = fields(rest, '0', '', '')
            options = ['--memory', memory] * (float(memory) > 0) + ['--draft', draft] * bool(draft) + more
            before = cached(path)
            r = call(program, 'run', path, '--seed', str(i), '--max-tokens', str(words), *options, question)
            texts.add(r['text'])
            runs.setdefault((name, memory, bool(draft), *more), []).append(dict(r, in_cache=before))
        if len(texts) != 1:
            raise SystemExit('the answers differ: ' + question)
    lines = [dict(first, ended=time.strftime('%H:%M'))]
    for (name, memory, draft, *more), r in runs.items():
        total = {k: sum(x[k] for x in r) for k in ('tokens', 'passes', 'guessed', 'right', 'experts', 'experts_read',
                                                   'experts_copied', 'disk_read', 'energy_mj') if k in r[0]}
        speed = [x['tokens_per_second'] for x in r]
        first_ms = [x['first_ms'] for x in r]
        lines.append(dict(name=name, limit_mb=float(memory), draft=draft, options=more, answers=len(r), **total,
                          tokens_per_pass=round(total['tokens'] / total['passes'], 2), tokens_per_second=middle(speed),
                          tokens_per_second_range=[min(speed), max(speed)], first_ms=middle(first_ms),
                          process_peak=max(x['process_peak'] for x in r), in_cache=max(x['in_cache'] for x in r),
                          same_text=True))
    append(out, lines)


if __name__ == '__main__':
    main(*sys.argv[1:])
