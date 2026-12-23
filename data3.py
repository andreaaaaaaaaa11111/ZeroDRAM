"""More varied texts for calibration. python data3.py MODEL OLD.npz OUT.npz [rows] [length]

The tests are those of OLD. The sample texts come from other files or other parts of the sources, and from more of them:
exams (only their training parts, and none of MMLU), textbooks, papers, courts, news, talks of real users. Long documents are
cut to a window, so that a row has several of them."""
import sys

import numpy as np

import data
from data import END, chat, fs, lines, pair, table_of, tok

old, out = sys.argv[2:4]
rows = int(sys.argv[4]) if len(sys.argv) > 4 else 4608
length = int(sys.argv[5]) if len(sys.argv) > 5 else 1024
rng = np.random.default_rng(1)
MOST = 1000  # tokens of a document


def talks(pattern, column='messages', which=0, skip=0, good=lambda r: True, more=()):
    for r in table_of(pattern, [column, *more], which, skip):
        if good(r) and all(m['content'] for m in r[column]):
            yield chat([dict(role=m['role'], content=m['content']) for m in r[column]][:12])


def texts(pattern, column='text', which=0, skip=0):
    for r in table_of(pattern, [column], which, skip):
        yield r[column]


def turns(*sources):
    while True:
        for s in sources:
            yield next(s)


def questions():
    """(question, options, number of the right one, explanation)"""
    def arc():
        for kind in 'Challenge', 'Easy':
            for r in table_of(f'allenai/ai2_arc/ARC-{kind}/train-*', ['question', 'choices', 'answerKey']):
                c = r['choices']
                if r['answerKey'] in c['label']:
                    yield r['question'], c['text'], c['label'].index(r['answerKey']), ''

    def sciq():
        for r in table_of('allenai/sciq/data/train-*', None):
            c = [r['correct_answer'], r['distractor1'], r['distractor2'], r['distractor3']]
            p = rng.permutation(4)
            yield r['question'], [c[i] for i in p], int(np.argmax(p == 0)), r['support']

    def medicine():
        for r in table_of('openlifescienceai/medmcqa/data/train-*', None):
            if 0 <= r['cop'] < 4:
                yield r['question'], [r['opa'], r['opb'], r['opc'], r['opd']], r['cop'], (r['exp'] or '')[:1200]

    def reading():
        for r in table_of('ehovy/race/all/train-*', None):
            yield r['article'] + '\n\n' + r['question'], r['options'], 'ABCD'.index(r['answer']), ''

    def facts():
        for r in table_of('allenai/openbookqa/main/train-*', None):
            c = r['choices']
            yield r['question_stem'], c['text'], c['label'].index(r['answerKey']), ''

    return turns(arc(), medicine(), sciq(), medicine(), reading(), facts())


def exams():
    q = questions()
    while True:
        style, text = rng.integers(4), ''
        for _ in range(1 if style > 1 else rng.integers(2, 7)):
            ask, options, right, why = next(q)
            if style == 1:
                text += f'Question: {ask}\n' + ''.join(f'({x}) {c}\n' for x, c in zip('ABCDE', options)) + \
                    f'Answer: ({"ABCDE"[right]}) {options[right]}\n\n'
                continue
            ask = ask.strip() + ''.join(f'\n{x}. {c}' for x, c in zip('ABCDE', options))
            if style == 0:
                text += ask + f'\nAnswer: {"ABCDE"[right]}\n\n'
            else:
                text = pair(ask, f'The correct answer is **{"ABCDE"[right]}. {options[right]}**.' + ('\n\n' + why if why else ''))
        yield text


def books():
    parts = [texts(f'HuggingFaceTB/cosmopedia/data/{x}/train-*', which=1 if x in ('stanford', 'web_samples_v2') else 0)
             for x in ('stanford', 'openstax', 'khanacademy', 'wikihow', 'stories', 'web_samples_v2', 'auto_math_text')]
    return turns(*parts)


def wiki():
    names = 'en it es fr de pt ru zh ja ar ko pl tr vi nl hi uk sv id cs'.split()
    return turns(*(texts(f'wikimedia/wikipedia/20231101.{x}/train-*', which=-1, skip=2000) for x in names))


SOURCES = dict(
    chat=(lambda: talks(data.CHAT, which=1), .15),
    users=(lambda: talks('allenai/WildChat-1M/data/train-*', 'conversation', 3, more=['toxic'], good=lambda r: not r['toxic']), .13),
    talk=(lambda: talks('HuggingFaceTB/smoltalk/data/all/train-*', which=4), .06),
    world=(lambda: (pair(r['inputs'], r['targets']) for r in
                    table_of('CohereLabs/aya_dataset/data/train-*', ['inputs', 'targets'], skip=20000)), .06),
    code=(lambda: data.code(5000), .13),
    math=(lambda: talks(data.MATH, which=1), .08),
    exam=(exams, .11),
    book=(books, .07),
    web=(lambda: texts('HuggingFaceFW/fineweb-edu/data/CC-MAIN-2024-10/*', which=2), .07),
    wiki=(wiki, .08),
    paper=(lambda: turns(texts('ccdv/pubmed-summarization/document/train-*', 'article'),
                         texts('ccdv/arxiv-summarization/document/train-*', 'article', 1)), .03),
    law=(lambda: turns(texts('coastalcph/lex_glue/scotus/train-*'), texts('coastalcph/lex_glue/eurlex/train-*')), .02),
    news=(lambda: texts('abisee/cnn_dailymail/3.0.0/train-*', 'article'), .01))


def pack(docs, count):
    need, buf, used = count * length, [], 0
    while len(buf) < need:
        text = next(docs)
        if not text or len(text) < 50:
            continue
        if len(text) > 12000:  # only as much as is needed of very long ones
            a = rng.integers(len(text) - 12000 + 1)
            text = text[a:a + 12000]
        t = tok(text, add_special_tokens=False)['input_ids']
        if len(t) > MOST:
            a = 0 if rng.random() < .5 else rng.integers(len(t) - MOST + 1)
            t = t[a:a + MOST]
        buf += t + [END]
        used += 1
    return np.array(buf[:need], 'i4').reshape(count, length), used


def grams(x, n=24):
    """A number for every n tokens in a row."""
    h = np.zeros(len(x) - n + 1, 'u8')
    for i in range(n):
        h = h * np.uint64(1099511628211) + x[i:len(x) - n + 1 + i].astype('u8')
    return h


if __name__ == '__main__':
    given, train = np.load(old), []
    for name, (make, share) in SOURCES.items():
        a, used = pack(make(), max(1, round(rows * share)))
        train.append(a)
        print(name, a.shape, used, 'texts', repr(tok.decode(a[1, :60])), flush=True)
    train = np.concatenate(train)
    seen = np.unique(grams(train.flatten()))
    for name in dict.fromkeys(given['names']):
        both = [np.isin(grams(t), seen).mean() for t in given['test'][given['names'] == name]]
        print(name, 'tests: share of 24 tokens in a row that are also in the samples', np.round(max(both), 3), flush=True)
    rng.shuffle(train)
    np.savez(out, train=train, test=given['test'], names=given['names'])
    print('saved', train.shape, flush=True)
