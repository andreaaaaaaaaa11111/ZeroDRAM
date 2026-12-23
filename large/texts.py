"""Sample texts and test texts from public data sets on huggingface.co: texts.py MODEL OUT.npz

train: about 4,600 rows of 1,024 tokens from 15 kinds of sources, for the statistics, the fits and the tuning.
test, names: 8 rows from each of 6 kinds of sources, and 96 rows with exam questions (MMLU) and their answers. A sample
that has 24 tokens in a row in common with a test is left out.

The data sets are read in small pieces, so little of them is downloaded. MODEL: folder with the tokenizer."""
import json
import sys

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from transformers import AutoTokenizer

from compress import EXAM, log

ROWS, LENGTH = 4608, 1024
MOST = 1000  # tokens of a document among the samples
tok = AutoTokenizer.from_pretrained(sys.argv[1])
END = tok.convert_tokens_to_ids('<|endoftext|>')
fs = HfFileSystem()
rng = np.random.default_rng(1)


def encode(text):
    return tok(text, add_special_tokens=False)['input_ids']


# ------------------------------------------------------------------------------------------------- reading data sets
def table(pattern, columns=None, which=0, skip=0):
    """Rows of a parquet file that matches."""
    path = sorted(fs.glob('datasets/' + pattern))[which]
    with fs.open(path, block_size=1 << 20) as f:
        for b in pq.ParquetFile(f, buffer_size=1 << 18, pre_buffer=False).iter_batches(32, columns=columns):
            if skip >= len(b):
                skip -= len(b)
                continue
            yield from b.to_pylist()


def lines(pattern):
    with fs.open(sorted(fs.glob('datasets/' + pattern))[0], block_size=1 << 20) as f:
        for line in f:
            yield json.loads(line)


def chat(messages):
    return tok.apply_chat_template([dict(role=m['role'], content=m['content']) for m in messages], tokenize=False)


def pair(question, answer):
    return chat([dict(role='user', content=question), dict(role='assistant', content=answer)])


def texts(pattern, column='text', which=0, skip=0):
    for r in table(pattern, [column], which, skip):
        yield r[column]


def talks(pattern, column='messages', which=0, skip=0, good=lambda r: True, more=()):
    for r in table(pattern, [column, *more], which, skip):
        if good(r) and all(m['content'] for m in r[column]):
            yield chat(r[column][:12])


def world(skip=0):
    for r in table('CohereLabs/aya_dataset/data/train-*', ['inputs', 'targets'], skip=skip):
        yield pair(r['inputs'], r['targets'])


def code(skip=0):
    for i, r in enumerate(lines('m-a-p/CodeFeedback-Filtered-Instruction/*.jsonl')):
        if i >= skip:
            yield pair(r['query'], r['answer'])


def turns(*sources):
    while True:
        for s in sources:
            yield next(s)


CHAT = 'HuggingFaceH4/ultrachat_200k/data/train_sft-*'
MATH = 'AI-MO/NuminaMath-CoT/data/train-*'
WEB = 'HuggingFaceFW/fineweb-edu/data/CC-MAIN-2024-10/*'
WIKI = 'wikimedia/wikipedia/20231101.{}/train-*'
PAGES = 'HuggingFaceFW/fineweb-2/data/{}/train/000_00000*'


# ------------------------------------------------------------------------------------------------------------- tests
def ordinary():
    """8 rows of every kind, from behind the first documents of each source."""
    def wiki():
        for t in turns(*(texts(WIKI.format(x)) for x in 'it es fr de pt ru zh ja ar ko pl tr vi nl hi uk'.split())):
            yield t[:3000]

    sources = dict(
        chat=((chat(r['messages']) for r in table(CHAT, ['messages'])), .24),
        world=(world(), .10),
        code=(code(), .16),
        math=((chat(r['messages']) for r in table(MATH, ['messages'])), .10),
        web=((t[:6000] for t in texts(WEB)), .20),
        wiki=(wiki(), .20))

    def pack(docs, count):
        buf = []
        while len(buf) < count * LENGTH:
            text = next(docs)
            if text and len(text) >= 50:
                buf += encode(text)[:3000] + [END]
        return np.array(buf[:count * LENGTH], 'i4').reshape(count, LENGTH)

    for name, (docs, share) in sources.items():
        pack(docs, max(1, round(ROWS * share)))
        yield name, pack(docs, 8)


def exam(rows=96):
    """Questions with four possible answers, one after the other, so all but the first of a row come with examples."""
    word, colon, letters = EXAM
    assert encode('Answer: A') == [word, colon, letters[0]] and [encode(' ' + x)[0] for x in 'ABCD'] == list(letters)
    asked = list(table('cais/mmlu/all/test-*'))
    start = encode('The following are multiple choice questions (with answers).\n\n')
    out, row = [], []
    for i in np.random.default_rng(0).permutation(len(asked)):
        q = asked[i]
        text = q['question'].strip() + ''.join(f'\n{x}. {c}' for x, c in zip('ABCD', q['choices']))
        piece = encode(text + f'\nAnswer: {"ABCD"[q["answer"]]}\n\n')
        if len(piece) > 400:
            continue
        row = row or list(start)
        if len(row) + len(piece) <= LENGTH:
            row += piece
            continue
        out.append((row + piece)[:LENGTH])
        row = []
        if len(out) == rows:
            return np.array(out, 'i4')


# ----------------------------------------------------------------------------------------------------------- samples
def questions():
    """(question, options, number of the right one, explanation) from the training parts of other exams."""
    def arc():
        for kind in 'Challenge', 'Easy':
            for r in table(f'allenai/ai2_arc/ARC-{kind}/train-*', ['question', 'choices', 'answerKey']):
                c = r['choices']
                if r['answerKey'] in c['label']:
                    yield r['question'], c['text'], c['label'].index(r['answerKey']), ''

    def science():
        for r in table('allenai/sciq/data/train-*'):
            c = [r['correct_answer'], r['distractor1'], r['distractor2'], r['distractor3']]
            p = rng.permutation(4)
            yield r['question'], [c[i] for i in p], int(np.argmax(p == 0)), r['support']

    def medicine():
        for r in table('openlifescienceai/medmcqa/data/train-*'):
            if 0 <= r['cop'] < 4:
                yield r['question'], [r['opa'], r['opb'], r['opc'], r['opd']], r['cop'], (r['exp'] or '')[:1200]

    def reading():
        for r in table('ehovy/race/all/train-*'):
            yield r['article'] + '\n\n' + r['question'], r['options'], 'ABCD'.index(r['answer']), ''

    def facts():
        for r in table('allenai/openbookqa/main/train-*'):
            c = r['choices']
            yield r['question_stem'], c['text'], c['label'].index(r['answerKey']), ''

    return turns(arc(), medicine(), science(), medicine(), reading(), facts())


def exams():
    """Questions in several styles."""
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
                text = pair(ask, f'The correct answer is **{"ABCDE"[right]}. {options[right]}**.' +
                            ('\n\n' + why if why else ''))
        yield text


def samples():
    """Other files or other parts of the sources than the tests, and more kinds. Long documents are cut to a window, so
    a row has several of them.

    The share of a kind of text decides how many bits its experts get. A language has experts of its own, which other
    texts do not use, so languages need more than their part of what people ask. Qwen has many experts for Chinese."""
    def languages(pattern, *names):
        long = lambda docs: (t for t in docs if len(t) > 800)
        return turns(*(long(texts(pattern.format(x), which=-1, skip=1000 + 2000 * names[:i].count(x)))
                       for i, x in enumerate(names)))

    def users(good):
        return talks('allenai/WildChat-1M/data/train-*', 'conversation', 3, more=['toxic', 'language'],
                     good=lambda r: not r['toxic'] and good(r['language']))

    def experts():
        for r in lines('shareAI/ShareGPT-Chinese-English-90k/shareGPT/computer_zh_26k.jsonl'):
            yield chat([dict(role=k, content=m[k2]) for m in r['conversation'][:6]
                        for k, k2 in (('user', 'human'), ('assistant', 'assistant'))])

    main = 'it es fr de pt ru zh ja ar ko'.split()
    more = 'en pl tr vi nl hi uk sv id cs el ro hu da fi th fa he bn ca'.split()
    main2 = 'ita_Latn spa_Latn fra_Latn deu_Latn por_Latn rus_Cyrl cmn_Hani jpn_Jpan arb_Arab kor_Hang'.split()
    more2 = ('pol_Latn tur_Latn vie_Latn nld_Latn hin_Deva ukr_Cyrl swe_Latn ind_Latn ces_Latn ell_Grek ron_Latn '
             'hun_Latn dan_Latn fin_Latn tha_Thai fas_Arab heb_Hebr ben_Beng').split()
    cosmopedia = 'stanford', 'openstax', 'khanacademy', 'wikihow', 'stories', 'web_samples_v2', 'auto_math_text'
    sources = dict(
        chat=(talks(CHAT, which=1), .07),
        users=(turns(users(lambda x: x == 'English'), users(lambda x: x == 'Chinese'),
                     users(lambda x: x not in ('English', 'Chinese'))), .13),
        talk=(talks('HuggingFaceTB/smoltalk/data/all/train-*', which=4), .03),
        world=(world(20000), .11),
        code=(code(5000), .12),
        math=(talks(MATH, which=1), .08),
        exam=(exams(), .11),
        book=(turns(*(texts(f'HuggingFaceTB/cosmopedia/data/{x}/train-*', which=i in (0, 5))
                      for i, x in enumerate(cosmopedia))), .05),
        web=(texts(WEB, which=2), .06),
        wiki=(languages(WIKI, *main, *more, *main), .10),
        pages=(languages(PAGES, *main2, *more2, *main2), .05),
        china=(turns(texts(WIKI.format('zh'), which=-2, skip=1000), experts(),
                     texts(PAGES.format('cmn_Hani'), skip=9000)), .06),
        paper=(turns(texts('ccdv/pubmed-summarization/document/train-*', 'article'),
                     texts('ccdv/arxiv-summarization/document/train-*', 'article', 1)), .01),
        law=(turns(texts('coastalcph/lex_glue/scotus/train-*'), texts('coastalcph/lex_glue/eurlex/train-*')), .01),
        news=(texts('abisee/cnn_dailymail/3.0.0/train-*', 'article'), .01))
    assert abs(sum(share for _, share in sources.values()) - 1) < 1e-9

    def pack(docs, count):
        buf = []
        while len(buf) < count * LENGTH:
            text = next(docs)
            if not text or len(text) < 50:
                continue
            if len(text) > 12000:  # only as much as is needed of very long ones
                a = rng.integers(len(text) - 12000 + 1)
                text = text[a:a + 12000]
            t = encode(text)
            if len(t) > MOST:
                a = 0 if rng.random() < .5 else rng.integers(len(t) - MOST + 1)
                t = t[a:a + MOST]
            buf += t + [END]
        return np.array(buf[:count * LENGTH], 'i4').reshape(count, LENGTH)

    for name, (docs, share) in sources.items():
        yield name, pack(docs, max(1, round(ROWS * share)))


def grams(x, n=24):
    """A number for every n tokens in a row [rows, length-n+1]."""
    h = np.zeros((len(x), x.shape[1] - n + 1), 'u8')
    for i in range(n):
        h = h * np.uint64(1099511628211) + x[:, i:x.shape[1] - n + 1 + i].astype('u8')
    return h


def main():
    test, train = [], []
    for name, rows in [*ordinary(), ('mmlu', exam())]:
        log('test', name, rows.shape, repr(tok.decode(rows[0, :30])))
        test.append((name, rows))
    for name, rows in samples():
        log('samples', name, rows.shape, repr(tok.decode(rows[1, :30])))
        train.append(rows)
    names = np.array([name for name, rows in test for _ in rows])
    test, train = np.concatenate([rows for _, rows in test]), np.concatenate(train)
    rng.shuffle(train)
    clean = ~np.isin(grams(train), np.unique(grams(test))).any(1)
    train = train[clean][:clean.sum() // 16 * 16]
    np.savez(sys.argv[2], train=train, test=test, names=names)
    log(f'{(~clean).sum()} samples had something in common with a test, {len(train)} are left')


if __name__ == '__main__':
    main()
