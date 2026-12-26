"""The chat page: what a model writes becomes text and a few harmless elements, never HTML. Needs node, else only the
form of the file is checked."""
import json
import random
import re
import shutil
import subprocess
import unittest
from pathlib import Path

FILE = Path(__file__).parent.parent / 'src' / 'page.inc'
# A small document, enough for the functions that make elements out of text.
BEGIN = r'''
class Node {
  constructor(tag) { this.tag = tag; this.own = {}; this.children = []; }
  setAttribute(k, v) { this.own[k] = String(v); }
  append(...x) { this.children.push(...x); }
  get childNodes() { return this.children; }
  get tagName() { return this.tag.toUpperCase(); }
  get textContent() { return this.children.map(x => x.textContent ?? String(x)).join(''); }
}
const document = {createElement: t => new Node(t), createElementNS: (_, t) => new Node(t), documentElement: {}};
const show = x => x.tag === 'svg' ? 'svg' : x instanceof Node ? x.tag + Object.entries(x.own).filter(([k]) => !/^(rel|target|type|title|aria-.*|stretchy|form|largeop|movablelimits)$/.test(k)).map(([k, v]) =>
  `.${k}=${v}`).join('') + '(' + x.children.map(show).join('') + ')' : String(x);
'''
END = r'''
const answers = JSON.parse(require('fs').readFileSync(0)).map(s => blocks(s.split('\n')).map(x => show(x[1]())).join(''));
console.log(JSON.stringify({answers, words: Object.fromEntries(Object.entries(WORDS).map(([k, v]) => [k, Object.fromEntries(Object.entries(v).map(([k, x]) =>
  [k, [...new Set([x].flat().join().match(/\{\d\}/g))].sort().join()]))]))}));
'''
EXTRACTS = r'''
const {file, plain} = JSON.parse(require('fs').readFileSync(0)), bare = s => s.replace(/\[page \d+\]|\s/g, '');
const [first] = extracts([file], 'What was the name of the lighthouse keeper?', 6000), given = new Set(first.keys);
console.log(JSON.stringify({parts: [first, extracts([file], 'How many goats did the keeper of the lighthouse have?', 2500, true, given)[0] || {text: '', keys: []},
  extracts([file], 'Quanto pesa la lampada?', 6000)[0], extracts([file], 'Riassumi il documento', 6000)[0], extracts([plain], 'And the lighthouse?', 6000)[0]],
  lost: [file, plain].filter(f => bare(passages(f).map(p => p.text).join('')) !== bare(f.text)).length}));
'''
# Conversations without a browser and without a model: the server is a stand-in that writes the same notes every time.
AROUND = r'''
const window = {}, document = {documentElement: {}}, sessionStorage = {getItem: () => ''}, localStorage = {getItem: () => null, setItem() {}}, indexedDB = {open: () => ({})}, log = {};
const [foresee, awake, folded] = Array(3).fill(() => {});
let early = null;
'''
COMPRESS = r'''
(async () => {
  const {talk: spoken, notes, context} = JSON.parse(require('fs').readFileSync(0)), asked = [], out = {asked}, words = s => (s.match(/\S+/g) || []).length;
  let broken = false;
  globalThis.fetch = async (path, o) => {
    const b = JSON.parse(o.body), size = b.messages.reduce((n, m) => n + words(m.content) + FRAME, 0);
    if (path === '/engine/tokens') return new Response(JSON.stringify({prompt_tokens: size, tokens: b.texts.map(words)}));
    asked.push({size, most: b.max_tokens, messages: b.messages});
    if (broken) throw Object.assign(new Error('stopped'), {name: 'AbortError'});
    return new Response(notes.split(/(?<= )/).map(x => `data: ${JSON.stringify({choices: [{delta: {content: x}}]})}\n\n`).join('') + 'data: [DONE]\n\n');
  };
  engine = {settings: {context}, model: {file: 'a', thoughts: 'choice'}};
  const x = fresh(), roles = ['user', 'assistant'], see = () => history(x, x.at), up = i => path(x)[i].id;
  spoken.forEach((text, i) => put(x, x.at, roles[i % 2], {text}));
  const whole = JSON.stringify(path(x).map(n => n.text));
  await count(x);
  out.before = [total(x, x.at), see().length];
  broken = true;
  out.stopped = [await press(x), path(x).some(n => n.brief)];
  broken = false;
  out.pressed = await press(x);
  out.places = path(x).flatMap((n, i) => n.brief ? [i] : []);
  out.after = [total(x, x.at), counted.total];
  out.seen = see();
  out.same = whole === JSON.stringify(path(x).map(n => n.text));
  out.again = await press(x);
  const q = put(x, x.at, 'user', question(x, x.at, 'Which harbour did the Bellerophon leave from?', []));
  await seek(x, q, new AbortController().signal);
  out.back = [q.parts?.map(p => p.text), see().at(-1).content];
  const end = out.places[0], late = put(x, q.up, 'user', question(x, q.up, 'What about the ' + path(x, q.up)[end].text.split(' ').at(-2) + ' then?', []));
  await seek(x, late, new AbortController().signal);
  out.late = late.parts?.map(p => p.text);
  out.others = [];
  for (const s of ['Thanks, and what about this?', 'What did you tell me about the Bellerophon?']) {
    const n = put(x, q.up, 'user', question(x, q.up, s, []));
    await seek(x, n, new AbortController().signal);
    out.others.push(n.parts?.map(p => p.text) ?? null);
  }
  engine.settings.context = 16384; // there is room for a whole file
  const file = {name: 'a.txt', pages: 1, text: 'Something else. '.repeat(500)}, both = put(x, q.up, 'user', question(x, q.up, 'What does it say about the Bellerophon?', [file]));
  await seek(x, both, new AbortController().signal);
  out.both = [both.parts.map(p => p.name), said(both).startsWith('<file name="a.txt">'), far(x, both.id, []).looks];
  x.at = up(3); // another branch, from before the notes
  out.branch = see().length;
  console.log(JSON.stringify(out));
})();
'''
SOBER = r'''
const plain = x => sober(x, x.at), one = s => { const x = fresh(); put(x, x.at, 'user', {text: s}); return x; }, more = one('hi');
put(more, more.at, 'assistant', {text: '\u{1F600}'});
put(more, more.at, 'user', {text: 'go on'});
console.log(JSON.stringify([...JSON.parse(require('fs').readFileSync(0)).map(s => plain(one(s))), plain(more)]));
'''
CASES = [
    # text
    ('Hi **you**, *me* and `a <b>`.', 'p(Hi strong(you), em(me) and code(a <b>).)'),
    ('a\nb  \nc', 'p(a\nbbr()c)'),
    ('2 * 3 * 4 and snake_case_name', 'p(2 * 3 * 4 and snake_case_name)'),
    ('**a *b* c** ~~d~~ \\*e\\*', 'p(strong(a em(b) c) s(d) *e*)'),
    ('# A\n\n### B #\n---', 'h1(A)h3(B)hr()'),
    ('> a\n> - b\n\nc', 'blockquote(p(a)ul(li(b)))p(c)'),
    # nothing of this may become an element or a link that does something
    ('<img src=x onerror=alert(1)><script>x</script>', 'p(<img src=x onerror=alert(1)><script>x</script>)'),
    ('[a](javascript:alert(1)) [b](data:text/html,x) ![c](//d.example/x)', 'p(span(a) span(b) span(c))'),
    ('[a](https://b.example/c_(d)?e=1) https://f.example/g.', 'p(a.href=https://b.example/c_(d)?e=1(a) a.href=https://f.example/g(https://f.example/g).)'),
    ('$\\text{<img src=x onerror=alert(1)>}$', 'p(math(mrow(mtext(<img\u00a0src=x\u00a0onerror=alert(1)>))))'),
    # lists
    ('1. a\n   - b\n   - c\n     d\n2. e\n\n   f\n\n3. g', 'ol.start=1(li(aul(li(b)li(c\nd)))li(ep(f))li(g))'),
    ('* a\n+ b\n\n4) c', 'ul(li(a)li(b))ol.start=4(li(c))'),
    ('- [ ] a\n- [x] b', 'ul(li(☐ a)li(☑ b))'),
    # tables
    ('| a | b |\n|:-:|--:|\n| 1 \\| 2 | $x$ |\n| 3 |\n\nd', 'div.class=scroll(table(thead(tr(th.class=center(a)th.class=right(b)))tbody(tr(td.class=center(1 | 2)td.class=right('
     'math(mrow(mi(x)))))tr(td.class=center(3)td.class=right()))))p(d)'),
    ('a | b\nc', 'p(a | b\nc)'),
    # a table right below a line of text, a list or a quote
    ('**A:**\n| b | c |\n|---|---|\n| 10 | d |\ne', 'p(strong(A:))div.class=scroll(table(thead(tr(th(b)th(c)))tbody(tr(td(10)td(d)))))p(e)'),
    ('- a\n| b |\n|---|\n| c |\n\n> d\n| e |\n|---|\n| f |', 'ul(li(a))div.class=scroll(table(thead(tr(th(b)))tbody(tr(td(c)))))blockquote(p(d))'
     'div.class=scroll(table(thead(tr(th(e)))tbody(tr(td(f)))))'),
    ('1. a\n   | b |\n   |---|\n   | c |\n2. d', 'ol.start=1(li(adiv.class=scroll(table(thead(tr(th(b)))tbody(tr(td(c))))))li(d))'),
    ('| a | b |\n|---|--:|\n| ' + 'c ' * 30 + '| 1 |\n---', 'div.class=scroll(table(thead(tr(th.class=long(a)th.class=right(b)))tbody(tr(td.class=long(' + ('c ' * 30).strip() +
     ')td.class=right(1)))))hr()'),
    # formulas
    ('$5 and $10', 'p($5 and $10)'),
    ('$x_i^2 \\le \\frac{1}{2}$', 'p(math(mrow(msubsup(mi(x)mi(i)mn(2))mo(≤)mfrac(mn(1)mn(2)))))'),
    ('\\(\\sqrt[3]{x}\\)', 'p(math(mrow(mroot(mi(x)mn(3)))))'),
    ('$$\n\\sum_{k=1}^n k\n$$', 'div.class=scroll(math.display=block(mrow(munderover(mo(∑)mrow(mi(k)mo(=)mn(1))mi(n))mi(k))))'),
    ('\\[ \\begin{pmatrix} a & b \\\\ c & d \\end{pmatrix} \\]', 'div.class=scroll(math.display=block(mrow(mrow(mo(()mtable(mtr(mtd(mi(a))mtd(mi(b)))mtr(mtd(mi(c))mtd(mi(d))))mo())))))'),
    ('$\\unknown{x}$ $\\frac{1}$ ${$', 'p(code(\\unknown{x}) code(\\frac{1}) code({))'),
    # code, also while it is being written
    ('```py\nif x:  # why\n    return "a"', 'div.class=code(div(span.class=grow(py)button.class=icon(svg))pre(code(span.class=k(if) x:  span.class=c(# why)\n    '
     'span.class=k(return) span.class=s("a"))))'),
    ('~~~\n```\n~~~\na', 'div.class=code(div(span.class=grow(text)button.class=icon(svg))pre(code(```)))p(a)'),
]


def page():
    text = FILE.read_text()
    assert text.startswith('R"page(<!doctype html>') and text.endswith('</html>\n)page"\n') and text.count(')page"') == 1
    return text[7:-8]


class Page(unittest.TestCase):
    def test_file(self):
        """One file without anything from elsewhere, that the content security policy of the server allows."""
        text = page()
        for tag in 'style', 'script':
            self.assertEqual((text.count(f'<{tag}>'), text.count(f'<{tag}'), text.count(f'</{tag}>')), (1, 1, 1))
        plain = re.sub(r'<(style|script)>.*?</\1>', '', text, flags=re.S)
        self.assertNotRegex(plain, r'\s(style|on\w+)=')
        script = re.search('<script>(.*)</script>', text, re.S)[1]
        self.assertNotRegex(script, r'(inner|outer)HTML|insertAdjacent|document\.write|\beval\(|new Function|set\w*\(.style')
        link = "id: 'version', title: t('news'), target: '_blank', rel: 'noopener', href: 'https://github.com/"  # opens in the browser
        self.assertEqual(text.count(link), 1)
        self.assertEqual({x for x in re.findall(r'https?://[\w.]+', text.replace(link, ''))}, {'http://www.w3.org'})

    def run_script(self, end, data, talks=False):
        """The functions of the page that need no browser, then end. talks: with those for conversations."""
        script = re.search('<script>(.*)</script>', page(), re.S)[1]
        last = script.index('// While somebody writes') if talks else script.index('// ---', script.index('function extracts('))
        script = (AROUND if talks else BEGIN) + "const navigator = {language: 'en'};" + script[:last] + end
        r = subprocess.run(['node', '-e', script], input=json.dumps(data), capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        return json.loads(r.stdout)

    @unittest.skipUnless(shutil.which('node'), 'node is missing')
    def test_emojis(self):
        """Answers have none, unless somebody asks for them."""
        without = ['Hi!', 'Answer without emojis, please', 'rispondi senza emoji', 'Non usare troppe emoji', "Don't use any emoji.", 'smile at the camera']
        wanted = ['Write five emojis for a birthday', 'Aggiungi qualche faccina', 'Non ti capisco. Usa le emoji!', 'What does this emoji mean?']
        self.assertEqual(self.run_script(SOBER, without + wanted, True), [True] * len(without) + [False] * len(wanted) + [True])

    @unittest.skipUnless(shutil.which('node'), 'node is missing')
    def test_long_files(self):
        """Of a file that is too long, the passages go to the model that have to do with the question."""
        rng = random.Random(1)
        words = [''.join(rng.choice('bcdfglmnprst') + rng.choice('aeiou') for _ in range(rng.randint(2, 4))) for _ in range(900)]
        line = lambda: ' '.join(rng.choice(words) for _ in range(rng.randint(6, 16))).capitalize() + '.'
        pages = [[' '.join(line() for _ in range(rng.randint(3, 9))) for _ in range(4)] for _ in range(300)]
        pages[186][2] += ' The keeper of the lighthouse was called Ambrose Tully and had eleven goats.'
        pages[240][1] = 'Nel faro c\'è una lampada che pesa quarantadue chili. ' + pages[240][1]
        text = '\n\n'.join(f'[page {i + 1}]\n' + '\n\n'.join(p) for i, p in enumerate(pages))
        out = self.run_script(EXTRACTS, dict(file=dict(name='a.pdf', pages=300, text=text), plain=dict(name='b.txt', text='x' * 5000 + '\n\n' + text)))
        first, later, italian, whole, plain = out['parts']
        self.assertEqual(out['lost'], 0)  # the passages are the text
        for part, most in (first, 6000), (later, 2500), (italian, 6000), (whole, 6000), (plain, 6000):
            self.assertLess(len(part['text']) / 3.4, most * 1.1)
        self.assertIn('Ambrose Tully', first['text'])
        self.assertIn('page 187', first['where'])
        self.assertTrue(first['text'].startswith('[page 1]\n' + pages[0][0]))  # how the file begins
        self.assertEqual(set(first['keys']) & set(later['keys']), set())
        self.assertNotIn('Ambrose Tully', later['text'])  # it was given before
        self.assertIn('quarantadue', italian['text'])
        self.assertGreater(len(whole['where']), 15)  # nothing to look for: a little from everywhere
        self.assertGreater(int(whole['where'][-1].split()[1]), 280)
        self.assertIn('Ambrose Tully', plain['text'])

    @unittest.skipUnless(shutil.which('node'), 'node is missing')
    def test_compression(self):
        """Notes take the place of the old messages for the model. The conversation itself stays as it is."""
        rng = random.Random(2)
        words = [''.join(rng.choice('bcdfglmnprst') + rng.choice('aeiou') for _ in range(rng.randint(2, 4))) for _ in range(900)]
        talk = [' '.join(rng.choice(words) for _ in range(20 + 130 * (i % 2))) for i in range(24)]
        talk[4] += ' The Bellerophon left the harbour of Leith on a Tuesday.'
        notes = 'Ship: Bellerophon. Open: nothing.'
        out = self.run_script(COMPRESS, dict(talk=talk, notes=notes, context=4096), True)
        self.assertEqual(out['before'][1], 24)
        self.assertEqual(out['stopped'], [False, False])  # as if nothing had happened
        self.assertTrue(out['pressed'] and out['same'])
        self.assertEqual(out['asked'][0]['messages'], out['asked'][1]['messages'])
        full = [dict(role=('user', 'assistant')[i % 2], content=x) for i, x in enumerate(talk)]
        self.assertEqual(out['asked'][1]['messages'][:-1], full)  # so the model has read all but the last message before
        place, = out['places']
        self.assertEqual(place % 2, 1)  # after an answer
        system, *left = out['seen']
        self.assertEqual((system['role'], left), ('system', full[place + 1:]))
        self.assertIn(f'<summary>\n{notes}\n</summary>', system['content'])
        self.assertGreater(len(left), 1)  # the last messages stay
        self.assertLess(out['after'][0], .5 * out['before'][0])
        self.assertFalse(out['again'])  # there is nothing left to compress
        (passage,), message = out['back']
        self.assertIn('harbour of Leith', passage)
        self.assertLess(len(passage), 2500)
        self.assertTrue(message.startswith('<earlier>') and message.endswith('leave from?'))
        self.assertIn(talk[place].split()[-2], out['late'][0])  # from the last old answer, which nobody has replied to
        nothing, (said,) = out['others']
        self.assertIsNone(nothing)
        self.assertIn('harbour of Leith', said)
        self.assertEqual(out['both'], [['a.txt', ''], True, False])  # the file first, whole, so nobody needs to look into it later
        self.assertEqual(out['branch'], 4)
        # More than the model can read at once, for instance after a change of the model: several times, always with room to write.
        out = self.run_script(COMPRESS, dict(talk=talk, notes=notes, context=1024), True)
        self.assertTrue(out['pressed'] and out['same'])
        self.assertGreater(len(out['places']), 2)
        for x in out['asked'][1:]:
            self.assertLess(x['size'] + 100, 1024)
            self.assertGreater(x['most'], 100)
        self.assertIn(notes, out['asked'][-1]['messages'][0]['content'])  # with what the earlier notes say
        self.assertLess(out['after'][0], 1024 / 2)

    @unittest.skipUnless(shutil.which('node'), 'node is missing')
    def test_text(self):
        out = self.run_script(END, [c for c, _ in CASES])
        for (text, want), got in zip(CASES, out['answers']):
            with self.subTest(text):
                self.assertEqual(got, want)
        self.assertEqual(out['words']['en'], out['words']['it'])


if __name__ == '__main__':
    unittest.main()
