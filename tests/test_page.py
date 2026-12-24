"""The chat page: what a model writes becomes text and a few harmless elements, never HTML. Needs node, else only the
form of the file is checked."""
import json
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

    @unittest.skipUnless(shutil.which('node'), 'node is missing')
    def test_text(self):
        script = re.search('<script>(.*)</script>', page(), re.S)[1]
        script = BEGIN + "const navigator = {language: 'en'};" + script[:script.index('// ---', script.index('function render('))] + END
        r = subprocess.run(['node', '-e', script], input=json.dumps([c for c, _ in CASES]), capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        out = json.loads(r.stdout)
        for (text, want), got in zip(CASES, out['answers']):
            with self.subTest(text):
                self.assertEqual(got, want)
        self.assertEqual(out['words']['en'], out['words']['it'])


if __name__ == '__main__':
    unittest.main()
