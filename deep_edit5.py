"""The pattern of DeepSeek for splitting texts. Run once in the worktree deep, then tools/unicode.py."""
import sys
sys.path.insert(0, '/private/tmp/claude-501/s/054643510231/scratchpad/big/page')
from sub import sub

sub('tools/unicode.py',
    ('''"""Writes src/unicode.inc: the letters, numbers and white space as the original tokenizer library sees them, and its
canonical compositions. Needs `tokenizers`."""
''', '''"""Writes src/unicode.inc: the letters, numbers, white space, marks and signs (punctuation and symbols) as the original
tokenizer library sees them, and its canonical compositions. Needs `tokenizers`."""
'''),
    ("""from tokenizers.normalizers import NFC, NFD
from tokenizers.pre_tokenizers import ByteLevel
""", """from tokenizers import Regex
from tokenizers.normalizers import NFC, NFD
from tokenizers.pre_tokenizers import ByteLevel, Split
"""),
    ('''def runs(characters):
''', '''def found(pattern):
    """Characters that a pattern for one character finds between others."""
    cut, out = Split(Regex(pattern), 'isolated').pre_tokenize_str, set()
    for i in range(0, len(POINTS), 2000):
        part = POINTS[i:i + 2000]
        places = {place for _, place in cut(''.join('a' + chr(c) for c in part) + 'a')}
        out |= {c for n, c in enumerate(part) if (2 * n + 1, 2 * n + 2) in places}
    return out


def runs(characters):
'''),
    ("""    for name, characters in dict(LETTER=letter, NUMBER=number, SPACE=set(POINTS) - letter - number - other).items():
""", """    kinds = dict(LETTER=letter, NUMBER=number, SPACE=set(POINTS) - letter - number - other, MARK=found(r'\\p{M}'),
                 SIGN=found(r'[\\p{P}\\p{S}]'))
    for name, characters in kinds.items():
"""),
)
sub('src/text.hpp',
    ("""    bool wide = false, modern = false; // modern: as for Qwen 2
""", """    bool wide = false, modern = false; // modern: some tokens at the end have names
    enum Rules { GPT2, QWEN, DEEPSEEK } rules = GPT2;
"""),
    ("""    int32_t split;
""", """    int32_t split;      // Text::Rules
"""),
)
sub('src/text.cpp',
    ("""enum Kind { OTHER, LETTER_, NUMBER_, SPACE_ };
""", """enum Kind { OTHER, LETTER_, NUMBER_, SPACE_, MARK_, SIGN_ };
"""),
    ("""    return in(LETTER, c) ? LETTER_ : in(NUMBER, c) ? NUMBER_ : in(SPACE, c) ? SPACE_ : OTHER;
}
""", """    return in(LETTER, c) ? LETTER_ : in(NUMBER, c) ? NUMBER_ : in(SPACE, c) ? SPACE_ : OTHER;
}

// Which others are marks or signs, punctuation and symbols?
Kind finer(uint32_t c) {
    const Kind k = kind(c);
    if (c < 128) return k == OTHER && c > 32 && c < 127 ? SIGN_ : k;
    return k != OTHER ? k : in(MARK, c) ? MARK_ : in(SIGN, c) ? SIGN_ : OTHER;
}
"""),
    ("""// Broken bytes are of kind OTHER.
std::vector<Char> characters(std::string_view s) {
""", """// Broken bytes are of kind OTHER.
std::vector<Char> characters(std::string_view s, Kind (*of)(uint32_t) = kind) {
"""),
    ("""        o.push_back({c == BROKEN ? OTHER : kind(c), at});
    }
    o.push_back({SPACE_, uint32_t(s.size())});
    return o;
}
""", """        o.push_back({c == BROKEN ? OTHER : of(c), at});
    }
    o.push_back({SPACE_, uint32_t(s.size())});
    return o;
}

// The rules of DeepSeek: up to three digits; Chinese characters and kana; and in all that lies between these, every part
// for itself: a sign with ASCII letters, another character with letters, a space and signs with the ends of lines after
// them, spaces up to the last end of a line, spaces.
template <class Cut> void deepseek(std::string_view text, Cut&& cut) {
    const std::vector<Char> c = characters(text, finer);
    const size_t n = c.size() - 1;
    const auto byte = [&](size_t i) { return uint8_t(text[c[i].at]); };
    const auto line = [&](size_t i) { return byte(i) == '\\r' || byte(i) == '\\n'; };
    const auto latin = [&](size_t i) { return (byte(i) | 32u) - 'a' < 26u; };
    const auto east = [&](size_t i) {
        size_t at = c[i].at;
        const uint32_t x = byte(i) < 0xE3 ? 0 : character(text, at);
        return (x >= 0x4E00 && x <= 0x9FA5) || (x >= 0x3040 && x <= 0x30FF);
    };
    for (size_t i = 0, end; i < n; i = end) {
        end = i + 1;
        if (c[i].kind == NUMBER_) {
            while (end < std::min(n, i + 3) && c[end].kind == NUMBER_) end++;
            cut(c[i].at, c[end].at);
            continue;
        }
        const bool here = east(i);
        while (end < n && c[end].kind != NUMBER_ && east(end) == here) end++;
        const auto is = [&](size_t j, Kind k) { return j < end && c[j].kind == k; };
        const auto word = [&](size_t j) { return is(j, LETTER_) || is(j, MARK_); };
        size_t rest = i; // where characters begin that no rule takes
        for (size_t a = i, e; a < end; a = e) {
            e = a + 1;
            if (is(a, SIGN_) && byte(a) < 128 && e < end && latin(e)) {
                while (e < end && latin(e)) e++;
            } else if (word(a) || (word(e) && !is(a, SIGN_) && !line(a))) {
                while (word(e)) e++;
            } else if (is(a, SIGN_) || (byte(a) == ' ' && is(e, SIGN_))) {
                while (is(e, SIGN_)) e++;
                while (e < end && line(e)) e++;
            } else if (is(a, SPACE_)) {
                while (is(e, SPACE_)) e++;
                size_t last = e;
                while (last > a && !line(last - 1)) last--;
                if (last > a)
                    e = last;
                else if (e < end && e - a > 1) // the last one belongs to the next word
                    e--;
            } else
                continue;
            if (rest < a) cut(c[rest].at, c[a].at);
            cut(c[a].at, c[e].at);
            rest = e;
        }
        if (rest < end) cut(c[rest].at, c[end].at);
    }
}
"""),
    ("""        need(f->bytes == bytes && f->split == 1 && f->singles > 0""", """        need(f->bytes == bytes && (f->split == QWEN || f->split == DEEPSEEK) && f->singles > 0"""),
    ("""        wide = true;
        count = f->names;
""", """        wide = true;
        rules = Rules(f->split);
        count = f->names;
"""),
    ("""        wide = vocab > 65536;
        count = f->specials;
""", """        wide = vocab > 65536;
        rules = GPT2;
        count = f->specials;
"""),
    ("""           wide == o.wide && modern == o.modern && names""", """           wide == o.wide && modern == o.modern && rules == o.rules && names"""),
    ("""            if (x == t || (modern && x.size()""", """            if (x == t || (rules == QWEN && x.size()"""),
    ("""        return modern && text.substr(c[i].at + 1, 2)""", """        return rules == QWEN && text.substr(c[i].at + 1, 2)"""),
    ("""template <class Cut> void Text::split(std::string_view text, Cut&& cut) const {
""", """template <class Cut> void Text::split(std::string_view text, Cut&& cut) const {
    if (rules == DEEPSEEK) return deepseek(text, cut);
"""),
    ("""        } else if (modern) {
            // One other""", """        } else if (rules == QWEN) {
            // One other"""),
    ("""    const std::string whole = modern ? composed(text) : std::string();
    if (modern) text = whole;
""", """    const std::string whole = rules == QWEN ? composed(text) : std::string();
    if (rules == QWEN) text = whole;
"""),
)
sub('python/zerodram/text.py',
    ("""def named(tokens, merges, names, start=0, end=0, system='', frames=()):
""", """def named(tokens, merges, names, start=0, end=0, system='', frames=(), rules=1):
"""),
    ("""    messages of a chat like that of Qwen. system: the message in front of a chat without one. frames, for other chats: the
    nine texts that src/text.hpp describes.\"\"\"
""", """    messages of a chat like that of Qwen. system: the message in front of a chat without one. frames, for other chats: the
    nine texts that src/text.hpp describes. rules: how a text is split, 1: like Qwen, 2: like DeepSeek.\"\"\"
"""),
    ("""    return struct.pack('<9i', mark, singles, len(merges), first, len(names), start, end, 1, 36 + len(body)) + body
""", """    return struct.pack('<9i', mark, singles, len(merges), first, len(names), start, end, rules, 36 + len(body)) + body
"""),
    ("""QWEN = (r""", """DEEPSEEK = (r'\\p{N}{1,3}', r'[\\u4e00-\\u9fa5\\u3040-\\u309f\\u30a0-\\u30ff]+'.encode().decode('unicode_escape'),
            r'''[!"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\\r\\n]*|'''
            r'\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+')
QWEN = (r"""),
)
