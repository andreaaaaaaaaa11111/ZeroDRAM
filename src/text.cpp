#include "text.hpp"
#include <algorithm>
#include <cstring>
#include <queue>
#include <stdexcept>

namespace zd {
namespace {
#include "unicode.inc"

constexpr uint32_t NONE = ~0u; // instead of a part

enum Kind { OTHER, LETTER_, NUMBER_, SPACE_, MARK_, SIGN_, UPPER_, LOWER_ };

template <size_t N> bool in(const uint32_t (&t)[N], uint32_t c) { return (std::upper_bound(t, t + N, c) - t) & 1; }

Kind kind(uint32_t c) {
    if (c < 128)
        return (c | 32) - 'a' < 26u ? LETTER_ : c - '0' < 10u ? NUMBER_ : c == 32 || c - 9 < 5u ? SPACE_ : OTHER;
    return in(LETTER, c) ? LETTER_ : in(NUMBER, c) ? NUMBER_ : in(SPACE, c) ? SPACE_ : OTHER;
}

// Which others are marks or signs, punctuation and symbols?
Kind finer(uint32_t c) {
    const Kind k = kind(c);
    if (c < 128) return k == OTHER && c > 32 && c < 127 ? SIGN_ : k;
    return k != OTHER ? k : in(MARK, c) ? MARK_ : in(SIGN, c) ? SIGN_ : OTHER;
}

Kind marked(uint32_t c) { return finer(c) == MARK_ ? LETTER_ : kind(c); }

// Letters without a case and marks are LETTER_ and MARK_.
Kind cased(uint32_t c) {
    if (c < 128) return c - 'a' < 26u ? LOWER_ : c - 'A' < 26u ? UPPER_ : kind(c);
    const Kind k = kind(c);
    return k == LETTER_ ? (in(LOWER, c) ? LOWER_ : in(UPPER, c) ? UPPER_ : LETTER_) : k == OTHER && in(MARK, c) ? MARK_ : k;
}

// A character of a text.
struct Char {
    Kind kind;
    uint32_t at;
};

// Broken bytes are of kind OTHER.
std::vector<Char> characters(std::string_view s, Kind (*of)(uint32_t) = kind) {
    std::vector<Char> o;
    o.reserve(s.size() + 1);
    for (size_t i = 0; i < s.size();) {
        const uint32_t at = uint32_t(i), c = character(s, i);
        o.push_back({c == BROKEN ? OTHER : of(c), at});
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
    const auto line = [&](size_t i) { return byte(i) == '\r' || byte(i) == '\n'; };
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

// 's 't 're 've 'm 'll 'd at a place: how many characters? any: also with capitals.
size_t shortened(std::string_view text, size_t at, bool any) {
    if (at >= text.size() || text[at] != '\'') return 0;
    static constexpr std::string_view tail[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    for (auto t : tail) {
        const std::string_view x = text.substr(at + 1, t.size());
        if (x == t || (any && x.size() == t.size() &&
                       std::equal(x.begin(), x.end(), t.begin(), [](char a, char b) { return (a | 32) == b; })))
            return 1 + t.size();
    }
    return any && text.substr(at + 1, 2) == "\u017F" ? 2 : 0; // the long s is an s, too
}

// The rules of gpt-oss: one other character, capitals and small letters, where marks and letters without a case are both, and a
// short form behind them; the same with capitals only; up to three digits; a space and others with the ends of lines and
// strokes after them; spaces up to the last end of a line; spaces.
template <class Cut> void openai(std::string_view text, Cut&& cut) {
    const std::vector<Char> c = characters(text, cased);
    const size_t n = c.size() - 1;
    const auto is = [&](size_t i, char x) { return i < n && text[c[i].at] == x; };
    const auto line = [&](size_t i) { return is(i, '\r') || is(i, '\n'); };
    const auto of = [&](size_t i, Kind k) { return i < n && c[i].kind == k; };
    const auto both = [&](size_t i) { return of(i, LETTER_) || of(i, MARK_); };
    const auto capitals = [&](size_t i) {
        while (of(i, UPPER_) || both(i)) i++;
        return i;
    };
    // The end of capitals and then at least one that is no capital. Without one: i.
    const auto word = [&](size_t i) {
        size_t e = capitals(i);
        if (of(e, LOWER_)) {
            while (of(e, LOWER_) || both(e)) e++;
            return e;
        }
        while (e > i && !both(e - 1)) e--;
        return e;
    };
    for (size_t i = 0, e; i < n; i = e) {
        const Kind k = c[i].kind;
        const bool letter = k == LETTER_ || k == UPPER_ || k == LOWER_;
        const size_t from = letter || k == NUMBER_ || line(i) ? i : i + 1; // behind the other character
        e = word(from);
        if (e == from) e = k == MARK_ ? word(i) : capitals(from);
        if (e > from || k == MARK_) {
            if (const size_t m = shortened(text, c[e].at, true))
                for (const size_t to = c[e].at + m; e < n && c[e].at < to;) e++;
        } else if (k == NUMBER_) {
            for (e = i + 1; e < i + 3 && of(e, NUMBER_);) e++;
        } else if (size_t a = i + is(i, ' '); of(a, OTHER) || of(a, MARK_)) {
            for (e = a; of(e, OTHER) || of(e, MARK_);) e++;
            while (line(e) || is(e, '/')) e++;
        } else {
            for (e = i + 1; of(e, SPACE_);) e++;
            size_t last = e;
            while (last > i && !line(last - 1)) last--;
            if (last > i)
                e = last;
            else if (e < n && e - i > 1) // the last one belongs to the next word
                e--;
        }
        cut(c[i].at, c[e].at);
    }
}
} // namespace

size_t whole(std::string_view s) {
    for (size_t n = 1; n <= 3 && n <= s.size(); n++) {
        const uint8_t b = uint8_t(s[s.size() - n]);
        if ((b & 0xC0) == 0x80) continue;
        return b >= 0xF0   ? s.size() - (n < 4 ? n : 0)
               : b >= 0xE0 ? s.size() - (n < 3 ? n : 0)
               : b >= 0xC0 ? s.size() - (n < 2 ? n : 0)
                           : s.size();
    }
    return s.size();
}

// Finds a character in a sorted table of pairs or runs.
template <size_t N, size_t M> const uint32_t* find(const uint32_t (&t)[N][M], uint32_t c) {
    const auto* p = std::upper_bound(t, t + N, c, [](uint32_t x, const uint32_t (&row)[M]) { return x < row[0]; });
    return p == t ? nullptr : p[-1];
}

// Combining class of a character.
uint32_t rank(uint32_t c) {
    const uint32_t* p = c < 0x300 ? nullptr : find(CLASSES, c);
    return p && c < p[1] ? p[2] : 0;
}

constexpr uint32_t SYLLABLE = 0xAC00, L = 0x1100, V = 0x1161, T = 0x11A7; // Hangul

void divide(uint32_t c, std::vector<uint32_t>& out) {
    if (c - SYLLABLE < 11172) {
        const uint32_t s = c - SYLLABLE;
        out.push_back(L + s / 588);
        out.push_back(V + s % 588 / 28);
        if (s % 28) out.push_back(T + s % 28);
        return;
    }
    if (const uint32_t* p = find(PAIRS, c); p && p[0] == c) {
        divide(p[1], out);
        if (p[2]) divide(p[2], out);
    } else
        out.push_back(c);
}

// The character that two others form, or 0.
uint32_t unite(uint32_t a, uint32_t b) {
    if (a - L < 19 && b - V < 21) return SYLLABLE + ((a - L) * 21 + b - V) * 28;
    if (a - SYLLABLE < 11172 && (a - SYLLABLE) % 28 == 0 && b - T - 1 < 27) return a + b - T;

    struct Pair {
        uint32_t a, b, c;

        bool operator<(const Pair& o) const { return a != o.a ? a < o.a : b < o.b; }
    };

    static const std::vector<Pair> all = [] {
        std::vector<Pair> v;
        for (const auto& p : PAIRS)
            if (p[3]) v.push_back({p[1], p[2], p[0]});
        std::sort(v.begin(), v.end());
        return v;
    }();
    const auto p = std::lower_bound(all.begin(), all.end(), Pair{a, b, 0});
    return p != all.end() && p->a == a && p->b == b ? p->c : 0;
}

void need(bool v) {
    if (!v) throw std::runtime_error("damaged tokenizer in the weight file");
}

std::string composed(std::string_view s) {
    constexpr uint32_t BYTE = 0x110000; // numbers for bytes that belong to no character
    bool plain = true;                  // characters below U+0300 stay as they are
    for (size_t i = 0; i < s.size() && plain;) {
        const uint32_t c = character(s, i);
        plain = c < 0x300 || c == BROKEN;
    }
    if (plain) return std::string(s);
    std::vector<uint32_t> v, o;
    for (size_t i = 0; i < s.size();) {
        const size_t from = i;
        const uint32_t c = character(s, i);
        if (c == BROKEN)
            v.push_back(BYTE + uint8_t(s[from]));
        else
            divide(c, v);
    }
    // Marks in a row by their class.
    for (size_t i = 0, e; i < v.size(); i = e + 1) {
        for (e = i; e < v.size() && rank(v[e]);) e++;
        if (e - i > 1)
            std::stable_sort(v.begin() + long(i), v.begin() + long(e), [](uint32_t a, uint32_t b) { return rank(a) < rank(b); });
    }
    size_t base = 0;
    int last = 0; // class of the character before this one, -1 if that is the base
    bool open = false;
    for (const uint32_t c : v) {
        const int k = int(rank(c));
        if (open && last < k)
            if (const uint32_t both = unite(o[base], c)) {
                o[base] = both;
                continue;
            }
        if (!k) {
            base = o.size();
            open = true;
        }
        last = k ? k : -1;
        o.push_back(c);
    }
    std::string out;
    out.reserve(s.size());
    for (const uint32_t c : o) {
        const auto put = [&](uint32_t b) { out.push_back(char(b)); };
        if (c >= BYTE)
            put(c - BYTE);
        else if (c < 0x80)
            put(c);
        else if (c < 0x800) {
            put(0xC0 | c >> 6);
            put(0x80 | (c & 63));
        } else if (c < 0x10000) {
            put(0xE0 | c >> 12);
            put(0x80 | (c >> 6 & 63));
            put(0x80 | (c & 63));
        } else {
            put(0xF0 | c >> 18);
            put(0x80 | (c >> 12 & 63));
            put(0x80 | (c >> 6 & 63));
            put(0x80 | (c & 63));
        }
    }
    return out;
}

void Text::open(const uint8_t* p, int64_t bytes, int64_t vocab) {
    need(bytes >= int64_t(sizeof(NamedFile)));
    int64_t count, single, at, start, end; // names, single bytes, position, tokens around a message
    const int format = reinterpret_cast<const NamedFile*>(p)->mark;
    modern = format < 0 && format >= -3;
    if (modern) {
        const NamedFile* f = reinterpret_cast<const NamedFile*>(p);
        need(f->bytes == bytes && f->split >= QWEN && f->split <= OPENAI && f->singles > 0 && f->singles <= 256 && f->merges >= 0 &&
             f->names > 0 && int64_t(f->singles) + f->merges <= f->named && int64_t(f->named) + f->names <= vocab);
        wide = true;
        rules = Rules(f->split);
        count = f->names;
        single = f->singles;
        merges = f->merges;
        named = f->named;
        lowest = 0;
        start = format == -1 ? f->start - named : 0;
        end = format == -1 ? f->end - named : 0;
        at = sizeof(NamedFile);
    } else {
        const TextFile* f = reinterpret_cast<const TextFile*>(p);
        need(f->bytes == bytes && f->specials > 0 && f->singles > 0 && f->singles <= 256 && f->merges >= 0 &&
             int64_t(f->specials) + f->singles + f->merges == vocab);
        wide = vocab > 65536;
        rules = GPT2;
        count = f->specials;
        single = f->singles;
        merges = f->merges;
        named = 0;
        lowest = count;
        start = f->start;
        end = f->end;
        at = sizeof(TextFile);
    }
    need(start >= 0 && start < count && end >= 0 && end < count);
    const uint8_t* bytes_of = p + at;
    at += (single + 3) / 4 * 4;
    pairs = p + at;
    at += merges * (wide ? 8 : 4);
    need(at <= bytes);
    first = lowest + single;
    other = 0;
    if (rules == OPENAI) {
        need(at + 4 <= bytes);
        others = reinterpret_cast<const uint32_t*>(p + at) + 1;
        other = others[-1];
        at += 4 + other * 12;
        need(at <= bytes);
    }
    std::fill_n(byte, 256, 0u);
    for (int64_t i = 0; i < single; i++) byte[bytes_of[i]] = uint32_t(lowest + i + 1);
    bool mark = false;
    const auto text = [&] {
        need(at + 2 <= bytes);
        uint16_t n;
        std::memcpy(&n, p + at, 2);
        mark = modern && n >> 15;
        if (modern) n &= 0x7FFF;
        at += 2;
        need(at + n <= bytes);
        at += n;
        return std::string(reinterpret_cast<const char*>(p) + at - n, n);
    };
    names.clear();
    spoken.clear();
    for (int64_t i = 0; i < count; i++) {
        names.push_back(text());
        // The tokenizer of Qwen 4 calls these two special as well, but an answer goes on after its thoughts.
        spoken.push_back(mark || names.back() == THINK || names.back() == THOUGHT);
        need(!names.back().empty());
    }
    std::string around[10];
    if (modern && format < -1) {
        for (int i = 0; i < 7 - format; i++) around[i] = text();
        if (format == -2) around[9] = around[0];
    } else {
        const std::string open = names[size_t(start)], close = names[size_t(end)] + "\n";
        around[1] = open + "system\n";
        around[3] = open + "user\n";
        around[5] = around[7] = open + "assistant\n";
        around[2] = around[4] = around[6] = close;
    }
    usual = text();
    alone.clear();
    only.clear();
    if (words()) {
        std::vector<uint32_t> token;
        for (int64_t t = first; t < first + merges; t++) {
            if (part(t, 0) != NONE) continue;
            need(part(t, 1) == alone.size());
            alone.push_back(text());
            token.push_back(uint32_t(t));
        }
        for (size_t i = 0; i < alone.size(); i++) only.emplace(alone[i], token[i]);
    }
    need(at == bytes);
    size_t size = 1024;
    while (size / 4 * 3 < size_t(merges + other)) size *= 2;
    need(merges + other < 1 << 24);
    table.assign(size, 0);
    high.assign(merges + other < 65535 ? 0 : size, 0);
    for (int64_t i = 0; i < merges + other; i++) {
        const int64_t t = first + i, limit = words() ? first + merges : t;
        const uint32_t *o = i < merges ? nullptr : others + 3 * (i - merges), a = o ? o[0] : part(t, 0), b = o ? o[1] : part(t, 1);
        if (words() && !o && a == NONE) continue;
        need(a >= lowest && b >= lowest && a < limit && b < limit && (!o || (o[2] >= first && o[2] < limit)));
        size_t h = slot(a, b);
        while (entry(h)) h = (h + 1) & (size - 1);
        const uint32_t v = uint32_t(i) + 1;
        table[h] = uint16_t(v);
        if (!high.empty()) high[h] = uint8_t(v >> 16);
    }
    singles = bytes_of;
    // Text between the last token with a name and the message is encoded with the message, and so after it.
    const auto tokens = [&](std::string_view s) {
        std::vector<int64_t> v;
        encode(s, true, v);
        return v;
    };
    opening[0] = tokens(around[0]);
    opening[1] = tokens(around[9]);
    before[0] = tokens(around[7]);
    before[1] = tokens(around[8]);
    std::string_view head = around[7];
    while (!head.empty() && head.back() == '\n') head.remove_suffix(1);
    deep = head.size() >= THINK.size() && head.substr(head.size() - THINK.size()) == THINK;
    const auto called = [&](std::string_view name) {
        const auto i = std::find(names.begin(), names.end(), name);
        return i == names.end() ? -1 : named + (i - names.begin());
    };
    begins = called("<|start|>"), channel = called("<|channel|>"), says = called("<|message|>"), ends = called("<|end|>");
    if (channel < 0 || says < 0 || ends < 0) begins = -1;
    opens = called(THINK), closes = called(THOUGHT);
    thoughts = closes >= 0 || begins >= 0;
    for (auto& v : over) v.clear();
    if (begins >= 0) {
        over[1] = {ends, begins};
        encode("assistant", false, over[1]);
        over[1].push_back(channel);
        encode("final", false, over[1]);
        over[1].push_back(says);
    } else if (closes >= 0) {
        // The words that the makers of Qwen recommend.
        over[0] = tokens("Considering the limited time by the user, I have to give the solution based on the thinking directly now.\n");
        over[1] = tokens(std::string(THOUGHT) + "\n\n");
    }
    for (int i = 0; i < 3; i++) {
        const std::string_view a = around[1 + 2 * i], b = around[2 + 2 * i];
        size_t last = 0, next = b.size();
        for (auto& n : names) {
            if (const size_t x = a.rfind(n); x != a.npos) last = std::max(last, x + n.size());
            next = std::min(next, b.find(n));
        }
        frame[i] = {tokens(a.substr(0, last)), tokens(b.substr(next)), std::string(a.substr(last)),
                    std::string(b.substr(0, next))};
    }
}

bool Text::same(const Text& o) const {
    return singles && o.singles && named == o.named && lowest == o.lowest && first == o.first && merges == o.merges &&
           wide == o.wide && modern == o.modern && rules == o.rules && names == o.names && spoken == o.spoken &&
           alone == o.alone && other == o.other && (!other || !std::memcmp(others, o.others, size_t(other) * 12)) &&
           !std::memcmp(singles, o.singles, size_t(first - lowest)) &&
           !std::memcmp(pairs, o.pairs, size_t(merges) * (wide ? 8 : 4));
}

uint32_t Text::join(uint32_t a, uint32_t b) const {
    for (size_t h = slot(a, b); const uint32_t v = entry(h); h = (h + 1) & (table.size() - 1)) {
        const uint32_t t = uint32_t(first) + v - 1;
        if (int64_t(v) > merges) {
            const uint32_t* o = others + 3 * (int64_t(v) - 1 - merges);
            if (o[0] == a && o[1] == b) return o[2];
        } else if (part(t, 0) == a && part(t, 1) == b)
            return t;
    }
    return 0;
}

// Merges the pair of lowest rank first, the leftmost one of equals, until no pair of neighbours has a token.
void Text::word(std::string_view s, std::vector<int64_t>& out) const {
    if (!only.empty()) {
        if (const auto i = only.find(s); i != only.end()) return out.push_back(i->second);
    }
    struct Part {
        uint32_t token;
        int prev, next;
    };

    struct Pair {
        uint32_t token;
        int at;
        uint32_t a, b;

        bool operator<(const Pair& o) const { return token != o.token ? token > o.token : at > o.at; }
    };

    // Bytes without a token are skipped.
    std::vector<Part> v;
    v.reserve(s.size());
    for (char c : s)
        if (const uint32_t t = byte[uint8_t(c)]) v.push_back({t - 1, int(v.size()) - 1, int(v.size()) + 1});
    if (v.empty()) return;
    v.back().next = -1;
    std::vector<Pair> store;
    store.reserve(v.size());
    std::priority_queue<Pair> q({}, std::move(store));
    const auto look = [&](int i) {
        const int j = i < 0 ? -1 : v[size_t(i)].next;
        if (j < 0) return;
        const uint32_t a = v[size_t(i)].token, b = v[size_t(j)].token, t = join(a, b);
        if (t) q.push({t, i, a, b});
    };
    for (int i = 0; i + 1 < int(v.size()); i++) look(i);
    while (!q.empty()) {
        // One part is gone.
        const Pair p = q.top();
        q.pop();
        Part& a = v[size_t(p.at)];
        if (a.token != p.a || a.next < 0 || v[size_t(a.next)].token != p.b) continue;
        Part& b = v[size_t(a.next)];
        a.token = p.token;
        b.token = BROKEN;
        a.next = b.next;
        if (b.next >= 0) v[size_t(b.next)].prev = p.at;
        look(a.prev);
        look(p.at);
    }
    for (int i = 0; i >= 0; i = v[size_t(i)].next) out.push_back(v[size_t(i)].token);
}

// Calls cut(first, last) for the characters of every word.
template <class Cut> void Text::split(std::string_view text, Cut&& cut) const {
    if (rules == DEEPSEEK) return deepseek(text, cut);
    if (rules == OPENAI) return openai(text, cut);
    const bool qwen = rules != GPT2;
    const std::vector<Char> c = characters(text, rules == QWEN4 ? marked : kind);
    const size_t n = c.size() - 1;
    const auto is = [&](size_t i, char x) { return text[c[i].at] == x; };
    const auto line = [&](size_t i) { return is(i, '\r') || is(i, '\n'); };
    for (size_t i = 0, e; i < n; i = e) {
        const Kind k = c[i].kind;
        e = i + 1;
        const auto run = [&](Kind r) {
            while (e < n && c[e].kind == r) e++;
        };
        if (const size_t m = k == OTHER ? shortened(text, c[i].at, qwen) : 0) {
            e = i + m;
        } else if (k == NUMBER_) { // stands alone
        } else if (qwen) {
            // One other character and letters, a space and others with the ends of lines after them, spaces up to the
            // last end of a line, spaces.
            const Kind next = e < n ? c[e].kind : SPACE_;
            if (k == LETTER_ || (next == LETTER_ && !line(i)))
                run(LETTER_);
            else if (k == OTHER || (is(i, ' ') && next == OTHER)) {
                run(OTHER);
                while (e < n && line(e)) e++;
            } else {
                run(SPACE_);
                size_t last = e;
                while (last > i && !line(last - 1)) last--;
                if (last > i)
                    e = last;
                else if (e < n && e - i > 1) // the last one belongs to the next word
                    e--;
            }
        } else {
            // The pattern of GPT-2: ?letters| ?others|spaces.
            const bool space = is(i, ' ') && e < n && (c[e].kind == LETTER_ || c[e].kind == OTHER);
            run(space ? c[e].kind : k);
            // The last space belongs to the next word. A number starts a new text.
            if (!space && k == SPACE_ && e < n && c[e].kind != NUMBER_ && e - i > 1) e--;
        }
        cut(c[i].at, c[e].at);
    }
}

void Text::encode(std::string_view text, bool special, std::vector<int64_t>& out) const {
    if (special) {
        std::vector<size_t> next(names.size()); // where a name comes next, if that is not before `from`
        for (size_t from = 0; from <= text.size();) {
            size_t best = text.size();
            int which = -1;
            for (size_t i = 0; i < names.size(); i++) {
                if (!from || next[i] < from) next[i] = text.find(names[i], from);
                const size_t a = next[i];
                if (a < best || (a == best && which >= 0 && names[i].size() > names[size_t(which)].size())) {
                    best = a;
                    which = int(i);
                }
            }
            encode(text.substr(from, best - from), false, out);
            if (which < 0) return;
            out.push_back(named + which);
            from = best + names[size_t(which)].size();
        }
        return;
    }
    const std::string whole = rules == QWEN ? composed(text) : std::string();
    if (rules == QWEN) text = whole;
    split(text, [&](size_t a, size_t b) { word(text.substr(a, b - a), out); });
}

bool Text::next(int64_t t, int& state, std::string& out) const {
    static constexpr std::string_view FINAL = "final";
    enum { LAST, INSIDE, HEAD, NAME, FOUND = NAME + 5 }; // HEAD: before a message. After NAME: so many characters of FINAL
    static_assert(FINAL.size() == FOUND - NAME);
    if (begins < 0) {
        if (special(t)) return false;
        decode(t, out);
    } else if (t == ends && state == INSIDE)
        state = HEAD;
    else if (t == channel && state != LAST)
        state = NAME;
    else if (t == says && state != LAST) {
        out += state == FOUND ? THOUGHT : "\n\n";
        state = state == FOUND ? LAST : INSIDE;
    } else if (special(t))
        return state != LAST && t == begins;
    else if (state <= INSIDE)
        decode(t, out);
    else if (state >= NAME && state < FOUND) {
        std::string name;
        decode(t, name);
        state = FINAL.substr(size_t(state - NAME)).starts_with(name) ? state + int(name.size()) : int(HEAD);
    }
    return true;
}

int Text::place(const std::vector<int64_t>& prompt) const {
    int state = 0;
    const auto at = begins < 0 ? prompt.rend() : std::find(prompt.rbegin(), prompt.rend(), begins);
    if (at == prompt.rend()) return state;
    std::string text;
    state = 2;
    for (auto i = at.base(); i != prompt.end(); ++i) next(*i, state, text);
    return state;
}

bool Text::musing(const std::vector<int64_t>& prompt) const {
    if (begins >= 0) return place(prompt) == 1;
    for (size_t i = prompt.size(); i && i + 8 > prompt.size(); i--) {
        if (prompt[i - 1] == closes) return false;
        if (prompt[i - 1] == opens) return opens >= 0;
    }
    return false;
}

void Text::decode(int64_t t, std::string& out) const {
    if (t >= named && t < named + int64_t(names.size())) {
        if (spoken[size_t(t - named)]) out += names[size_t(t - named)];
        return;
    }
    if (t < lowest || t >= first + merges) return;
    // The parts of a merge have lower numbers.
    uint32_t stack[512];
    int n = 0;
    stack[n++] = uint32_t(t);
    while (n) {
        const uint32_t a = stack[--n];
        if (a < first) {
            out.push_back(char(singles[int64_t(a) - lowest]));
            continue;
        }
        if (n > 510) return;
        const uint32_t x = part(a, 0), y = part(a, 1);
        if (x == NONE) {
            out += alone[y];
            continue;
        }
        stack[n++] = y;
        stack[n++] = x;
    }
}

std::vector<int64_t> Text::prompt(const std::vector<Message>& talk, bool think, bool more) const {
    std::vector<int64_t> out = opening[think && choice()];
    const auto add = [&](const std::vector<int64_t>& v) { out.insert(out.end(), v.begin(), v.end()); };
    const auto message = [&](const Frame& f, std::string_view text) {
        add(f.before);
        encode(f.head + std::string(text) + f.tail, false, out);
        add(f.after);
    };
    if (!usual.empty() && (talk.empty() || talk[0].role != "system")) message(frame[0], usual);
    for (auto& m : talk) {
        const int who = m.role == "system" ? 0 : m.role == "user" ? 1 : m.role == "assistant" ? 2 : -1;
        if (who < 0) throw std::invalid_argument("the role must be system, user or assistant");
        std::string_view text = m.text;
        if (const size_t end = who == 2 && thoughts ? text.rfind(THOUGHT) : text.npos; end != text.npos) {
            text.remove_prefix(end + THOUGHT.size());
            while (!text.empty() && text[0] == '\n') text.remove_prefix(1);
        }
        if (more && who == 2 && &m == &talk.back()) {
            add(before[think && choice() && begins < 0]);
            if (inside(think) && begins < 0) encode("\n" + std::string(THOUGHT) + "\n\n", true, out); // the thoughts are over
            encode(text, false, out);
            return out;
        }
        message(frame[who], text);
    }
    add(before[think && choice()]);
    return out;
}

void Thoughts::add(std::string_view text, bool end, std::string& thoughts, std::string& rest) {
    held += text;
    if (state == START) {
        const size_t i = std::min(held.size(), held.find_first_not_of(" \n")), n = std::min(held.size() - i, THINK.size());
        const bool same = !held.compare(i, n, THINK, 0, n);
        if (same && n < THINK.size() && !end) return;
        state = same && n == THINK.size() ? INSIDE : REST;
        if (state == INSIDE) held.erase(0, i + n);
    }
    if (state == INSIDE) {
        size_t n = held.find(THOUGHT);
        if (n != held.npos) {
            thoughts.append(held, 0, n);
            held.erase(0, n + THOUGHT.size());
            state = GAP;
        } else {
            n = end ? 0 : std::min(held.size(), THOUGHT.size() - 1);
            while (n && held.compare(held.size() - n, n, THOUGHT, 0, n)) n--;
            thoughts.append(held, 0, held.size() - n);
            held.erase(0, held.size() - n);
            return;
        }
    }
    if (state == GAP) { // without the empty lines after the thoughts
        held.erase(0, held.find_first_not_of('\n'));
        if (held.empty()) return;
        state = REST;
    }
    rest += held;
    held.clear();
}
} // namespace zd
