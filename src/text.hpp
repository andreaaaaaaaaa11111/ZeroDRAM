// Text to tokens and back: byte-level BPE as used by SmolLM2 and Qwen, read from the weight file.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace zd {
constexpr uint32_t BROKEN = 0xFFFFFFFF;

// The UTF-8 character at i, or one byte that belongs to none (BROKEN).
inline uint32_t character(std::string_view s, size_t& i) {
    const auto at = [&](size_t j) { return i + j < s.size() ? uint8_t(s[i + j]) : 0u; };
    const auto tail = [&](size_t n) {
        for (size_t j = 1; j < n; j++)
            if ((at(j) & 0xC0) != 0x80) return false;
        return true;
    };
    const uint32_t b = at(0);
    uint32_t c = BROKEN;
    size_t n = 1;
    if (b < 128)
        c = b;
    else if (b >= 0xC2 && b < 0xE0 && tail(2)) {
        c = (b & 31) << 6 | (at(1) & 63);
        n = 2;
    } else if ((b & 0xF0) == 0xE0 && tail(3)) {
        c = (b & 15) << 12 | (at(1) & 63) << 6 | (at(2) & 63);
        n = 3;
        if (c < 0x800 || c - 0xD800 < 0x800u) {
            c = BROKEN;
            n = 1;
        }
    } else if (b >= 0xF0 && b < 0xF5 && tail(4)) {
        c = (b & 7) << 18 | (at(1) & 63) << 12 | (at(2) & 63) << 6 | (at(3) & 63);
        n = 4;
        if (c < 0x10000 || c > 0x10FFFF) {
            c = BROKEN;
            n = 1;
        }
    }
    i += n;
    return c;
}

size_t whole(std::string_view); // bytes before an unfinished character at the end

// Section of the weight file. Token numbers: special tokens, single bytes, then the merges in the order of their rank.
// After this header: the bytes of the single byte tokens, the parts of all merges (two numbers each, 16 bits if the
// vocabulary allows it, 4-byte aligned), then the special tokens and the default system message, each as a length (16
// bits) and its bytes.
struct TextFile {
    int32_t specials, singles, merges;
    int32_t start, end; // special tokens around a message
    int32_t bytes;      // of the section
};

// The same for other models. Token numbers: single bytes, the merges, then from `named` on tokens with a name. The bytes
// of the single byte tokens and the parts of the merges follow (32 bits, 4-byte aligned), then the names and the
// default system message. The highest bit of the length of a name: the token is ordinary text, as those around thoughts
// always are. split 1: the text is cut as for Qwen 2, after its characters have been composed. 3: as for Qwen 4, where
// they stay as they are and marks count as letters. There a merge can use later tokens, and its parts can be -1 and the
// number of a word that no merge makes: only a whole word becomes this token. Those words come last, after the default
// system message. 4: as for gpt-oss, also with such words. There more than one pair can make a token: the parts of the merges are
// followed by the number of the other pairs, and by these, each as two parts and the token.
// With mark -2 the names are followed by nine texts, which stand before the first message, before and after a message of
// the system, of the user and of the assistant, before an answer, and before an answer with thoughts if the model leaves
// that choice. Names of tokens in them are these tokens. The default system message comes last. With mark -3 there is a
// tenth text, which stands before the first message if the answer has thoughts.
struct NamedFile {
    int32_t mark; // -1, -2 or -3. An older section has a positive number here
    int32_t singles, merges, named, names;
    int32_t start, end; // 0 with marks -2 and -3
    int32_t split;      // Text::Rules
    int32_t bytes;
};

// The characters that belong together become one, where there is one (the normalisation form C of Unicode).
std::string composed(std::string_view);

struct Message {
    std::string role, text; // roles: system, user, assistant
};

class Text {
public:
    void open(const uint8_t* section, int64_t bytes, int64_t vocab); // throws if the section is damaged

    bool ready() const { return singles != nullptr; }

    bool same(const Text&) const; // both have the same tokens
    // special: strings of special tokens in the text become these tokens. Leave it off for text that is not trusted.
    void encode(std::string_view text, bool special, std::vector<int64_t>& out) const;
    void decode(int64_t token, std::string& out) const; // special tokens are left out
    // The tokens before the next answer. A chat without a system message gets the default one, if there is one. Thoughts
    // in earlier answers are left out. think: the model shall write its thoughts first, if it leaves the choice.
    // more: the last message is the beginning of the answer, which goes on.
    std::vector<int64_t> prompt(const std::vector<Message>&, bool think, bool more = false) const;

    bool thinks() const { return thoughts; }           // answers can contain thoughts, between THINK and THOUGHT
    bool choice() const { return !before[1].empty(); } // the caller decides about them

    // An answer begins inside of thoughts, without THINK.
    bool inside(bool think) const { return choice() ? think : deep; }

    // Takes the next token of an answer and appends its text. False if the answer ends with it. Some models write messages with
    // the name of a channel: thoughts, or the answer itself. Here the first ones become text that ends with THOUGHT. place:
    // where the answer is, at first what the other function finds.
    bool next(int64_t token, int& place, std::string& out) const;
    int place(const std::vector<int64_t>& prompt) const;

    // Is an answer inside of its thoughts, after the prompt and after its next token?
    bool musing(const std::vector<int64_t>& prompt) const;

    bool musing(bool was, int64_t token, int state) const {
        return begins >= 0 ? state == 1 : token == opens || (was && token != closes);
    }

    // Tokens that end the thoughts, so that the answer follows. The first ones say to the model that its time is over.
    // They are no part of the text.
    const std::vector<int64_t>& hint() const { return over[0]; }
    const std::vector<int64_t>& finish() const { return over[1]; }

    // Tokens that are not text. All but the first `names` tokens after the merges are unused.
    bool special(int64_t t) const {
        return t >= named && (t < named + int64_t(names.size()) ? !spoken[size_t(t - named)] : t >= first + merges);
    }

private:
    uint32_t part(int64_t token, int side) const {
        const int64_t i = 2 * (token - first) + side;
        return wide ? reinterpret_cast<const uint32_t*>(pairs)[i] : reinterpret_cast<const uint16_t*>(pairs)[i];
    }

    uint32_t join(uint32_t a, uint32_t b) const; // token of a pair, 0 if there is none
    void word(std::string_view, std::vector<int64_t>& out) const;
    template <class Cut> void split(std::string_view, Cut&&) const;
    const uint8_t *singles = nullptr, *pairs = nullptr;
    // Tokens: with names, single bytes from `lowest` on, merges from `first` on.
    int64_t named = 0, lowest = 0, first = 0, merges = 0;
    bool wide = false, modern = false; // modern: some tokens at the end have names
    enum Rules { GPT2, QWEN, DEEPSEEK, QWEN4, OPENAI } rules = GPT2;
    const uint32_t* others = nullptr; // pairs of tokens with more than one, see NamedFile
    int64_t other = 0;                // number of these

    bool words() const { return rules == QWEN4 || rules == OPENAI; } // whole words come before merges

    // Tokens around the messages with channels. begins is -1 if the model has none.
    int64_t begins = -1, channel = -1, says = -1, ends = -1;

    int64_t opens = -1, closes = -1; // THINK and THOUGHT
    std::vector<int64_t> over[2];

    // Hash table of the merges and then the other pairs, 1 + number of the merge or 0: the low 16 bits, and the high ones if there are that many
    // merges.
    uint32_t entry(size_t i) const { return table[i] | (high.empty() ? 0u : uint32_t(high[i]) << 16); }

    size_t slot(uint32_t a, uint32_t b) const {
        return (uint64_t(a) << 32 | b) * 0x9E3779B97F4A7C15ull >> 40 & (table.size() - 1);
    }

    std::vector<uint16_t> table;
    std::vector<uint8_t> high;
    std::vector<std::string> alone;                    // words that no merge makes
    std::map<std::string, uint32_t, std::less<>> only; // their tokens
    uint32_t byte[256] = {}; // 1 + token of a byte, 0 if there is none
    std::vector<std::string> names;
    std::vector<bool> spoken; // the token with this name is ordinary text

    // What stands around the messages of a role: tokens, and text that is encoded together with the message.
    struct Frame {
        std::vector<int64_t> before, after;
        std::string head, tail;
    };

    Frame frame[3];                          // system, user, assistant
    std::vector<int64_t> opening[2], before[2]; // before the first message and before an answer, without and with thoughts
    std::string usual;                       // default system message
    bool thoughts = false, deep = false;     // deep: every answer begins inside of thoughts
};

constexpr std::string_view THINK = "<think>", THOUGHT = "</think>"; // around thoughts

// Divides an answer into thoughts and the rest while it is written.
class Thoughts {
public:
    // possible: the model writes thoughts. inside: the answer begins in the middle of them.
    Thoughts(bool possible, bool inside) : state(!possible ? REST : inside ? INSIDE : START) {}

    // Takes the next piece and appends what belongs to each part. end: this was the last piece.
    void add(std::string_view text, bool end, std::string& thoughts, std::string& rest);

private:
    enum { START, INSIDE, GAP, REST } state;
    std::string held; // may be the beginning of a tag
};
} // namespace zd
