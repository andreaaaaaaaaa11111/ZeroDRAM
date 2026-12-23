// Small JSON reader, and the quoting of strings for replies.
#pragma once
#include "text.hpp"
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace zd {
// As UTF-8.
inline void append(std::string& o, uint32_t c) {
    if (c < 0x80)
        o += char(c);
    else if (c < 0x800) {
        o += char(0xC0 | c >> 6);
        o += char(0x80 | (c & 63));
    } else if (c < 0x10000) {
        o += char(0xE0 | c >> 12);
        o += char(0x80 | (c >> 6 & 63));
        o += char(0x80 | (c & 63));
    } else {
        o += char(0xF0 | c >> 18);
        o += char(0x80 | (c >> 12 & 63));
        o += char(0x80 | (c >> 6 & 63));
        o += char(0x80 | (c & 63));
    }
}

// Broken bytes become the replacement character.
inline std::string valid(std::string_view s) {
    std::string o;
    for (size_t i = 0; i < s.size();) {
        const uint32_t c = character(s, i);
        append(o, c == BROKEN ? 0xFFFD : c);
    }
    return o;
}

inline std::string quote(std::string_view s) {
    std::string o = "\"";
    static constexpr char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < s.size();) {
        const uint32_t c = character(s, i);
        if (c == '"' || c == '\\') {
            o += '\\';
            o += char(c);
        } else if (c == '\n')
            o += "\\n";
        else if (c == '\t')
            o += "\\t";
        else if (c == '\r')
            o += "\\r";
        else if (c < 32 || c == 127) {
            o += "\\u00";
            o += hex[c >> 4];
            o += hex[c & 15];
        } else
            append(o, c == BROKEN ? 0xFFFD : c);
    }
    return o + '"';
}

struct Json {
    enum Type { NONE, BOOL, NUMBER, TEXT, LIST, MAP } type = NONE;

    bool yes = false;
    double number = 0;
    std::string text;
    std::vector<Json> list;
    std::vector<std::pair<std::string, Json>> map;

    // Null counts as absent.
    const Json* get(std::string_view key) const {
        for (size_t i = map.size(); i--;)
            if (map[i].first == key) return map[i].second.type == NONE ? nullptr : &map[i].second;
        return nullptr;
    }

    static Json parse(std::string_view s) {
        size_t i = 0;
        Json v = value(s, i, 0);
        space(s, i);
        need(i == s.size(), "text after the end");
        return v;
    }

private:
    static void need(bool v, const char* what) {
        if (!v) throw std::invalid_argument(std::string("invalid JSON: ") + what);
    }

    static void space(std::string_view s, size_t& i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r')) i++;
    }

    static uint32_t code(std::string_view s, size_t& i) {
        need(i + 4 <= s.size(), "short escape");
        uint32_t c = 0;
        for (int k = 0; k < 4; k++, i++) {
            const char h = s[i];
            const int d = h >= '0' && h <= '9'   ? h - '0'
                          : h >= 'a' && h <= 'f' ? h - 'a' + 10
                          : h >= 'A' && h <= 'F' ? h - 'A' + 10
                                                 : -1;
            need(d >= 0, "wrong escape");
            c = c << 4 | uint32_t(d);
        }
        return c;
    }

    static std::string string(std::string_view s, size_t& i) {
        std::string o;
        need(i < s.size() && s[i] == '"', "expected a string");
        for (i++;;) {
            need(i < s.size(), "unfinished string");
            const char c = s[i++];
            if (c == '"') return o;
            need(uint8_t(c) >= 32, "control character in a string");
            if (c != '\\') {
                o += c;
                continue;
            }
            need(i < s.size(), "unfinished string");
            const char e = s[i++];
            switch (e) {
            case '"':
            case '\\':
            case '/': o += e; break;
            case 'n': o += '\n'; break;
            case 't': o += '\t'; break;
            case 'r': o += '\r'; break;
            case 'b': o += '\b'; break;
            case 'f': o += '\f'; break;
            case 'u': {
                uint32_t a = code(s, i);
                if (a - 0xD800 < 0x400u && i + 1 < s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                    size_t j = i + 2;
                    const uint32_t b = code(s, j);
                    if (b - 0xDC00 < 0x400u) {
                        a = 0x10000 + ((a - 0xD800) << 10 | (b - 0xDC00));
                        i = j;
                    }
                }
                append(o, a - 0xD800 < 0x800u ? 0xFFFD : a);
                break;
            }
            default: need(false, "wrong escape");
            }
        }
    }

    static Json value(std::string_view s, size_t& i, int depth) {
        need(depth < 32, "too deep");
        space(s, i);
        need(i < s.size(), "unexpected end");
        Json v;
        const char c = s[i];
        const auto word = [&](std::string_view w) {
            need(s.substr(i, w.size()) == w, "unknown word");
            i += w.size();
        };
        if (c == '{') {
            v.type = MAP;
            i++;
            space(s, i);
            if (i < s.size() && s[i] == '}') {
                i++;
                return v;
            }
            for (;;) {
                space(s, i);
                std::string k = string(s, i);
                space(s, i);
                need(i < s.size() && s[i] == ':', "expected a colon");
                i++;
                Json x = value(s, i, depth + 1);
                v.map.emplace_back(std::move(k), std::move(x));
                space(s, i);
                need(i < s.size() && (s[i] == ',' || s[i] == '}'), "expected a comma or }");
                if (s[i++] == '}') return v;
            }
        }
        if (c == '[') {
            v.type = LIST;
            i++;
            space(s, i);
            if (i < s.size() && s[i] == ']') {
                i++;
                return v;
            }
            for (;;) {
                v.list.push_back(value(s, i, depth + 1));
                space(s, i);
                need(i < s.size() && (s[i] == ',' || s[i] == ']'), "expected a comma or ]");
                if (s[i++] == ']') return v;
            }
        }
        if (c == '"') {
            v.type = TEXT;
            v.text = string(s, i);
            return v;
        }
        if (c == 't') {
            word("true");
            v.type = BOOL;
            v.yes = true;
            return v;
        }
        if (c == 'f') {
            word("false");
            v.type = BOOL;
            return v;
        }
        if (c == 'n') {
            word("null");
            return v;
        }
        size_t e = i;
        while (e < s.size() &&
               (std::string_view("+-.eE").find(s[e]) != std::string_view::npos || (s[e] >= '0' && s[e] <= '9')))
            e++;
        const std::string t(s.substr(i, e - i));
        char* end = nullptr;
        need(!t.empty() && (t[0] == '-' || (t[0] >= '0' && t[0] <= '9')), "unexpected character");
        v.number = std::strtod(t.c_str(), &end);
        need(!*end && v.number - v.number == 0, "wrong number");
        v.type = NUMBER;
        i = e;
        return v;
    }
};
} // namespace zd
