// See kinds.hpp. kinds.inc has the numbers: a line for every file and kind, with its size, the kind, how many tokens have been
// counted, how many experts there are, and a character for each of them.
#include "kinds.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string_view>

namespace zd {
namespace {
constexpr std::string_view TABLE =
#include "kinds.inc"
    ;

// The entry of a file and kind. kind -1: any.
std::string_view line(int64_t bytes, int kind, long long (&n)[4]) {
    for (size_t at = 0; at < TABLE.size();) {
        const size_t end = std::min(TABLE.find('\n', at), TABLE.size());
        const char* p = TABLE.data() + at;
        for (long long& x : n) {
            char* to;
            x = std::strtoll(p, &to, 10);
            p = to;
        }
        const std::string_view rest = TABLE.substr(size_t(p - TABLE.data()) + 1, end - size_t(p - TABLE.data()) - 1);
        if (n[0] == bytes && (kind < 0 || n[1] == kind) && int64_t(rest.size()) == n[3]) return rest;
        at = end + 1;
    }
    return {};
}
} // namespace

const std::vector<std::string>& Kinds::names() {
    static const std::vector<std::string> all{"it", "en", "eu", "ru", "zh", "ar", "code", "math"};
    return all;
}

int Kinds::find(const std::string& name) {
    const auto it = std::find(names().begin(), names().end(), name);
    return it == names().end() ? -1 : int(it - names().begin());
}

std::vector<float> Kinds::share(int64_t bytes, size_t experts, int kind, float& tokens) {
    long long n[4] = {};
    const std::string_view s = line(bytes, kind, n);
    std::vector<float> v;
    if (s.empty() || s.size() != experts) return v;
    tokens = float(n[2]);
    // '~': all tokens, every character before it: 0.87 times as many, '!': none.
    for (char c : s) v.push_back(c <= '!' ? 0 : std::exp2(float(c - '~') / 5));
    return v;
}

bool Kinds::known(int64_t bytes) {
    long long n[4] = {};
    return !line(bytes, -1, n).empty();
}
} // namespace zd
