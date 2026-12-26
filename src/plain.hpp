// Answers without emojis. Those that the user has written may come back, so that a text can still be translated or corrected.
#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace zd {
class Plain {
public:
    // Is this character a small picture? Signs that belong to texts are none: arrows, check marks, suits of cards, music.
    static bool picture(uint32_t c) {
        static constexpr uint16_t range[][2] = {
            {0x20E3, 0x20E3}, {0x2139, 0x2139}, {0x231A, 0x231B}, {0x2328, 0x2328}, {0x23CF, 0x23CF}, {0x23E9, 0x23F3}, {0x23F8, 0x23FA},
            {0x25FD, 0x25FE}, {0x2600, 0x2604}, {0x260E, 0x260E}, {0x2614, 0x2615}, {0x2618, 0x2618}, {0x261D, 0x261D}, {0x2620, 0x2620},
            {0x2622, 0x2623}, {0x2626, 0x2626}, {0x262A, 0x262A}, {0x262E, 0x262F}, {0x2638, 0x263A}, {0x2648, 0x2653}, {0x2668, 0x2668},
            {0x267B, 0x267B}, {0x267E, 0x267F}, {0x2692, 0x2697}, {0x2699, 0x2699}, {0x269B, 0x269C}, {0x26A0, 0x26A1}, {0x26A7, 0x26A7},
            {0x26AA, 0x26AB}, {0x26B0, 0x26B1}, {0x26BD, 0x26BE}, {0x26C4, 0x26C5}, {0x26C8, 0x26C8}, {0x26CE, 0x26CF}, {0x26D1, 0x26D1},
            {0x26D3, 0x26D4}, {0x26E9, 0x26EA}, {0x26F0, 0x26F5}, {0x26F7, 0x26FA}, {0x26FD, 0x26FD}, {0x2702, 0x2702}, {0x2705, 0x2705},
            {0x2708, 0x270D}, {0x270F, 0x270F}, {0x2712, 0x2712}, {0x271D, 0x271D}, {0x2721, 0x2721}, {0x2728, 0x2728}, {0x2733, 0x2734},
            {0x2744, 0x2744}, {0x2747, 0x2747}, {0x274C, 0x274C}, {0x274E, 0x274E}, {0x2753, 0x2755}, {0x2757, 0x2757}, {0x2763, 0x2764},
            {0x2795, 0x2797}, {0x27A1, 0x27A1}, {0x27B0, 0x27B0}, {0x27BF, 0x27BF}, {0x2934, 0x2935}, {0x2B05, 0x2B07}, {0x2B1B, 0x2B1C},
            {0x2B50, 0x2B50}, {0x2B55, 0x2B55}, {0xFE0F, 0xFE0F}};
        if (c > 0xFFFF) return (c >= 0x1F000 && c < 0x1FB00) || (c >= 0xE0020 && c < 0xE0080);
        const auto i = std::upper_bound(std::begin(range), std::end(range), c, [](uint32_t v, const auto& r) { return v < r[0]; });
        return i != std::begin(range) && c <= i[-1][1];
    }

    // The emojis of this text may be used.
    void allow(std::string_view text) {
        each(text, [&](std::string_view s, bool whole) {
            if (whole && picture(code(s)) && std::find(known.begin(), known.end(), s) == known.end()) known.emplace_back(s);
            return true;
        });
    }

    // Can `next` follow after a text that ends with `before`? The last character of both can be incomplete.
    bool fits(std::string_view before, std::string_view next) const {
        size_t open = 0; // bytes of it at the end of the text
        while (open < std::min<size_t>(3, before.size()) && (uint8_t(before[before.size() - 1 - open]) & 0xC0) == 0x80) open++;
        if (open < before.size() && length(before[before.size() - 1 - open]) > open + 1)
            open++;
        else
            open = 0;
        if (!open && std::all_of(next.begin(), next.end(), [](char c) { return !(c & 0x80); })) return true;
        return each(std::string(before.substr(before.size() - open)) + std::string(next), [&](std::string_view s, bool whole) {
            // Nearly all characters that begin like this are emojis.
            if (whole ? !picture(code(s)) : !s.starts_with("\xF0\x9F")) return true;
            return std::any_of(known.begin(), known.end(), [&](const std::string& k) { return k.starts_with(s); });
        });
    }

private:
    static size_t length(char first) {
        const uint8_t c = uint8_t(first);
        return c < 0xC0 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
    }

    static uint32_t code(std::string_view s) {
        uint32_t c = s.size() < 2 ? uint8_t(s[0]) : uint8_t(s[0]) & (0x7F >> s.size());
        for (size_t i = 1; i < s.size(); i++) c = c << 6 | (uint8_t(s[i]) & 0x3F);
        return c;
    }

    // f(bytes of a character, are these all?) for all of them, until it says no.
    template <class F> static bool each(std::string_view text, F&& f) {
        for (size_t i = 0, n; i < text.size(); i += n) {
            n = length(text[i]);
            const bool whole = i + n <= text.size();
            if (!f(text.substr(i, n), whole)) return false;
        }
        return true;
    }

    std::vector<std::string> known;
};
} // namespace zd
