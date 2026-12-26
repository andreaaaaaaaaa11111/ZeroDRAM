// Parts of a file on a server. The program curl gets them, so nothing here has to know about encryption.
#pragma once
#include <cstdint>
#include <functional>
#include <string>

namespace zd {
struct Pull {
    // Failures in a row until it gives up: at the beginning, and later, when a network that comes back after some minutes is all
    // that is missing.
    static constexpr int TRIES = 6, PATIENT = 120;

    std::string url;
    int64_t bytes; // of the whole file. If the server has another size, it is another file

    // Gets the bytes from `at` to `end`, and moves `at`. go: false ends this. take: gets every piece, in their order. tries: so
    // often without any progress. False: it has failed for the reason `why`, or go() has ended it, then this is empty. Throws if
    // the server has another file or cannot send parts of it, and what take() throws.
    bool operator()(int64_t& at, int64_t end, const std::function<bool()>& go, const std::function<void(const char*, int64_t)>& take,
                    const std::function<int()>& tries, std::string& why) const;
};
} // namespace zd
