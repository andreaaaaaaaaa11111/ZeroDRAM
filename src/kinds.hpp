// Which experts of the models in the list are used by texts of some kinds. The model itself only says how often an expert is
// used by all of them together.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace zd {
struct Kinds {
    static constexpr int MOST = 16;

    // Their names, in the order of the numbers of a Slim::Wish.
    static const std::vector<std::string>& names();
    // The number of a name, or -1.
    static int find(const std::string& name);
    // The part of all tokens that take an expert, [experts], for texts of a kind. bytes: of the weight file. tokens: so many
    // have been counted. Empty: nothing is known about this file.
    static std::vector<float> share(int64_t bytes, size_t experts, int kind, float& tokens);
    // Is there anything about such a file?
    static bool known(int64_t bytes);
};
} // namespace zd
