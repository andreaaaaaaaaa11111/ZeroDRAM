// A lighter form of the experts of large models, see lighten.cpp.
#pragma once
#include "tight.hpp"

namespace zd {
// The expert with these bytes, whose weights get a step that is `step` times as large, from 1 to 16. price: what one more bit is
// worth, in squares of the new step. Empty: this cannot be done.
std::vector<uint8_t> lighten(const Tight::Form&, const uint8_t* p, size_t bytes, float step, float price = .5f);
} // namespace zd
