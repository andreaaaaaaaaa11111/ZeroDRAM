"""Moves the decoder from engine.cpp to a header of its own."""
import sys
r = sys.argv[1] + '/src/'
s = open(r + 'engine.cpp').read()


def cut(first, last):
    """The text from `first` up to `last`, which stays."""
    global s
    assert s.count(first) == 1 and s.count(last) >= 1, (first, s.count(first), s.count(last))
    a = s.index(first)
    b = s.index(last, a)
    t, s = s[a:b], s[:a] + s[b:]
    return t


alpha = cut('constexpr float ALPHA = ', '// Most rows of a prompt in one pass')
rows = cut('constexpr int ROWS = 256;', '\n// Threads for a pass, if')
decoder = cut('// Attention of a few rows of a session with the heads that share a key/value head.', 'void finite(const float* x, int64_t n) {')
head = '''// The forward pass of all models whose layers are an attention and a feed-forward network or experts. engine.cpp includes
// this once.
#pragma once
#include "card.hpp"
#include "experts.hpp"
#include "session.hpp"
#include <utility>

namespace zd {
void sure(int); // of the GPU, see card.hpp

namespace {
''' + alpha + rows + '\n' + decoder.rstrip('\n') + '''
} // namespace
} // namespace zd
'''
open(r + 'decoder.hpp', 'w').write(head)
s = s.replace('#include "card.hpp"\n#include "experts.hpp"\n#include "session.hpp"\n#include "sha.hpp"\n#include <sys/stat.h>\n#include <utility>\n',
              '#include "decoder.hpp"\n#include "sha.hpp"\n#include <sys/stat.h>\n')
open(r + 'engine.cpp', 'w').write(s)
