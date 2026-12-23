# Certified token selection

`zd_select(..., exact=1)` returns the k best tokens of a hidden state `x`. The result, tokens and scores, is bit for bit what a
full FP32 evaluation of all scores followed by a sort would give, although almost all scores are only bounded with integers.
This page shows why. The code is `src/head.cpp`.

## The reference

Token `t` has a row of integers `W` (the token table minus its zero point in exact files, trellis integers in compact files) and a
scale `c > 0` (1 in exact files). `s` is one more constant (the scale of the table in exact files, 1 in compact files). The
reference score `f(t)` is computed in FP32 with 16 fused multiply-add lanes, a fixed tree of additions, and one product with `c`.
Ties go to the lower token number. In exact arithmetic the score is `S(t) = s c Σ W_i x_i`.

## Bounds from integers

1. `x` is split into two vectors of signed bytes and a rest: `x = a q0 + b q1 + r`. The steps `a` and `b` have 12 significant
   bits, so every product `a q0_i` and every remainder is exact in FP64: if `q0_i` is not zero, `x_i` is at least half a step
   and both numbers are multiples of a unit that is at most 2^40 times smaller than the step.
2. `d0 = Σ W_i q0_i` and `d1 = Σ W_i q1_i` are exact 32-bit integers. The converter refuses tables that could overflow. Both come
   out of one pass over the packed table.
3. By Cauchy–Schwarz `|Σ W_i r_i| ≤ ‖W‖ ‖r‖`. The file holds `‖W‖` rounded upwards, in large files in a
   unit that is a power of two.
4. The FP32 evaluation differs from `S(t)` by at most `κ ‖W‖ s c` with `κ = 2 (n/16 + 12) 2^-24 (‖x‖ + ‖x - a q0‖)`: every entry passes
   through at most `n/16 + 12` rounded operations, and the factor 2 covers the terms of higher order. `TINY = 1e-24` covers
   underflow.
5. The bounds themselves are computed in FP32 with at most seven rounded operations. The term `(‖x‖ + ‖x - a q0‖ + ‖r‖) 2^-21`
   covers them, because each quantity in the sum is at most that norm times `‖W‖`.

Together, in units of `s a`:

    |f(t) / (s a) - c (d0 + d1 b/a)| ≤ c (e ‖W‖ + base)

with `e = ‖r‖/a + κ/a + rounding` and `base = TINY / (s a)`, both rounded upwards. The upper bound of a token is
`c (d0 + d1 b/a + e ‖W‖ + base)`, the lower bound has the minus signs. The scale `c` multiplies both sides, so the ordering
argument below is the same for exact and compact files.

## Selection

- `bar` is the k-th largest lower bound seen so far. A token whose upper bound is below `bar` has at least k tokens above it,
  whatever the rounding was, so it is dropped. `bar` only grows, so tokens dropped early stay dropped. Threads work on separate
  parts of the table and their lists are merged with the same rule.
- The remaining candidates are sorted by upper bound and evaluated with the reference function. The loop ends when k scores are
  known and the next upper bound is strictly below the k-th of them. Candidates that could tie are therefore evaluated, and
  the rule "lower token number first" is applied to real scores only.

The order of the work, the number of threads, the kernel tier and the storage change which candidates are evaluated, never the
result. With one byte per entry of `x` up to thousands of candidates remain when a few coordinates are large; with two bytes the
measured average is about 1.4 evaluations for k = 1. The number is in `zd_stats`.

The bounds need the default floating point environment (round to nearest, no flush to zero). `zd_select` checks the control
register and refuses to work otherwise. The build stops if fast-math is switched on.

## Quick scores

With `exact=0` the middle of the interval is returned instead: a function of the integers `d0` and `d1` only, so it is just as
reproducible, but it differs from the reference score by about 1e-3. The program uses it for sampling with a temperature, where
a full evaluation of up to 1,024 candidates would cost more than it is worth. Greedy answers always use the exact selection.
