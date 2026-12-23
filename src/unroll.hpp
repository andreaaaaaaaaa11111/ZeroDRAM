// UNROLL before a loop: all its steps one after the other, without a jump. Their number must be a small constant.
#pragma once
#if defined(__clang__)
#define UNROLL _Pragma("clang loop unroll(full)")
#else
#define UNROLL _Pragma("GCC unroll 32")
#endif
