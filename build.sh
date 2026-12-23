#!/bin/bash
# Usage: ./build.sh [output directory] [extra compiler flags]. Needs a C++20 compiler on arm64.
# Makes the library (for Python) and the program zerodram.
set -eu
cd "$(dirname "$0")"
out=${1:-python/zerodram}; shift || true
case $(uname -m) in arm64|aarch64) ;; *) echo 'ZeroDRAM needs an arm64 CPU with dot product instructions.' >&2; exit 2;; esac
rm -f "$out"/libzerodram.* "$out"/zerodram
obj=$(mktemp -d); trap 'rm -rf "$obj"' EXIT; mkdir -p "$out"
flags=(-std=c++20 -O3 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wshadow -Iinclude -fPIC -march=armv8.2-a+dotprod "$@")
sme=(); [[ $(uname) = Darwin ]] && sme=(-march=armv8.6-a+sme2) # elsewhere this file compiles to an empty tier
pids=()
sha=(); [[ $(uname) = Darwin ]] && sha=(-march=armv8.4-a+dotprod+sha3) # three-way logic, in every Apple chip
for f in engine head neon exact round pack text scheduler server main; do "${CXX:-c++}" "${flags[@]}" ${sha[@]+"${sha[@]}"} -c "src/$f.cpp" -o "$obj/$f.o" & pids+=($!); done
"${CXX:-c++}" "${flags[@]}" ${sme[@]+"${sme[@]}"} -c src/sme.cpp -o "$obj/sme.o" & pids+=($!)
"${CXX:-c++}" "${flags[@]}" -march=armv8.2-a+dotprod+crypto -c src/cipher.cpp -o "$obj/cipher.o" & pids+=($!) # used only if the CPU has these instructions
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done; [[ $bad = 0 ]] || exit 1
if [[ $(uname) = Darwin ]]; then kind=-dynamiclib; ext=dylib; else kind=-shared; ext=so; fi
"${CXX:-c++}" "${flags[@]}" "$obj"/*.o -pthread -o "$out/zerodram"
rm "$obj"/{scheduler,server,main}.o
"${CXX:-c++}" "${flags[@]}" "$kind" "$obj"/*.o -pthread -o "$out/libzerodram.$ext"
echo "$out/libzerodram.$ext $out/zerodram"
