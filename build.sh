#!/bin/bash
# Makes the program zerodram and the library for Python. Needs a C++20 compiler on arm64.
#
#   ./build.sh [OUTPUT DIRECTORY] [EXTRA COMPILER FLAGS]
set -eu
cd "$(dirname "$0")"
out=${1:-python/zerodram}
shift || true
case $(uname -m) in
arm64 | aarch64) ;;
*)
    echo 'ZeroDRAM needs an arm64 CPU with dot product instructions.' >&2
    exit 2
    ;;
esac

cxx=${CXX:-c++}
flags=(-std=c++20 -O3 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wshadow -Iinclude -fPIC
    -march=armv8.2-a+dotprod "$@")
if [[ $(uname) = Darwin ]]; then
    kind=(-dynamiclib -install_name @rpath/libzerodram.dylib) ext=dylib
    wide=(-march=armv8.4-a+dotprod+sha3) # three-way logic, in every Apple chip
    matrix=(-march=armv8.6-a+sme2)       # used only if the CPU has the matrix unit
else
    kind=(-shared -Wl,-soname,libzerodram.so) ext=so
    wide=(-march=armv8.2-a+dotprod)
    matrix=("${wide[@]}") # sme.cpp is empty without these instructions
fi

obj=$(mktemp -d)
trap 'rm -rf "$obj"' EXIT
mkdir -p "$out"
rm -f "$out"/libzerodram.* "$out"/zerodram
jobs=()
compile() { # NAME FLAGS
    "$cxx" "${flags[@]}" "${@:2}" -c "src/$1.cpp" -o "$obj/$1.o" &
    jobs+=($!)
}
for f in engine experts grid head neon exact round pack text scheduler server main; do compile $f "${wide[@]}"; done
compile sme "${matrix[@]}"
compile cipher -march=armv8.2-a+dotprod+crypto # used only if the CPU has these instructions
bad=0
for p in "${jobs[@]}"; do wait "$p" || bad=1; done
[[ $bad = 0 ]] || exit 1

"$cxx" "${flags[@]}" "$obj"/*.o -pthread -o "$out/zerodram"
rm "$obj"/{scheduler,server,main}.o
"$cxx" "${flags[@]}" "${kind[@]}" "$obj"/*.o -pthread -o "$out/libzerodram.$ext"
echo "$out/zerodram $out/libzerodram.$ext"
