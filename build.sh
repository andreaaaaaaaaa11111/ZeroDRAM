#!/bin/bash
# Makes the program zerodram and the library for Python. Needs a C++20 compiler.
#
#   ./build.sh [OUTPUT DIRECTORY] [EXTRA COMPILER FLAGS]
#
# ARCH=x86_64 on a Mac with an Apple chip: for Rosetta, to test the other kernels.
# NVCC=none: without the library for NVIDIA GPUs, which is made if there is a compiler for it.
set -eu
cd "$(dirname "$0")"
out=${1:-python/zerodram}
shift || true
arch=${ARCH:-$(uname -m)}
case $arch in
arm64 | aarch64) base=(-march=armv8.2-a+dotprod) crypto=(-march=armv8.2-a+dotprod+crypto) ;;
x86_64)
    base=(-march=x86-64-v3) crypto=(-march=x86-64-v3 -maes)
    [[ $(uname) = Darwin ]] && base+=(-arch x86_64) crypto+=(-arch x86_64)
    ;;
*)
    echo 'ZeroDRAM needs an arm64 CPU with dot product instructions, or an x86-64 CPU with AVX2.' >&2
    exit 2
    ;;
esac

cxx=${CXX:-c++} link=() shadow=-Wshadow
[[ $("$cxx" --version) = *'Free Software'* ]] && shadow=-Wshadow=local # GCC would also warn of names that a class has
flags=(-std=c++20 -O3 -ffp-contract=off -fno-fast-math -Wall -Wextra $shadow -Iinclude -fPIC "${base[@]}" "$@")
if [[ $(uname) = Darwin ]]; then
    kind=(-dynamiclib -install_name @rpath/libzerodram.dylib) ext=dylib
    if [[ $arch = arm64 ]]; then
        wide=(-march=armv8.4-a+dotprod+sha3) # three-way logic, in every Apple chip
        matrix=(-march=armv8.6-a+sme2)       # used only if the CPU has the matrix unit
    else
        wide=("${base[@]}") matrix=("${base[@]}")
    fi
else
    kind=(-shared -Wl,-soname,libzerodram.so) ext=so link=(-ldl)
    wide=("${base[@]}")
    matrix=("${wide[@]}") # sme.cpp is empty without these instructions
fi

obj=$(mktemp -d)
trap 'rm -rf "$obj"' EXIT
mkdir -p "$out"
rm -f "$out"/libzerodram.* "$out"/libzerodram_cuda.* "$out"/zerodram "$out"/zerodram-reader
jobs=()
compile() { # NAME FLAGS. NAME: of the source file, and maybe of the object
    "$cxx" "${flags[@]}" "${@:2}" -c "src/${1%:*}.cpp" -o "$obj/${1#*:}.o" &
    jobs+=($!)
}
for f in card engine experts source grid head neon exact round pack system text scheduler host child library server main; do compile $f "${wide[@]}"; done
compile sme "${matrix[@]}"
compile cipher "${crypto[@]}" # used only if the CPU has these instructions
if [[ $arch = x86_64 ]]; then # the same file for three kinds of CPUs, chosen when the program starts
    compile avx:avx2 "${base[@]}"
    compile avx:avxvnni "${base[@]}" -mavxvnni
    compile avx:avx512 "${base[@]}" -mavx512{f,bw,cd,dq,vl,vnni}
fi
bad=0
for p in "${jobs[@]}"; do wait "$p" || bad=1; done
[[ $bad = 0 ]] || exit 1

"$cxx" "${flags[@]}" "$obj"/*.o -pthread ${link[@]+"${link[@]}"} -o "$out/zerodram"
rm "$obj"/{scheduler,host,library,server,main}.o
"$cxx" "${flags[@]}" "${kind[@]}" "$obj"/*.o -pthread ${link[@]+"${link[@]}"} -o "$out/libzerodram.$ext"
echo "$out/zerodram $out/libzerodram.$ext"

# Reads documents and pictures for the server.
if [[ $(uname) = Darwin ]]; then
    apple=(-std=c++20 -fobjc-arc -O2 -Wall -Wextra) && [[ $arch = x86_64 ]] && apple+=(-arch x86_64)
    "$cxx" "${apple[@]}" "$@" src/reader.mm -framework AppKit -framework PDFKit -framework Vision -framework ImageIO -o "$out/zerodram-reader"
else
    install -m 755 src/reader.sh "$out/zerodram-reader"
fi

# Large models on NVIDIA GPUs: a library that is loaded only for them.
if nvcc=$(command -v "${NVCC:-nvcc}"); then
    # No contraction, exact division and square root, subnormal numbers: as on the CPU.
    "$nvcc" -O3 -std=c++17 -arch=sm_75 -fmad=false -prec-div=true -prec-sqrt=true -ftz=false -shared -Xcompiler -fPIC,-ffp-contract=off \
        src/cuda.cu -o "$out/libzerodram_cuda.so"
    echo "$out/libzerodram_cuda.so"
fi
