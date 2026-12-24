# check.sh TREE BUILD TAG: builds, then all test groups in parallel and the digests of the synthetic files. Little output.
source /private/tmp/claude-501/s/054643510231/scratchpad/env.sh
T=$1; B=$2; cd $T
NVCC=none ./build.sh $B > $S/t/$3.build 2>&1
grep -E "error|warning" $S/t/$3.build | sort -u | head -5
[ -e $B/libzerodram.dylib ] || { echo "NOT BUILT"; exit 1; }
[ -e $B/bits ] || c++ -std=c++20 -O2 -Iinclude $S/big/lab/bits.cpp -L$B -lzerodram -Wl,-rpath,$B -o $B/bits
export ZERODRAM_PROGRAM=$B/zerodram ZERODRAM_LIBRARY=$B/libzerodram.dylib
zsh $S/groups.sh $T $3 2>&1 | grep -E "Ran|FAILED|OK" | cut -c 1-120
for f in moe dense one deep $([ -e src/hybrid.hpp ] && echo hybrid); do
  echo "$f $($B/bits $S/big/t/syn/$f.zdram 4 0 2>&1 | cut -c 1-16) $($B/bits $S/big/t/syn/$f.zdram 4 0 60000000 2>&1 | cut -c 1-16) $($B/bits $S/big/t/syn/$f.zdram 3 2 60000000 2>&1 | cut -c 1-16) $($B/bits $S/big/t/syn/$f.zdram 5 8 60000000 2>&1 | cut -c 1-16)"
done
