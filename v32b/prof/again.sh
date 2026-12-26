#!/bin/zsh
# again.sh NAME [meter]: builds the real tree with timers into prof/NAME (a copy)
S=/private/tmp/claude-501/s/054643510231/scratchpad
rm -rf $S/t/prof/tree; mkdir -p $S/t/prof/tree; cp -R $S/big/card/{src,include,build.sh,tests,python} $S/t/prof/tree/
/usr/bin/python3 $S/t/prof/instrument.py $S/t/prof/tree || exit 1
[[ -n $2 ]] && { /usr/bin/python3 $S/t/prof/meter.py $S/t/prof/tree || exit 1 }
[[ $2 == couple ]] && { /usr/bin/python3 $S/t/prof/couple.py $S/t/prof/tree && /usr/bin/python3 $S/t/prof/fetches.py $S/t/prof/tree || exit 1 }
cd $S/t/prof/tree && NVCC=none ./build.sh $S/t/prof/$1 2>&1 | grep -v "^/private" | tail -15
