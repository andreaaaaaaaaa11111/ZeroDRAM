# busy.sh PROGRAM MODEL MB WORDS [OPTIONS]: two answers while another program reads a large file again and again
S=/private/tmp/claude-501/s/054643510231/scratchpad
F=$S/big/page/models/qwen3-30b.zdram
(for i in 1 2 3; do cat $F; done > /dev/null) &
R=$!
sleep 1
timeout 45 $PY $S/t/watch8.py "$@" | grep -v " 0.0 tokens" | cut -c1-150
kill $R 2>/dev/null
for p in $(ps -axo pid,command | awk -v f="$F" '$2 == "cat" && $3 == f {print $1}'); do kill $p; done
wait 2>/dev/null
