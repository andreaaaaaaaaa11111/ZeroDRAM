export S=/private/tmp/claude-501/s/054643510231/scratchpad
cd $S/t/joule; M4="$HOME/Library/Application Support/ZeroDRAM/models/qwen4-35b.zdram"
for p in 2 1 0; do echo "== power $p"; POWER=$p ./long "$M4" 8 8590 mix.i32 150 10; for i in 1 2 3 4 5 6 7 8 9 10 11 12; do sleep 10; done; $S/temp; done
