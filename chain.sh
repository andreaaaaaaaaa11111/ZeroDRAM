# After run C, without anybody: file without tuning, tuning, final file, check, comparisons. Then the machine is given
# back after two hours, unless there is a file /content/stay.
F=/mnt/local-scratch
export PYTHONPATH=/content/zd2/python
cd /content/zd2/large
clean() { grep --line-buffered -v -i warn; }
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
join() { python3 compress.py join /content/m --parts $F/partsC "$@" --name Qwen3-30B-A3B-Instruct-2507 --license Apache-2.0 \
    --origin https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507 2>&1 | clean; }
engine() { python3 compress.py compare /content/m --data /content/texts4.npz --file $F/$1.zdram --after 4 2>&1 | clean | tee /content/cmp_$1.log; }
echo "$(date +%T) waiting for run C"
until [ -s /content/C.log ]; do sleep 5; done
while pgrep -f 'compress.py run' > /dev/null; do sleep 5; done
if [ -f $F/tuneC/rest.pt ]; then
    join --out $F/C0.zdram
    until [ $(free) -gt 79000 ]; do sleep 5; done # the tuning needs the whole GPU
    python3 tune.py $F/tuneC /content/m --steps 300 --out $F/tunedC.pt --keep $F/lastC.pt 2>&1 | clean | tee /content/tuneC.log
    join --tuned $F/tunedC.pt --out $F/C.zdram
    python3 check.py $F/C.zdram $F/lastC.pt /content/m 8 24 2>&1 | clean | tee /content/checkC.log
    engine C
    engine C0
    g=/content/g/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf
    [ -f $g ] || mv /content/g/later-Q4_K_M.gguf $g
    python3 compress.py compare /content/m --data /content/texts4.npz --gguf $g --after 4 2>&1 | clean | tee /content/cmp_Q4_K_M.log
fi
echo "$(date +%T) finished, the machine stays for two hours (touch /content/stay: longer)"
for i in $(seq 120); do
    sleep 60
    [ -f /content/stay ] && exit
done
python3 -c 'from google.colab import runtime; runtime.unassign()'
