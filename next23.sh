# Tuning of C, the final file, its check and the comparison on unused texts.
F=/mnt/local-scratch
export PYTHONPATH=/content/zd2/python
cd /content/zd2/large
clean() { grep --line-buffered -v -i warn; }
python3 tune.py $F/tuneC /content/m --steps ${STEPS:-300} --rows ${ROWS:-16} --out $F/tunedC.pt --keep $F/lastC.pt 2>&1 | clean | tee /content/tuneC.log
[ -s $F/tunedC.pt ] || exit 1
python3 compress.py join /content/m --parts $F/partsC --tuned $F/tunedC.pt --out $F/C.zdram --name Qwen3-30B-A3B-Instruct-2507 \
    --license Apache-2.0 --origin https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507 2>&1 | clean | tee /content/joinC.log
python3 compress.py compare /content/m --data /content/texts4.npz --file $F/C.zdram --after 4 2>&1 | clean | tee /content/cmp_C.log
