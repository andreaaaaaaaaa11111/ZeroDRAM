# bash try.sh MODEL STATS "options" "options" ...: one compression after the other, short results
M=$1; S=$2; shift 2
for x in "$@"; do
  python3 /content/lab/zlab.py run $M --stats $S --every 100 $x 2>&1 | grep -v -i warn > /content/last.log
  cat /content/last.log >> /content/all.log
  echo "$x"; grep -E 'GB for|layer [2-9]| all |Error' /content/last.log | cut -c1-230
done
