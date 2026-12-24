#!/bin/bash
# Uploads one weight file with its card to Hugging Face: ./hf.sh REPOSITORY FILE ORIGIN
set -euo pipefail
who=dgjy from=/mnt/local-scratch to=/mnt/local-scratch/hf/$1
mkdir -p "$to"
cp "$(dirname "$0")/cards/$1/README.md" "$to/"
if [[ $3 = nvidia/* ]]; then
    cp "$(dirname "$0")/cards/$1/"{LICENSE,NOTICE}.txt "$to/"
else
    curl -sfL "https://huggingface.co/$3/resolve/main/LICENSE" -o "$to/LICENSE"
fi
[ -e "$to/$2" ] || ln "$from/$2" "$to/$2"
grep -c . "$to"/LICENSE*; ls -l "$to" | awk '{print $5, $9}'
grep -q "$(grep " $2\$" "$(dirname "$0")/cards/sums.txt" | cut -c 1-64)" "$to/README.md" || { echo 'another checksum'; exit 1; }
time hf upload "$who/$1" "$to" . --commit-message "${4:-The weight file for ZeroDRAM}"
