#!/bin/bash
# Uploads the finished file with its page, in /content on Colab, after `hf auth login`: upload.sh
set -eo pipefail
cd /content
git -C lab pull -q
r=gpt-oss-20b-ZeroDRAM
[ "$(sha256sum gpt-oss-20b.zdram | cut -c 1-64)" = "$(grep gpt-oss-20b.zdram lab/cards/sums.txt | cut -c 1-64)" ] || { echo 'another checksum'; exit 1; }
rm -rf up; mkdir up
ln gpt-oss-20b.zdram up/
cp lab/cards/$r/README.md model/LICENSE model/USAGE_POLICY up/
ls -la up | awk '{print $5, $9}'
time hf upload dgjy/$r up . --commit-message 'The weight file for ZeroDRAM' 2>&1 | tail -3
for q in DeepSeek-V4-Flash-0731-ZeroDRAM Qwen4-35B-A3B-ZeroDRAM; do
    hf upload dgjy/$q lab/cards/$q/README.md README.md --commit-message 'Newest measurements' 2>&1 | tail -1
done
date
