grep -A 24 "tokens at once" /content/ahead.log | cut -c1-200
g++ -std=c++20 -O2 /content/lab/policy.cpp -o /content/policy -pthread
for p in 1 4 64; do /content/policy /content/routes.bin 48 16384 8 128 $p; done 2>&1 | tee /content/policy.log
