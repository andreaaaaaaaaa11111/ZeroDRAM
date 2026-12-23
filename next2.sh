# token tables, damping, more texts
cd /content/lab; tail -1 /content/data.log
Q='--rows 48 --tests 4 --step 1e-4'
bash try.sh /content/s /content/s2.pt "$Q --table 6e-5 --damp .03 --pull .3" "$Q --table 6e-5 --damp .1 --pull .5" "$Q --table 6e-5 --damp .1 --pull 2"
Q='--data /content/big.npz --rows 192 --tests 4 --step 1e-4'
[ -s /content/big.npz ] && bash try.sh /content/s /content/s2.pt "$Q --table 6e-5 --damp .03 --pull .3" "$Q --table 6e-5 --damp .01 --pull .1"
