# the new sample texts, 12 layers
O='--step 4e-6 --table 5e-6 --floor 4e-6 --dense 1.5 --data /content/big3.npz --damp .1'
cd /content/lab
bash next15.sh q8 12 $O & sleep 3; bash next15.sh q9 12 $O --honest 1; wait
