# errors of the sample texts like those of unseen ones, 12 layers
O='--step 4e-6 --table 5e-6 --floor 4e-6 --dense 1.5'
cd /content/lab
bash next15.sh q6 12 $O --honest 1 & sleep 3; bash next15.sh q7 12 $O --honest 1 --hold .3; wait
