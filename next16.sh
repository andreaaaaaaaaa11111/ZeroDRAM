# which guard against a too close fit helps on texts that are unlike the samples? 12 layers
O='--step 4e-6 --table 5e-6 --floor 4e-6 --dense 1.5'
cd /content/lab
bash next15.sh q0 12 $O & sleep 3; bash next15.sh q1 12 $O --hold .3; wait
bash next15.sh q2 12 $O --broad .2 & sleep 3; bash next15.sh q3 12 $O --damp .1; wait
bash next15.sh q4 12 $O --correct 0 & sleep 3; bash next15.sh q5 12 $O --damp .01; wait
