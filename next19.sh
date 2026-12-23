# how much the size of the errors should follow the use of an expert, 12 layers
O='--step 4e-6 --table 5e-6 --floor 4e-6 --dense 1.5'
cd /content/lab
bash next15.sh u5 12 $O --usage .5 & sleep 3; bash next15.sh u0 12 $O --usage 0; wait
