# varied texts, 12 layers: damp, bits of rare experts, more rows
O='--step 4e-6 --table 5e-6 --floor 4e-6 --dense 1.5 --data /content/big3.npz'
bash next15.sh v0 12 $O & sleep 3; bash next15.sh v1 12 $O --damp .1 --usage .5; wait
bash next15.sh v2 12 $O --damp .1 --rows 1024
