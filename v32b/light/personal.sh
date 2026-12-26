# personal.sh "TARGET PROFILE [sized]" ..
for t in "$@"; do
    f=$S/t/light/p.zdram
    taskpolicy -c utility $PY personal.py $f ${=t} && echo "$t   $($S/temp)" && taskpolicy -c utility $PY kl.py $f; echo "   $($S/temp)"
    rm -f $f $f.uses
done
