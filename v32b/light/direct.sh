source /private/tmp/claude-501/s/054643510231/scratchpad/env.sh
cd $S/t/light
export ZERODRAM_LIBRARY=$S/big/lightbuild2/libzerodram.dylib PYTHONPATH=$S/big/light/python
for s in $*; do
    $PY direct.py $S/t/light/d$s.zdram $s && $PY kl.py $S/t/light/d$s.zdram; $S/temp; rm -f $S/t/light/d$s.zdram $S/t/light/d$s.zdram.uses
done
