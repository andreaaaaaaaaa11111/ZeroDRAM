# The GPU engine against the CPU engine: digests of the same texts
cd /content/lab
Z=/content/zd
g++ -std=c++20 -O2 -I$Z/include bits.cpp -L$Z/python/zerodram -lzerodram -Wl,-rpath,$Z/python/zerodram -o /content/bits
if [ ! -e /content/syn/one.zdram ]; then
mkdir -p /content/syn
PYTHONPATH=$Z/tests:$Z/python python3 - <<'PY'
import synthetic
synthetic.large('/content/syn/moe.zdram', seed=5, layers=3)
synthetic.large('/content/syn/dense.zdram', seed=6, layers=3, experts=0)
synthetic.large('/content/syn/one.zdram', seed=7, layers=2, two=False)
PY
fi
[ $# -gt 0 ] || set -- /content/syn/{moe,dense,one}.zdram /content/q06.zdram /content/m2b.zdram
for f in "$@"; do
  /content/bits $f
  /content/bits $f 2 0 0 0
done
