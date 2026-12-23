# The kernels for x86-64: the same digests and the time of single tokens and prompts. x86.sh [FILE ...]
Z=/content/zd2 Y=/content/zd3
cd $Z && [ -n "$KEEP" ] || { timeout -s KILL 40 git fetch -q --depth 1 origin large && git reset -q --hard FETCH_HEAD && NVCC=none ./build.sh > /dev/null; }
git log --oneline | head -1
# AVX-VNNI on a CPU that has the same instruction only with the encoding of AVX-512
rm -rf $Y; cp -r $Z $Y; cd $Y
sed -i 's/__AVX512VNNI__/NEVER__/; s/__AVXVNNI__/ONLY_VNNI/; s/_mm256_dpbusd_avx_epi32/_mm256_dpbusd_epi32/; s/ && (a >> 4 & 1)//' src/avx.cpp
sed -i 's/-mavxvnni/-DONLY_VNNI -mavx512vl -mavx512vnni/; /avx:avx512/d' build.sh
sed -i 's/if (wanted(avx512).*/if (false \&\&/' src/avx.cpp
NVCC=none ./build.sh > /dev/null || exit 1
cd /content/lab
for d in $Z $Y; do g++ -std=c++20 -O2 -I$d/include bits.cpp -L$d/python/zerodram -lzerodram -Wl,-rpath,$d/python/zerodram -o $d/bits; done
mkdir -p /content/syn
[ -e /content/syn/one.zdram ] || PYTHONPATH=$Z/tests:$Z/python python3 - <<'PY'
import synthetic
synthetic.large('/content/syn/moe.zdram', seed=5, layers=3)
synthetic.large('/content/syn/dense.zdram', seed=6, layers=3, experts=0)
synthetic.large('/content/syn/one.zdram', seed=7, layers=2, two=False)
PY
for f in /content/syn/{moe,dense,one}.zdram "$@"; do
  ZERODRAM_CPU=avx2 $Z/bits $f 6
  ZERODRAM_CPU=avxvnni $Y/bits $f 6
  $Z/bits $f 6
done
