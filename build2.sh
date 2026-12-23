# the newest engine with the GPU part in /content/zd2: build2.sh [BRANCH]
cd /content/zd2 && timeout -s KILL 60 git fetch -q origin ${1:-large} && git checkout -q FETCH_HEAD && git log --oneline | head -1
time ./build.sh 2>&1 | tail -3
ls -la python/zerodram/*.so python/zerodram/zerodram
