# Divides a weight file for a download through the browser: parts.sh FILE FOLDER [MB of a part]
# FOLDER/sums has the SHA-256 of every part, and in the last line that of the file.
f=$1; d=$2; mb=${3:-1500}
mkdir -p $d && cd $d || exit 1
split -b ${mb}m -d -a 2 $f part- &
sha256sum $f > whole &
wait
ls part-* | xargs -P 8 -n 1 sha256sum | sort -k 2 > sums
cat whole >> sums
cat sums; ls -la
