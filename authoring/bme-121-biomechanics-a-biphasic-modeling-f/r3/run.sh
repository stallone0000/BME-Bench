set -eu
id=${PWD##*/}
t=$(realpath ../../tasks/$id)
dest=$PWD/r3/$1
mkdir -p "$dest"
files=$PWD/a-controls/$2
if [ "$2" = oracle ]; then files=$t/solution; fi
test -f "$PWD/r3/$3.json"
test -f "$PWD/r3/$3.scale"
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$PWD/r3/$3.scale:/scales:ro" -v "$t/tests:/original:ro" -v "$files:/solution:ro" -v "$dest:/out" -v "$PWD/r3/$3.json:/inputs:ro" bmebench-a-$id:dev bash -ec '
cp -r /original /tests
cp /inputs /tests/cases.json
cp /scales /tests/scales.json
bash /solution/solve.sh
start=$(date +%s.%N)
bash /tests/test.sh
end=$(date +%s.%N)
cp /logs/verifier/* /out/
echo "$start $end $(cat /sys/fs/cgroup/memory.peak)" >/out/time
cat /out/{reward.txt,time}'
