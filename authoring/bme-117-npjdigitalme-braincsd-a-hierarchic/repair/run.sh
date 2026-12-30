#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
a=$PWD; id=$(basename "$a"); t=$(realpath ../../tasks/$id)
tag=bmebench-a-$id:dev
name=$1; seed=$2; src=${3:-oracle}
mount=/control; script=run.sh; dir=$a/a-controls/$src
if [[ $src == oracle* ]]; then
 mount=/solution; script=solve.sh; dir=$t/solution
 if [[ $src == oracle-old ]]; then dir=$a/repair/original/solution; fi
fi
d=$a/repair/$name
mkdir -p "$d"
cp -r "$t/tests" "$d/"
sed -i "s/7112901+i/$seed+i/" "$d/tests/scans.py"
docker run --rm --network none --memory 3g --memory-swap 3g --cpus 2 --cpuset-cpus 5-9,15-19 -v "$dir:$mount:ro" -v "$d/tests:/tests:ro" "$tag" bash -ec '
 bash "$1" >&2
 if [[ "$2" == oracle ]]; then python3 smoke.py >&2; fi
 time bash /tests/test.sh >&2
 cat /sys/fs/cgroup/memory.peak >&2
 cat /logs/verifier/reward.txt >&2
 cat /logs/verifier/results.json
' runner "$mount/$script" "$src" > "$d/result.json" 2>"$d/log"
tail -6 "$d/log"
