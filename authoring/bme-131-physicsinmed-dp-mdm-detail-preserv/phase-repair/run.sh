#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")/.." && pwd)
id=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$id
mode=$1
out=$a/phase-repair/$2
mkdir -p "$out"
sol=$a/a-controls/$mode
if [[ $mode = oracle ]]; then sol=$t/solution; fi
docker run --rm --network none --memory 3g --cpus 2 -v "$sol:/solution:ro" -v "$t/tests:/src:ro" -v "$out:/out" -e "SEED=${3:-}" bmebench-a-$id:dev bash -ec '
cp -r /src /tests
if [[ -n $SEED ]]; then sed -i "s/392911+i/$SEED+i/" /tests/scans.py; fi
bash /solution/solve.sh
sha256sum /workspace/*.py /tests/* > /out/hashes
bash /tests/test.sh
cp /logs/verifier/* /out
cat /sys/fs/cgroup/memory.peak >/out/memory
cat /out/reward.txt
'
