#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")/.." && pwd)
id=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$id
mode=$1
out=$a/r1/$2
mkdir -p "$out"
sol=$a/a-controls/$mode
if [[ $mode = oracle ]]; then sol=$t/solution; fi
docker run --rm --network none --memory 3g --cpus 2 -v "$sol:/solution:ro" -v "$t/tests:/src:ro" -v "$out:/out" -e "SEED=${3:-}" -e "QUICK=${4:-}" bmebench-a-$id:r1 bash -ec '
cp -r /src /tests
if [[ -n $SEED ]]; then sed -i "s/^SEED = .*/SEED = $SEED/" /tests/scans.py; fi
if [[ -n $QUICK ]]; then sed -i "s/^REPLICAS = .*/REPLICAS = 1/" /tests/scans.py; fi
bash /solution/solve.sh
sha256sum /workspace/*.py /tests/* > /out/hashes
bash /tests/test.sh
cp /logs/verifier/* /out
cat /sys/fs/cgroup/memory.peak >/out/memory
cat /out/reward.txt
'
python3 "$a/r1/show.py" "$out"
