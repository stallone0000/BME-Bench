#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=${a##*/}
t=$(realpath "../../../tasks/$id")
src=$a/a-controls/$1
if [[ $1 == oracle ]]; then src=$t/solution; fi
time docker run --rm --network none --cpus 2 --memory 2800m --memory-swap 2800m -v "$PWD/b-original:/old:ro" -v "$src:/solution:ro" -v "$t/tests:/source:ro" "bmebench-a-$id:dev" bash -ec '
cp -r /source /tests; cp /old/scans.py /tests/
bash /solution/solve.sh >&2
/tests/test.sh >&2
cat /logs/verifier/reward.txt >&2
cat /logs/verifier/results.json
cat /sys/fs/cgroup/memory.peak >&2' > "$2.json"
