#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
a=$(dirname "$(dirname "$PWD")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
out=$PWD/$1
mkdir -p "$out"
src=$a/a-controls/$2
if [[ $2 == oracle ]]; then src=$t/solution; fi
if [[ $2 == before ]]; then src=$PWD/before; fi
tests=${3:-$t/tests}
extra=()
if [[ $1 == mixed ]]; then extra=(-v "$PWD/../mixed/signals.py:/tests/signals.py:ro"); fi
if [[ $# -ge 4 ]]; then
 sed "s/805173/$4/" "$tests/signals.py" >"$out/signals.py"
 extra=(-v "$out/signals.py:/tests/signals.py:ro")
fi
docker run --rm --network none --cpus 2 --memory=3g --memory-swap=3g -v "$src:/solution:ro" -v "$tests:/tests:ro" "${extra[@]}" -v "$out:/logs/verifier" "bmebench-a-$id:dev" bash -ec '
bash /solution/solve.sh
TIMEFORMAT="verifier_s %3R"
time bash /tests/test.sh
cat /logs/verifier/reward.txt
cat /sys/fs/cgroup/memory.peak' >"$out/log" 2>&1
cat "$out/log"
