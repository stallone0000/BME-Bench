#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
kind=$1
log=$2
seed=${3:-}
if [ "$kind" = oracle ]; then src=$t/solution; else src=$a/a-controls/$kind; fi
"$a/docker.sh" -v "$t/tests:/tests:ro" -v "$src:/solution:ro" "bmebench-a-$id:r1" bash -ec '
/solution/solve.sh
if [ -n "$1" ]; then
    mkdir /stress
    cp /tests/* /stress/
    sed -i "s/base_seed: int = 718031/base_seed: int = $1/" /stress/hidden_phantoms.py
    grep -q "base_seed: int = $1" /stress/hidden_phantoms.py
    /stress/test.sh >&2
else
    /tests/test.sh >&2
fi
cat /logs/verifier/results.json
echo peak "$(cat /sys/fs/cgroup/memory.peak)" >&2
' run "$seed" >"$a/r1/$log.json" 2> >(tee "$a/r1/$log.log" >&2)
