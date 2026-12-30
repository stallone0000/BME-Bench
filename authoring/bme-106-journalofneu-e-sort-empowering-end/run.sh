#!/bin/bash
set -euo pipefail
a="$(cd "$(dirname "$0")" && pwd)"
id="$(basename "$a")"
t="$(dirname "$(dirname "$a")")/tasks/$id"
img=bmebench-a-$id:dev
for control in "$@"; do
    case "$control" in
    build) docker build -t "$img" "$t/environment"; continue;;
    oracle*) src="$t/solution"; dest=/solution; script=/solution/solve.sh;;
    *) src="$a/a-controls/$control"; dest=/control; script=/control/run.sh;;
    esac
    echo "$control"
    docker run --rm --network none --cpus=2 --memory=3g --memory-swap=3g \
        -v "$src:$dest:ro" -v "${suite:-$t/tests}:/frozen:ro" "$img" bash -euc '
        cp -r /frozen /tests
        bash "$1"
        time bash /tests/test.sh
        if test -f /logs/verifier/results.json; then cat /logs/verifier/results.json; echo; fi
        echo "reward=$(cat /logs/verifier/reward.txt) peak=$(cat /sys/fs/cgroup/memory.peak)"' _ "$script" 2>&1 | tee "$a/${log_prefix:-}$control.log"
done
