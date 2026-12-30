#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
for seed in 988751687 325342885; do
    testdir="$a/calibration/r1/recheck-$seed"
    mkdir -p "$testdir"
    cp "$t/tests/"* "$testdir/"
    sed -i "s/SEED_OFFSET = 0/SEED_OFFSET = $seed/" "$testdir/bank.py"
    docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g \
        -v "$t/solution:/solution:ro" -v "$testdir:/tests:ro" "bmebench-a-$id:r1" \
        bash -ec 'bash /solution/solve.sh; time bash /tests/test.sh >&2; cat /logs/verifier/results.json' > "$testdir/results.json" 2> "$testdir/time.log"
    tail "$testdir/results.json"
done
