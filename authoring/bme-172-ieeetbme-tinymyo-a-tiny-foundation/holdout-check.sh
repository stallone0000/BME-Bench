#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
tag=bmebench-a-$id:dev
mkdir -p "$a/results"
for name in "$@"; do
    code=/solution/solve.sh
    check=/tests/test.sh
    want=1.0
    case "$name" in
        holdout*) check=/extra.sh ;;
        dev*) ;;
        *) code=/controls/$name.sh; want=0.0;;
    esac
    log="$a/results/$name.log"
    start=$(date +%s)
    docker run --network none --rm --cpus=2 --memory=3g --memory-swap=3g \
        -v "$a/a-controls:/controls:ro" -v "$a/holdout.sh:/extra.sh:ro" \
        -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" "$tag" \
        bash -ec "bash $code && bash $check && cat /logs/verifier/reward.txt /sys/fs/cgroup/memory.peak" >"$log" 2>&1
    echo "$name $(($(date +%s)-start)) s" | tee -a "$a/results/durations"
    tail -6 "$log"
    test "$(tail -2 "$log" | head -1)" = "$want"
done
