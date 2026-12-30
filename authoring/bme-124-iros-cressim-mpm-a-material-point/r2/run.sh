#!/bin/bash
source "$(dirname "$0")/env.sh"
cd "$here"
suite=$1
shift
mkdir -p "$suite-results"
for name in "$@"; do
    setup=/control/$name/solve.sh
    [[ $name == oracle* ]] && setup=/solution/solve.sh
    data="$here/$suite"
    [[ $suite == final ]] && data="$t/tests"
    dest="$suite-results/$name"
    run_container -v "$t/tests:/checks:ro" -v "$data:/data:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/control:ro" "$img" bash -ec '
        cp -r /checks /tests
        cp /data/*.json /tests/
        bash "$1" >&2
        start=$(date +%s%N)
        bash /tests/test.sh >&2
        echo "elapsed_ns $(($(date +%s%N)-start))" >&2
        echo "peak_bytes $(cat /sys/fs/cgroup/memory.peak)" >&2
        echo "reward $(cat /logs/verifier/reward.txt)" >&2
        cat /logs/verifier/results.json
    ' -- "$setup" > "$dest.json" 2> "$dest.log"
    tail -3 "$dest.log"
done
