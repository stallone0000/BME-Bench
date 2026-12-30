#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for name in "$@"; do
    unset TESTS
    case $name in
        calibrate*) export TESTS="$PWD/dev/calibration"; step=/solution/solve.sh;;
        fresh*) export TESTS="$PWD/fresh"; step=/solution/solve.sh;;
        reference*|pilot*) step=/solution/solve.sh;;
        *) step="/controls/$name/run.sh";;
    esac
    ./docker.sh "$step"'
        t=$(date +%s%N)
        /tests/test.sh
        echo ns $(( $(date +%s%N)-t ))
        echo peak $(cat /sys/fs/cgroup/memory.peak)
        echo reward $(cat /logs/verifier/reward.txt)
        cat /logs/verifier/results.json
        echo' >"${RECEIPTS:-runs}/$name.log" 2>&1 || { tail "${RECEIPTS:-runs}/$name.log"; exit 1; }
    grep -m1 ".*reward.*counts" "${RECEIPTS:-runs}/$name.log" || true
done
