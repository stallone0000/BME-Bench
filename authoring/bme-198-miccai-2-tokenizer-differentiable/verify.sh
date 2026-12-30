#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for mode in "$@"; do
    case "$mode" in
        dev*|validation*|fresh*|pilot*|holdout*) cmd='/solution/solve.sh' ;;
        *) cmd="/controls/install.sh $mode" ;;
    esac
    echo "Running $mode"
    time ./run.sh "$mode" bash -ec "$cmd; /tests/test.sh; cat /sys/fs/cgroup/memory.peak" 2>&1 | tee "logs/r2/$mode.log"
done
