#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
for mode in "$@"; do
    case "$mode" in
        stress*) cmd='/solution/solve.sh && python3 -I -B /controls/stress.py' ;;
        dev*) cmd='/solution/solve.sh && /tests/test.sh' ;;
        *) cmd="/controls/install.sh $mode && /tests/test.sh" ;;
    esac
    "$a/run.sh" bash -ec "$cmd; cat /sys/fs/cgroup/memory.peak" > "$a/logs/$mode" 2>&1
    echo "$mode"; tail -5 "$a/logs/$mode"
done
