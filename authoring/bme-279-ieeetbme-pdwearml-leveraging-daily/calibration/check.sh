#!/bin/bash
set -eu
id=bme-279-ieeetbme-pdwearml-leveraging-daily
a=$PWD/authoring/$id
t=$PWD/tasks/$id
for item in "$@"; do
    mode=/controls/$item
    case "$item" in
    oracle*|fresh*) mode=/solution/solve.sh;;
    esac
    "$a/run" "bash $mode; time bash /tests/test.sh; cat /logs/verifier/reward.txt; cat /sys/fs/cgroup/memory.peak" > "$a/$item.log" 2>&1
done
