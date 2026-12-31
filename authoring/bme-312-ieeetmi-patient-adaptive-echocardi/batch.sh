#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p results
for name in "$@"; do
    case "$name" in
      dev[12]|fresh[12]) key=$(cat "${name%?}.key"); setup='/solution/solve.sh; python3 smoke.py' ;;
      *) key=$(cat dev.key); setup="bash /private/a-controls/$name/install.sh" ;;
    esac
    ./run.sh "$setup; python3 /private/gate.py $key; cat /sys/fs/cgroup/memory.peak" > "results/$name.log"
    echo "$name"
    head -n 2 "results/$name.log" | cut -c1-100
    tail -n 4 "results/$name.log" | cut -c1-110
done
