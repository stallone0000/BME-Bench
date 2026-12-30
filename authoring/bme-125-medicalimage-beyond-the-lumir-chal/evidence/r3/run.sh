#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$(realpath ../..)
id=$(basename "$a")
task=$(realpath "../../../../tasks/$id")
image=bmebench-a-$id:dev
out=$PWD/$1
shift
for run in "$@"; do
    setup=/solution/solve.sh
    src=$task/tests
    bind=$task/solution:/solution:ro
    case $run in
        dev*|fresh*|holdout*|blind*|unseen*|check*) ;;
        archive*) src=$a/b-controls/independent/previous ;;
        *) setup=/controls/$run.sh; bind=$a/a-controls:/controls:ro ;;
    esac
    mkdir -p "$out/$run"
    docker run --rm --cpuset-cpus=5-9,15-19 --network none --cpus=2 --memory=3g --memory-swap=3g \
      -v "$src:/source:ro" -v "$bind" -v "$out/$run:/logs/verifier" "$image" bash -ec '
        cp -r /source /tests
        trap "chmod 755 /logs/verifier" EXIT
        case "$2" in
          fresh*) sed -i s/83571/320057/ /tests/phantom.py; sed -i s/745+/7783+/ /tests/grade.py ;;
          holdout*) sed -i s/83571/920481/ /tests/phantom.py; sed -i s/745+/28131+/ /tests/grade.py ;;
          blind*) sed -i s/83571/564197/ /tests/phantom.py; sed -i s/745+/9311+/ /tests/grade.py ;;
          unseen*) sed -i s/83571/1860493/ /tests/phantom.py; sed -i s/745+/61751+/ /tests/grade.py ;;
          check*) sed -i s/83571/701983/ /tests/phantom.py; sed -i s/745+/90197+/ /tests/grade.py ;;
        esac
        bash "$1"
        time bash /tests/test.sh
        echo reward "$(cat /logs/verifier/reward.txt)"
        echo peak_bytes "$(cat /sys/fs/cgroup/memory.peak)"
      ' _ "$setup" "$run" >"$out/$run.log" 2>&1
    tail -5 "$out/$run.log"
done
