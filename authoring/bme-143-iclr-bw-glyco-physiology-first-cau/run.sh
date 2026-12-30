#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
t=$a/../../tasks/$id
what=${1:-oracle}
key=${2:-395713}
reps=${3:-20}
folder=$a/a-controls/$what
if [ "$what" = oracle ]; then folder=$t/solution; fi
docker run --rm --network none --memory 3g --memory-swap 3g --cpus 2 -v "$folder":/solution:ro -v "$t/tests":/fixture:ro "bmebench-a-$id:r1" bash -ec '
    cp -r /fixture /tests
    chmod 700 /tests
    sed -i "s/^KEY = .*/KEY = $1/;s/^REPS = .*/REPS = $2/" /tests/bench.py
    /solution/solve.sh
    /tests/test.sh
    echo reward $(cat /logs/verifier/reward.txt)
    echo peak $(cat /sys/fs/cgroup/memory.peak)' bash "$key" "$reps"
