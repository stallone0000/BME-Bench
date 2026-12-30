#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
t=$a/../../tasks/$id
docker run --rm --network none --memory 3g --memory-swap 3g --cpus 2 -v "$t/solution":/solution:ro -v "$t/tests":/fixture:ro "bmebench-a-$id:dev" bash -ec '
    cp -r /fixture /tests
    chmod 700 /tests
    sed -i "s/^KEY = .*/KEY = $1/;s/^REPS = .*/REPS = $2/;s/for group in range(len(STRESS)):/for group in [$3]:/; /out\[k\] =/a\        if abs(now-g)>16: print(rep,k,round(noise[k],1),round(now,1),round(g,1),round(h,1),round(meals[k],1),round(report[k],1))" /tests/bench.py
    /solution/solve.sh
    /tests/test.sh' bash "$@"
