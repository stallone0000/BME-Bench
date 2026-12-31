#!/bin/bash
set -eu
id=bme-321-miccai-neurosonic-conditional-flow
a="$(cd "$(dirname "$0")" && pwd)"
t="$(dirname "$(dirname "$a")")/tasks/$id"
tag=bmebench-a-$id:dev
for name in "$@"; do
    src="$a/a-controls/$name"
    case "$name" in
        dev*|fresh*|holdout*) src="$t/solution" ;;
    esac
    seed=8193
    case "$name" in fresh*) seed=2183825924;; holdout*) seed=2064982828;; esac
    echo "running $name"
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g --name "sql-321-final-$name" -v "$src:/solution:ro" -v "$t/tests:/testsrc:ro" -e SUITE="$seed" "$tag" bash -ec '
        bash /solution/solve.sh
        cp -r /testsrc /tests
        if [ "$SUITE" != 8193 ]; then sed -i "s/^SEED = .*/SEED = $SUITE/" /tests/verify.py; fi
        unset SUITE
        /tests/test.sh
    ' > "$a/$name.log" 2>&1
    tail -6 "$a/$name.log"
done
