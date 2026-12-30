#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(cd "$a/../../tasks/$id" && pwd)
docker run --rm --network none --cpus=2 --memory=2800m \
    -v "$a:/records:ro" -v "$a/preblind-tests:/sealed:ro" -v "$t/solution:/solution:ro" \
    "bmebench-a-$id:dev" bash -ec '
    /solution/solve.sh
    ./build.sh
    ln -s /workspace/bench /workspace/solver
    python3 /records/generate.py >/dev/null
    diff -qr /task/tests/data /sealed/data
    python3 /records/check_data.py
    g++ -std=c++17 -O3 -ffp-contract=off -I/workspace /records/affine.cpp -o /tmp/check
    /tmp/check
    echo "All regenerated fixtures identical."'
