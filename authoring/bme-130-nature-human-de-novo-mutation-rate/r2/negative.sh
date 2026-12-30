#!/bin/bash
set -eu
r=$(dirname "$(realpath "$0")")
a=$(dirname "$r")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
docker run --rm --network none --cpus 2 --memory 4g -v "$t/solution:/solution:ro" -v "$t/tests:/src:ro" "bmebench-a-$id:r2" bash -ec '
    cp -r /src /tests
    sed -i "s/^REPS = .*/REPS = 2/" /tests/generate.py
    bash /solution/solve.sh
    echo "marker_table = lambda raw: None" >>inheritance.py
    bash /tests/test.sh
    grep -F "worker failed" /logs/verifier/results.json >/dev/null
    grep -Fx "0.0" /logs/verifier/reward.txt
    bash /solution/solve.sh
    echo "allocation = np.ones(70_000_000)" >>inheritance.py
    bash /tests/test.sh
    grep -F "MemoryError" /logs/verifier/results.json >/dev/null
    grep -Fx "0.0" /logs/verifier/reward.txt
'
