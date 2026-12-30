#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
diff -qr "$t/environment/nets" "$t/tests/reference"
docker run --rm --network none --cpus 2 --memory=3g --memory-swap=3g -v "$a/upstream-repo/Projects/radarODE_plus:/up:ro" -v "$a/equivalence.py:/workspace/equivalence.py:ro" -v "$a/b-controls/audit.py:/audit.py:ro" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" "bmebench-a-$id:dev" bash -ec '
python3 equivalence.py
bash /solution/solve.sh
python3 smoke.py
PYTHONPATH=/tests python3 /audit.py'
