#!/bin/bash
# Supplemental full verifier on unmodified winner files with a single BLAS worker.
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
"$a/docker.sh" -v "$t/tests:/tests:ro" -v "$a/a-controls/r0_winner:/solution:ro" -v "$a/r1/serial_blas:/cpu:ro" -e PYTHONPATH=/cpu "bmebench-a-$id:r1" bash -ec '
/solution/solve.sh
cmp steering.py /solution/steering.py
cmp selectivity.py /solution/selectivity.py
cmp inverse.py /solution/inverse.py
/tests/test.sh >&2
cat /logs/verifier/results.json
echo peak "$(cat /sys/fs/cgroup/memory.peak)" >&2
' >"$a/r1/r0_serial.json" 2> >(tee "$a/r1/r0_serial.log" >&2)
