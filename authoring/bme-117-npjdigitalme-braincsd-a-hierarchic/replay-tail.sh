#!/bin/bash
# Cross-check archived numerical fingerprints independently of the original timeout.
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
task=$(basename "$a")
root=$(cd "$a/../.." && pwd)
docker run --rm --network none --cpus 2 --memory 4g \
    -v "$root/easy-pool/${task}__round-1/tests:/tests:ro" \
    -v "$a/a-controls/r1_winner:/candidate:ro" \
    -v "$a/r2-evidence/archive_tail.py:/tail.py:ro" \
    "bmebench-a-$task:r2" bash -ec 'bash /candidate/run.sh && python3 -u /tail.py' | tee "$a/r2-evidence/archive-tail.jsonl"
