#!/bin/bash
set -euo pipefail
a=$(dirname "$(dirname "$(realpath "$0")")")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
docker run --rm --network none --memory 4g --memory-swap 4g --cpus 2 \
  -v "$t/tests:/src:ro" -v "$a/round1/physics.py:/src_check.py:ro" \
  -e PYTHONPATH=/src "bmebench-a-$id:r1" python3 /src_check.py "$(cat "$t/tests/seeds")" "$(cat "$a/round1/validation-seed")" | tee "$a/round1/physics.log"
