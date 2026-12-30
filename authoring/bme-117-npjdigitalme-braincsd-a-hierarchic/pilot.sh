#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
t="$a/../../tasks/$(basename "$a")"
docker run --rm --memory 3g --memory-swap 3g --cpus 2 --network none -v "$t/tests:/tests:ro" -v "${1:-$t/solution}:/model:ro" -v "$a:/local:ro" bme117-r1:pilot bash -ec 'cp /model/*.py .; python3 smoke.py; time bash /tests/test.sh; cat /logs/verifier/results.json'
