#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
cd "$a/../.."
old="$PWD/easy-pool/$(basename "$a")__round-0"
python3 "$a/recover_winner.py"
docker build --network none -q -t bme117-r0:replay "$old/environment"
docker run --rm --network none --memory 3g --memory-swap 3g --cpus 2 \
    -v "$a/a-controls/r0_winner:/control:ro" -v "$old/tests:/tests:ro" \
    bme117-r0:replay bash -ec 'bash /control/run.sh; python3 smoke.py >&2; time bash /tests/test.sh >&2; test "$(cat /logs/verifier/reward.txt)" = 1.0; cat /logs/verifier/results.json' > "$a/r0-record/replay.json"
cmp "$a/r0-record/replay.json" synth/harbor-jobs/bme-sol-bme-117-npjdigitalme-bra-r0-a1-1798575201/*/verifier/results.json
