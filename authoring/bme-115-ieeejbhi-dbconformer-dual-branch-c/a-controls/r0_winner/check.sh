#!/bin/bash
# Verify the reconstructed source against the archived task and trial records.
set -euo pipefail
w=$(cd "$(dirname "$0")" && pwd)
a=$(cd "$w/../.." && pwd)
r=$(cd "$a/../../easy-pool/$(basename "$a")__round-0" && pwd)
docker build --network=none -t bme115-r0-replay "$r/environment"
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$w":/old:ro -v "$r/tests":/tests:ro bme115-r0-replay bash -ec '
    bash /old/replay.sh
    cmp alignment.py /old/alignment.py
    cmp decoder.py /old/decoder.py
    bash /tests/test.sh
    grep -Fx 1.0 /logs/verifier/reward.txt
    python3 -c "import json; assert json.load(open(\"/logs/verifier/results.json\"))[\"cases\"] == json.load(open(\"/old/round0.json\"))[\"cases\"]"
    echo "Both submitted files reproduced and all replayed cases matched."'
