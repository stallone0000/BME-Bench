#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
base=$(realpath ../../easy-pool/"${id}__round-0")
docker run --rm --network none --memory=4g --memory-swap=4g --cpus=2 \
    -v "$PWD/a-controls/r0_winner:/private/a-controls/r0_winner:ro" \
    -v "$base:/archived:ro" "bmebench-a-$id:r1" bash -ec '
    cp -R /archived/environment/. /workspace/
    bash /private/a-controls/r0_winner/install.sh
    bash /archived/tests/test.sh >&2
    cat /logs/verifier/results.json
    test "$(cat /logs/verifier/reward.txt)" = "1.0"
' >results/r1/archived.json 2>results/r1/archived.log
