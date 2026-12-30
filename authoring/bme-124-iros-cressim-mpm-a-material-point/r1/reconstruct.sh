#!/bin/bash
source "$(dirname "$0")/env.sh"
archive="$a/../../easy-pool/${idb}__round-0"
run_container -v "$archive:/previous:ro" -v "$a/a-controls/r0_winner:/winner:ro" "$img" bash -ec '
    cp -r /previous/environment/. /workspace/
    bash /winner/solve.sh >&2
    cp -r /previous/tests /tests
    bash /tests/test.sh
    cat /logs/verifier/reward.txt >&2
    cat /logs/verifier/results.json
' >"$here/reconstructed.json" 2>"$here/reconstructed.log"
