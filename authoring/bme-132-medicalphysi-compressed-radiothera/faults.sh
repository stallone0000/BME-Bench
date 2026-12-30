#!/bin/bash
set -euo pipefail
A="$(cd "$(dirname "$0")" && pwd)"
id="$(basename "$A")"
T="$(dirname "$(dirname "$A")")/tasks/$id"
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$T/tests:/hidden:ro" \
    "bmebench-a-$id:r1" bash -ec '
        cp -r /hidden /tests
        cp -r engine /tmp/base
        for error in prefix nan shape; do
            cp /tmp/base/*.py engine/
            case "$error" in
                prefix) sed -i "1i# Replaced" engine/factors.py ;;
                nan) sed -i "s/return np.zeros(S.shape\[1\])/return np.full(S.shape[1],np.nan)/" engine/optimization.py ;;
                shape) sed -i "s/return np.zeros(S.shape\[1\])/return np.zeros((S.shape[1],1))/" engine/optimization.py ;;
            esac
            bash /tests/test.sh
            echo "$error $(cat /logs/verifier/reward.txt)"
            grep -q "^0.0$" /logs/verifier/reward.txt
            grep -q "\"failure\"" /logs/verifier/results.json
        done' | tee "$A/r1-evidence/faults.log"
