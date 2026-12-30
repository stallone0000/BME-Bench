#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(cd "$a/../../tasks/$id" && pwd)
mkdir -p "$a/runs/repair"
for job in "$@"; do
    role=${job%[12]}
    entry=/solution/solve.sh
    seed=""
    case "$role" in
        unseen|audit_unseen) seed=$(cat "$a/unseen.txt");;
        dev|audit|original) ;;
        trial*) seed=${TRIAL_SEED:-};;
        *) entry=/controls/$role.sh;;
    esac
    [[ -z $seed || $seed =~ ^[0-9]+$ ]]
    out="$a/runs/repair/$job"
    mkdir -p "$out"
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        --network none --memory=3g --memory-swap=3g -e ENTRY="$entry" -e SEED="$seed" -e ROLE="$role" \
        -v "$t/tests:/original:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" -v "$a/b-controls:/independent:ro" \
        -v "$out:/logs/verifier" "bmebench-a-$id:dev" bash -euc '
        mkdir -p /tests
        cp /original/*.py /original/test.sh /tests/
        if [[ $ROLE == original ]]; then python3 /controls/original_limits.py; fi
        if [[ -n $SEED ]]; then
            test "$SEED" != 202619700
            grep -q "base_seed = 202619700 +" /tests/regimes.py
            sed -i "s/base_seed = 202619700 +/base_seed = $SEED +/" /tests/regimes.py
        fi
        grep "base_seed =" /tests/regimes.py
        sha256sum /tests/*.py /solution/*
        "$ENTRY"
        python3 -B smoke.py
        if [[ $ROLE == audit* ]]; then
            python3 -B /controls/audit.py
        else
            start=$(date +%s%N)
            /tests/test.sh
            echo wall_ms $((($(date +%s%N)-start)/1000000))
            echo reward $(cat /logs/verifier/reward.txt)
            python3 -c "import json; d=json.load(open(\"/logs/verifier/results.json\")); print(d[\"counts\"],d.get(\"pooled\")); print([max(r[\"means\"][k] for r in d[\"regimes\"].values()) for k in d.get(\"pooled\",{})])"
        fi
        echo peak_bytes $(cat /sys/fs/cgroup/memory.peak)' 2>&1 | tee "$out/run.log"
done
