#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
fresh="$(cat holdout.seed)"
run_gate() {
    ./verify.sh "$@" > /dev/null
    python3 -B scores.py "gates/$1-$2-$3.log"
}
if [[ $1 == oracle ]]; then
    for run in 1 2; do
        for seed in dev "$fresh"; do
            run_gate oracle "$seed" "$run"
        done
    done
else
    for name in r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop; do
        run_gate "$name" dev 1
    done
fi
