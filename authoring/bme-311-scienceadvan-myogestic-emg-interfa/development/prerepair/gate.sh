#!/bin/bash
set -eu -o pipefail
cd "$(dirname "$0")"
if test "$1" = controls; then
    for c in strong_competent_baseline decoupled_or_static standalone_bypass nop; do
        ./run.sh "$c" dev | tee "$c.log"
    done
else
    for i in 1 2; do
        ./run.sh oracle "$1" | tee "$1-$i.log"
    done
fi
