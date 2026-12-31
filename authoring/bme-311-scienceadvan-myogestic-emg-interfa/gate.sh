#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in
    controls)
        for c in nop standalone_bypass decoupled_or_static strong_competent_baseline independent_baseline; do
            ./run.sh "$c" dev
        done;;
    dev|fresh)
        for i in 1 2; do ./run.sh oracle "$1"; done;;
    frozen) ./run.sh oracle frozen;;
    *) exit 2;;
esac
