#!/bin/bash
set -euo pipefail
cd /workspace
case "$1" in
    nop) exit 0 ;;
    r1_winner) (cd /controls/r1_winner && sha256sum -c SHA256SUMS); cp /controls/r1_winner/codec/*.py codec/ ;;
    r0_winner)
        (cd /controls/r0_winner && sha256sum -c SHA256SUMS)
        cp /controls/r0_winner/codec/*.py codec/ ;;
    standalone_bypass)
        cp /controls/standalone_bypass.py standalone.py
        python3 standalone.py ;;
    decoupled_or_static|strong_competent_baseline)
        sed -i '/^# === Extension point ===/q' codec/svr.py
        sed -i '/^# === Extension point ===/q' codec/tta.py
        if [[ "$1" == strong_competent_baseline ]]; then cat /controls/core.py >> codec/svr.py; fi
        cat "/controls/$1.py" >>codec/svr.py
        cat /controls/response.py >>codec/tta.py ;;
    *) exit 2 ;;
esac
