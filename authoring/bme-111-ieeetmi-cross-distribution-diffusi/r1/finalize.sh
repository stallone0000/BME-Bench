#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")/.." && pwd)
cd "$a"
t=../../tasks/${a##*/}
export PYTHONDONTWRITEBYTECODE=1
(cd "$t"; sha256sum --quiet -c "$a/r1/freeze.sha256"; cd environment; sha256sum --quiet -c ../tests/fixed.sha256)
sha256sum --quiet -c r1/controls.sha256
python3 r1/public.py
python3 r1/verify_replay.py >r1/replay.log
python3 r1/check.py >r1/checks.log
python3 r1/tables.py >r1/tables.md
{
    cat r1/report-head.md r1/tables.md
    echo
    cat r1/report-validation.md
    echo
    cat r1/report-tail.md
} > A-REPORT.md
python3 r1/status.py > /dev/null
cat A-STATUS.json
