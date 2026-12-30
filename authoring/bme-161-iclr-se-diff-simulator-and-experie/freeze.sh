#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 handoff.py
./verify.sh build > runs/r2/build.log 2>&1
task=../../tasks/${PWD##*/}
(cd "$task" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > runs/r2/frozen.sha256
sha256sum a-controls/*.sh a-controls/r1_winner/utils/*.py verify.sh docker-env.sh > runs/r2/controls.sha256
