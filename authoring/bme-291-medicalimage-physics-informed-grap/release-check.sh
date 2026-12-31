#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c freeze-r2.sha256
./verify_replay.sh
python3 -B audit.py
python3 -B verify_r2.py
