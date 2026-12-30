#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -B audit.py
python3 -B report.py
sha256sum --check private-hashes.txt
