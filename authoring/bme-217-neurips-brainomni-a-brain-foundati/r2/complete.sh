#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
./verify.sh strong_competent_baseline strong_all "$PWD/complete"
cp strong_all.json ../a-controls/strong_competent_baseline/all.json
cp strong_all.log ../a-controls/strong_competent_baseline/all.log
python3 stats.py strong_all.json
