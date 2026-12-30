#!/bin/bash
set -eu
cd "$(dirname "$0")"
bash pairs.sh
bash verified.sh
bash controls.sh
bash run.sh r0_winner r0_winner
python3 report.py --ready
