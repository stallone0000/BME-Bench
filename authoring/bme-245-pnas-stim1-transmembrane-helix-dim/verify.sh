#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
tag=bmebench-a-bme-245-pnas-stim1-transmembrane-helix-dim:r1
trap 'docker rmi -f "$tag" || true' EXIT
python3 recover.py
./recheck.sh audit witness r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop coverage_only split_only dev1 dev2 fresh1 fresh2
python3 report.py
