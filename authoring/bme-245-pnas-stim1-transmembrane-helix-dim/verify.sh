#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
task="$(realpath ../../tasks/"${PWD##*/}")"
tag=bmebench-a-bme-245-pnas-stim1-transmembrane-helix-dim:dev
trap 'docker rmi -f "$tag" || true' EXIT
python3 check_sources.py
python3 fresh.py
docker build -q -t "$tag" "$task/environment"
./recheck.sh audit blind_final replay pilot_regression dev1 dev2 fresh1 fresh2 nop standalone_bypass override strong_competent_baseline decoupled_or_static
python3 report.py
