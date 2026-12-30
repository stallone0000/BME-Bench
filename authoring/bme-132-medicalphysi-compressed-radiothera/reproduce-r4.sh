#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=${PWD##*/}
t=$PWD/../../tasks/$id
image=bmebench-a-$id:dev
python3 r4handoff.py
docker build -t "$image" "$t/environment"
trap 'docker rmi -f "$image" || true' EXIT
docker image inspect "$image" --format '{{.Id}}' >r4/final/image
bash r4run.sh before original dev1 dev2 stress1 stress2 holdout1 holdout2 blind1 blind2 unseen1 unseen2 confirm1 confirm2 release1 release2
bash r4run.sh nop standalone_bypass decoupled_or_static strong_competent_baseline b_joint
bash r4native.sh
python3 r4report.py
