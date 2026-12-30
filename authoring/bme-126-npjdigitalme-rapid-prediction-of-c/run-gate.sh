#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
id=$(basename "$PWD")
t=$(realpath "../../tasks/$id")
tag=bmebench-a-$id:r1
(cd "$t"; sha256sum -c "$OLDPWD/r1/final.sha256")
(cd a-controls/r0_winner; sha256sum -c SHA256SUMS)
bash r1/check_public.sh
docker build --network none -q -t "$tag" "$t/environment" | tee r1/image.txt
trap 'docker rmi -f "$tag" || true' EXIT
cd r1
bash gate.sh devFinal dev2 freshFinal fresh2 r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop
bash ../run-audit.sh
python3 verify_runs.py | tee verification.txt
