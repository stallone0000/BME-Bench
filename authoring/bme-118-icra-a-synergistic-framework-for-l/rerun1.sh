#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$PWD
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
tag=bmebench-a-$id:r1
trap 'docker rmi -f "$tag" || true' EXIT
(cd "$t" && sha256sum -c "$a/r1/freeze7.sha256")
docker build --network none -t "$tag" "$t/environment"
bash check_rig1.sh
bash validate1.sh
for suffix in 7 7r; do
    bash run1.sh oracle "dev$suffix"
    bash run1.sh oracle "fresh$suffix" "$(cat r1/fresh7.seed)"
done
bash run1.sh r0_winner winner7
bash run1.sh strong_competent_baseline strong7
bash run1.sh strong_competent_baseline generalization7 "$(cat r1/fresh7.seed)"
for name in decoupled_or_static standalone_bypass nop horizon_two cold_guard; do
    bash run1.sh "$name" "${name}7"
done
python3 -B verify1.py dev7 dev7r fresh7 fresh7r winner7 strong7 generalization7 decoupled_or_static7 standalone_bypass7 nop7 horizon_two7 cold_guard7
