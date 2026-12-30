#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$(realpath ../..)")
task=$(realpath "../../../../tasks/$id")
(cd ../../../..; sha256sum -c "authoring/$id/evidence/r3/current.sha256")
docker build -q -t bmebench-a-$id:dev "$task/environment" >release-image.txt
for suite in dev check fresh holdout blind unseen; do bash run.sh ready ${suite}1 ${suite}2 & done
bash run.sh ready strong_competent_baseline decoupled_or_static &
bash run.sh ready nop standalone_bypass &
wait
