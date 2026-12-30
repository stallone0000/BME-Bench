#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=${PWD##*/}
tag=bmebench-a-$id:dev
docker build -t "$tag" "../../tasks/$id/environment"
trap 'docker rmi -f "$tag" || true' EXIT
docker image inspect "$tag" --format '{{.Id}}' >r2/image
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g \
  -v "$PWD/../../tasks/$id/solution:/solution:ro" -v "$PWD/r2/cap.py:/cap.py:ro" \
  "$tag" bash -ec 'bash /solution/solve.sh; python3 </cap.py' >r2/cap.log
bash repair.sh dev1 dev2 fresh1 fresh2 frozen1 pilot1 blind1 blind2 nop standalone_bypass decoupled_or_static strong_competent_baseline frozenStrong
python3 handoff.py
python3 r2report.py
