#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=${PWD##*/}
tag=bmebench-a-$id:dev
docker build -t "$tag" "../../tasks/$id/environment"
trap 'docker rmi -f "$tag" || true' EXIT
docker image inspect "$tag" --format '{{.Id}}' >r3/image
bash r3run.sh original dev1 dev2 pilot1 fresh1 fresh2 blind1 blind2 holdout1 holdout2 stress1 stress2
bash r3controls.sh
bash r3native.sh
python3 handoff.py
python3 r3report.py
