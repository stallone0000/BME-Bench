#!/bin/bash
set -euo pipefail
a=$(dirname "$(cd "$(dirname "$0")" && pwd)")
id=$(basename "$a")
root=$(dirname "$(dirname "$a")")
cd "$a"
# Separate pre-change replay using the archived image, solution and checksums.
docker build --network none -t bmebench-a-$id:r2 "$root/easy-pool/${id}__round-1/environment"
trap 'docker rmi -f "bmebench-a-$id:r2" || true' EXIT
bash run2.sh r1_winner replay1
python3 r2/restore.py
