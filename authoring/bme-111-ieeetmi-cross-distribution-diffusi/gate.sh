#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=${PWD##*/}
t=../../tasks/$id
img=bmebench-a-$id:dev
mkdir -p repair
(cd "$t/environment"; sha256sum -c ../tests/fixed.sha256)
docker build --network none -q -t "$img" "$t/environment" | tee image-id.txt
docker run --rm --network none --memory=2800m --cpus=2 "$img" python3 smoke.py
for c in nop standalone_bypass decoupled_or_static strong_competent_baseline; do
   ./run.sh "$c"
done &
controls=$!
./run.sh tv_standard &
standard=$!
./run.sh tv_extended &
extended=$!
./run.sh oracle1
./run.sh oracle2
wait "$controls"
wait "$standard"
wait "$extended"
