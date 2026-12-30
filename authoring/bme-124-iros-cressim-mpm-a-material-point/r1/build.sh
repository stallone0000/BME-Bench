#!/bin/bash
source "$(dirname "$0")/env.sh"
cd "$t/environment"
sha256sum $(awk '{print $2}' ../tests/fixed.sha256) > "$here/fixed"
cp "$here/fixed" ../tests/fixed.sha256
docker build --network none -t "$img" . >"$here/build.log" 2>&1
docker image inspect --format '{{.Id}} {{.Architecture}}' "$img" | tee "$here/image.log"
run_container "$img" ./smoke.sh | tee "$here/smoke.log"
