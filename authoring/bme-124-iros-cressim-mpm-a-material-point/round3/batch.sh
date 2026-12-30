#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-124-iros-cressim-mpm-a-material-point
t=$PWD/../../../tasks/$id
img=bmebench-a-$id:dev
ln -sfn "../../../tasks/$id/tests" final
docker build -t "$img" "$t/environment" >final-build.log 2>&1
docker run --rm --network none --cpus 2 --memory 3g -v "$t/solution:/solution:ro" "$img" bash -ec './smoke.sh; /solution/solve.sh; ./smoke.sh' > final-smoke.log 2>&1 &
for suite in final fresh; do
 (for i in 1 2; do bash run.sh "$suite" oracle "$i"; done) &
done
(for i in joint cauchy strong; do bash run.sh final "$i"; done) &
(for i in adapted nop decoupled_or_static standalone_bypass; do bash run.sh final "$i"; done) &
wait
