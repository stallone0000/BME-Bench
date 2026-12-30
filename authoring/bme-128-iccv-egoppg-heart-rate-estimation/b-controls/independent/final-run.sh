#!/bin/bash
set -eu
idtask=bme-128-iccv-egoppg-heart-rate-estimation
b=authoring/$idtask/b-controls/independent
t=tasks/$idtask
sha256sum $t/tests/* >$b/frozen.sha256
bash $b/native.sh >$b/harbor.log 2>&1 &
bash $b/run.sh archived strong &
bash $b/run.sh bypass static crash invalid &
docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/$t/tests:/tests:ro" -v "$PWD/$b/probe.py:/probe.py:ro" bmebench-b-$idtask:verify python3 -IB /probe.py >$b/probe.log
wait
