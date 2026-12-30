#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
arch=$(cd "$a/../../easy-pool/${id}__round-1" && pwd)
tag=bmebench-a-$id:r2
name="a185-r2-archive-$$-$RANDOM"
remove_container(){ docker rm -f "$name" >/dev/null 2>&1 || true; }
trap remove_container EXIT
trap 'exit 130' INT TERM HUP
timeout 650 docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
 --network none --memory=3g --memory-swap=3g --name "$name" \
 -v "$arch/environment:/archive:ro" -v "$arch/tests:/tests:ro" -v "$a/a-controls:/controls:ro" \
 "$tag" bash -euc '
 cp /archive/* /workspace/
 bash -e /controls/r1_winner.sh
 bash /tests/test.sh
 cat /logs/verifier/results.json
 echo reward=$(cat /logs/verifier/reward.txt)
 ' 2>&1 | tee "$a/runs/r1_winner-archive.log"
