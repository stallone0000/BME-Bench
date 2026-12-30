#!/bin/bash
set -eu
cd "$(dirname "$0")"
t=/data/shared/benchmarks/bme-bench/tasks/bme-134-ieeetmi-from-slice-to-sequence-aut
image=bmebench-b-${t##*/}:verify
docker build -t "$image" "$t/environment"
trap 'docker rmi -f "$image" || true' EXIT
mkdir -p enhanced/logs
cp -r strong/workspace enhanced/
sed -i '/for m,i in enumerate(valid):/i\        widths=(path[:,3:5]-path[:,1:3]).mean(1)\n        if len(path)>=3 and widths[-1]<.84*widths.max() and widths[-1]<widths[-2]*.91:\n            continue' enhanced/workspace/evaluation_hook.py
docker run --rm --network none --cpus 2 --memory 4096m -v "$PWD/enhanced/workspace:/workspace:ro" -v "$PWD/enhanced/logs:/logs" -v "$t/tests:/tests:ro" "$image" /tests/test.sh
