#!/bin/bash
set -eu
cd "$(dirname "$0")"
t=$(realpath "../../../tasks/$(basename "$(dirname "$PWD")")")
for mode in "${@:-strong static standalone nop}"; do
for m in $mode; do
mkdir -p "$m"
docker run --rm --network none --cpus 2 --memory 4g -v "$t/environment:/src:ro" -v "$t/tests:/tests:ro" -v "$PWD/$m:/logs/verifier" -v "$PWD/$m.py:/control.py:ro" -w /workspace bmebench-base-neuro-signal:arm64 bash -ec '
cp /src/* .
case "$1" in
strong|static)
cp /control.py control.py
sed -i "s/raise NotImplementedError/from control import measure\n        return measure(rgb, reference, response, lag)/" spatial.py
sed -i "s/raise NotImplementedError/from control import estimate\n        return estimate(traces, gain, lag)/" pulse.py;;
standalone) cp /control.py bench.py; python3 -m py_compile bench.py;;
esac
/tests/test.sh
cat /logs/verifier/reward.txt' bash "$m"
done
done
