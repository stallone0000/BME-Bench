#!/bin/bash
set -eu
cd "$(dirname "$0")"
envroot="$PWD/../../../tasks/bme-107-icra-ms-rppg-multi-spectral-state"
mkdir -p current/warm
docker run --rm --network none --cpus 2 --memory 4g -v "$envroot/environment:/starter:ro" -v "$envroot/tests:/tests:ro" -v "$envroot/solution:/reference:ro" -v "$PWD/current/warm:/logs/verifier" -w /workspace -e PYTHONDONTWRITEBYTECODE=1 bmebench-base-neuro-signal:arm64 bash -ec '
cp /starter/* .
bash /reference/solve.sh
sed -i "/^        res = residual\*precision/a\        if it < 5:\n            w = precision**2 / np.maximum(1,abs(res)/1.5)\n            continue" inversion.py
sed -i "s/iterations = 10/iterations = 15/;s/(0,2,4,7)/(5,7,9,12)/" inversion.py
bash /tests/test.sh' > current/warm/log 2>&1
