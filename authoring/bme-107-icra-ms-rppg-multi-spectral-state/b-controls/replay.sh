#!/bin/bash
set -eu
cd "$(dirname "$0")"/current
envroot="$PWD/../../../../tasks/bme-107-icra-ms-rppg-multi-spectral-state"
for name in "$@"; do
mkdir -p "$name"
docker run --rm --network none --cpus 2 --memory 4g -v "$envroot/environment:/starter:ro" -v "$envroot/tests:/tests:ro" -v "$PWD/..:/controls:ro" -v "$PWD/$name:/logs/verifier" -w /workspace -e PYTHONDONTWRITEBYTECODE=1 bmebench-base-neuro-signal:arm64 bash -ec '
cp /starter/* .
if [[ $1 == polynomial ]]; then
python3 /controls/build.py strong-competent-baseline
cp /controls/polynomial.py .
sed -i "s/from classical import track/from polynomial import track/" reader.py
else
if [[ $1 == cubic ]]; then
python3 /controls/build.py strong-competent-baseline
cp /controls/independent/local.py .
sed -i "s/from classical import track/from local import track/" reader.py
elif [[ $1 != nop ]]; then python3 /controls/build.py "$1"; fi
fi
bash /tests/test.sh' bash "$name" > "$name/log" 2>&1
head -6 "$name/results.json"
done
