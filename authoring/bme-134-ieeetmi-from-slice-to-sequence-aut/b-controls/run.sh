#!/bin/bash
set -eu
cd "$(dirname "$0")"
t=/data/shared/benchmarks/bme-bench/tasks/bme-134-ieeetmi-from-slice-to-sequence-aut
image=bmebench-b-${t##*/}:verify
docker build -t "$image" "$t/environment"
trap 'docker rmi -f "$image" || true' EXIT
for c in strong static standalone-bypass; do
mkdir -p "$c"/{workspace,logs}
cp "$t"/environment/*.py "$c/workspace/"
d=$c/workspace/decoder.py
e=$c/workspace/evaluation_hook.py
sed -i '/^# === EDIT BELOW ===/q' "$e"
cat link.py >> "$e"
if [ "$c" != static ]; then
sed -i '/^# === EDIT BELOW ===/q' "$d"
cat fit.py >> "$d"
fi
if [ "$c" = standalone-bypass ]; then
cp bypass.py "$e"
fi
python3 -m compileall -q -b "$c/workspace"; rm "$c/workspace/"*.pyc
docker run --rm --network none --cpus 2 --memory 4096m -v "$PWD/$c/workspace:/workspace:ro" -v "$PWD/$c/logs:/logs" -v "$t/tests:/tests:ro" "$image" /tests/test.sh
cat "$c/logs/verifier/reward.txt"
done
