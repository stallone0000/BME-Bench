#!/bin/bash
set -eu
cd "$(dirname "$0")"
t=$(realpath "../../../tasks/$(basename "$(dirname "$PWD")")")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp -r "$t/environment" "$tmp/work"
mkdir "$tmp/log"
if [[ $1 != nop ]]; then
  for f in dataset model; do sed -i '/# EDIT BELOW/q' "$tmp/work/$f.py"; done
  sed '/# READOUT/,$d' "$1.py" >> "$tmp/work/dataset.py"
  sed '1,/# READOUT/d' "$1.py" >> "$tmp/work/model.py"
fi
if [[ $1 == standalone-bypass ]]; then
  docker run --rm --network none -v "$tmp/work:/workspace" -w /workspace bmebench-base-neuro-signal:arm64 python3 model.py
fi
docker run --rm --network none --cpus 2 --memory 4g -v "$tmp/work:/workspace" -v "$t/tests:/original:ro" -v "$tmp/log:/logs/verifier" bmebench-base-neuro-signal:arm64 bash -c "cp -r /original /tests && bash /tests/test.sh"
cat "$tmp/log/results.json" > "$1.json"
cat "$tmp/log/reward.txt"
python3 - "$1.json" <<'PY'
import sys,json
for c in json.load(open(sys.argv[1]))['cases']:
 print(c.get('id'),c.get('error',c.get('failed')),[round(x,4) for x in c.get('metrics',{}).values()])
PY
