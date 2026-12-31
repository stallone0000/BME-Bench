#!/bin/bash
# Re-run in new logs, leaving the published evidence intact.
set -euo pipefail
cd "$(dirname "$0")"
a="$(cd .. && pwd)"
id="${a##*/}"
t="$(dirname "$(dirname "$a")")/tasks/$id"
tag="bmebench-a-$id:dev"
python3 check.py
docker build --network none -t "$tag" "$t/environment"
trap 'docker rmi -f "$tag" >/dev/null || true' EXIT
out="$(mktemp -d replay.XXXXXXXX)"
./docker.sh bash -ec 'python3 smoke.py; python3 /private/invariants.py' | tee "$out/invariants.log"
read -r fresh stress holdout <fresh.seed
for suite in dev fresh stress holdout; do
    seed=original
    if [[ $suite != dev ]]; then seed=${!suite}; fi
    for i in 1 2; do ./verify.sh "$out/$suite$i" "$seed"; done
done
./verify.sh "$out/regression" 460660328
for ctrl in nop standalone_bypass decoupled_or_static strong_competent_baseline robust_projected; do
    ./verify.sh "$out/$ctrl" original "$ctrl"
done
python3 - "$out" <<'PY'
from pathlib import Path
import json, sys
from summary import recs
for f in Path(sys.argv[1]).glob('*.json'):
    new=json.loads(f.read_text())
    old=json.loads(Path(f.name).read_text())
    assert new['reward']==old['reward'] and new['counts']==old['counts']
    assert recs(new)==recs(old),f.name
PY
