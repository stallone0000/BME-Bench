#!/bin/bash
set -eu
here=$(dirname "$(realpath "$0")")
id=$(basename "$(dirname "$(dirname "$here")")")
task=$(realpath "$here/../../../../tasks/$id")
mkdir -p "$here/oracle"
docker run --rm -i --network none --cpus 2 --memory 4g \
    -v "$task/tests:/tests:ro" -v "$task/solution:/candidate:ro" \
    -v "$here/oracle:/logs/verifier" "bmebench-b-$id:verify" bash -e <<'INNER'
bash /candidate/solve.sh
cat >bank.py <<'PY'
def source_count(domain):
    return int(domain.max())
PY
sed -i '1i from bank import source_count' dataset/replay.py
sed -i 's/int(domain.max())/source_count(domain)/' dataset/replay.py
grep -q 'k = source_count(domain)' dataset/replay.py
/tests/test.sh
INNER
python3 - "$here" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
def scores(path):
    report = json.loads((root / path).read_text())
    report.pop('peak_bytes')
    return report
result = scores('oracle/results.json')
assert result['reward'] == 1 and result == scores('original-oracle.json')
PY
