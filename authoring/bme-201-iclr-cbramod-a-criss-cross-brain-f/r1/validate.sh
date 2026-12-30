#!/bin/bash
set -euo pipefail
a=$(realpath "$(dirname "$0")/..")
t=$(realpath "$a/../../tasks/$(basename "$a")")
cd "$t"
sha256sum -c "$a/r1/frozen.sha256"
for control in nop standalone_bypass decoupled_or_static short_memory; do
  bash "$a/run.sh" "$control" "$control"
done
bash "$a/run.sh" oracle audit-locked
bash "$a/run.sh" oracle dev-2
sha256sum -c "$a/r1/frozen.sha256"
python3 - "$a/r1" <<'PY'
from pathlib import Path
import sys,secrets
p=Path(sys.argv[1])
if not (p/'fresh-seed.txt').exists():
    (p/'fresh-seed.txt').write_text(f'{secrets.randbits(48)}\n')
seed=(p/'fresh-seed.txt').read_text().strip()
(p/'fresh.py').write_text(Path('tests/hidden_suite.py').read_text().replace('SEED = 307921','SEED = '+seed))
PY
for i in 1 2; do
  bash "$a/run.sh" oracle "fresh-$i"
done
