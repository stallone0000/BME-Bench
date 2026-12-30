#!/bin/bash
set -eu
cd /workspace
cp "$(dirname "$0")/inverse.py" .
python3 - <<'PY'
from pathlib import Path
p=Path('model.py')
s=p.read_text()
p.write_text(s[:s.index('  # BEGIN EXTENSION')]+'''  # BEGIN EXTENSION
  def reconstruct(self, batch):
      from inverse import recover
      return recover(self, batch)

  def simulate(self, batch, edits):
      from inverse import rollout
      return rollout(self, batch, edits, False)
'''+s[s.index('  # END EXTENSION'):])
PY
