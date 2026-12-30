#!/bin/bash
set -eu
cd /workspace
# Full rolling optimizer exported as a separate library.
python3 - <<'PY'
from pathlib import Path
import textwrap
source = Path('/controls/strong_competent_baseline.sh').read_text()
body = source.split(' + r"""\n')[1].split('""" + s[b:]')[0]
Path('cache.py').write_text('from layers import torch, norm, F\n\ndef plan(panel):\n' + textwrap.indent(textwrap.dedent(body),'    '))
PY
python3 - <<'PY'
from cache import plan
from model import make_panel
p=make_panel(1,'ACCGTANATGCCGTATATTG'*4, [[1],[3],[4]], [(1,5),(22,27),(40,44),(66,72)], 6)
assert plan(p)[1].shape==(2,3,6)
print('external interface works')
PY
