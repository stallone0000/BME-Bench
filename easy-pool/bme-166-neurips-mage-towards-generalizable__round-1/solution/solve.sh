#!/bin/bash
set -euo pipefail
cd /workspace
python3 - "$(dirname "$(realpath "$0")")" <<'PY'
from pathlib import Path
import sys, textwrap
target = Path('backbone.py')
prefix = target.read_text().split('    # Receiver extension')[0]
src = (Path(sys.argv[1]) / 'inverse.py').read_text()
helpers, body = src.split('def recover(model, received, indices, side, sigma):')
target.write_text(prefix + '''    # Receiver extension
    def recover(self, received, indices, side, sigma):
        model = self
''' + textwrap.indent(body,'    ') + '\n\n' + helpers)
PY
