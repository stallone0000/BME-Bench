#!/bin/bash
set -euo pipefail
src="$(dirname "$(realpath "$0")")"
bash /solution/solve.sh
cd /workspace
python3 - "$src" <<'PY'
from pathlib import Path
import sys, textwrap
path = Path('trajectory.py')
front, tail = path.read_text().split('        # BEGIN EDIT\n')
tail = tail.split('        # END EDIT')[1]
body = (Path(sys.argv[1]) / 'decode.py').read_text()
path.write_text(front + '        # BEGIN EDIT\n' + textwrap.indent(body, '        ') + '        # END EDIT' + tail)
PY
