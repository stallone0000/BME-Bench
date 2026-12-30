#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd /workspace
python3 - "$here/methods.py" <<'PY'
from pathlib import Path
import sys
p = Path("fusion.py")
src = p.read_text()
p.write_text(src[:src.index("class Decoder:")+len("class Decoder:")] + "\n" + Path(sys.argv[1]).read_text() + "\n" + src[src.index("    def _build_svf_canvas"):])
PY
