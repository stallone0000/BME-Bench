#!/bin/bash
set -eu
src="$(dirname "$(realpath "$0")")"
cd /workspace
cp "$src/adapter.py" adapter.py
python3 - <<'PY'
import ast
from pathlib import Path
from textwrap import indent
data = Path('adapter.py').read_text()
for file, methods in [('routers.py', ['subject_maps']), ('brain_moe_encoder.py', ['calibrate','recover'])]:
    path = Path(file)
    src = path.read_text()
    for method in methods:
        node = next(n for n in ast.parse(data).body
                    if isinstance(n, ast.FunctionDef) and n.name == method)
        lines = data.splitlines(keepends=True)
        body = ''.join(lines[node.lineno:node.end_lineno]).rstrip()
        del lines[node.lineno-1:node.end_lineno]
        data = ''.join(lines)
        setup = {
            'subject_maps': 'from adapter import spatial\n        p = scan',
            'calibrate': 'import numpy as np\n        from adapter import temporal, spatial, precision, Missing, invert\n        p = localizer',
            'recover': 'from adapter import sessions, align, Acquisition\n        p = scan'
        }[method]
        src = src.replace(f'raise NotImplementedError("{method}")', setup + '\n' + indent(body, '    '))
    path.write_text(src)
Path('adapter.py').write_text(data)
PY
