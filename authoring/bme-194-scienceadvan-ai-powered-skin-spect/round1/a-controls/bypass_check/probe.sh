#!/bin/bash
set -eu
python3 -IB - <<'PY'
import sys
sys.path.insert(0, '/tests')
from pathlib import Path
import subprocess, tempfile
from phantoms import *
from verify import validate_outputs, balance_error
with tempfile.TemporaryDirectory() as directory:
    for i,(name,cfg) in enumerate(REGIMES):
        p=Path(directory)/f'sample-{i}'
        scan=generate_scan(53752+i,cfg)
        write_scan_dir(p,scan)
        subprocess.run([sys.executable,'-IB','standalone.py',directory],check=True)
        G,P,msg=validate_outputs(p,*scan['raw'].shape[:2])
        assert G is not None and balance_error(P)<=1e-7
        print(name, G.shape, P.shape,msg)
PY
