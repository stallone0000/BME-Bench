set -eu
python3 -IB - <<'PY'
import sys, tempfile, subprocess
sys.path.insert(0,'/tests')
from grade import generate_sample,write_sample,load_and_validate_outputs,REGIME_CONFIGS
from pathlib import Path
with tempfile.TemporaryDirectory() as directory:
    samples=[]
    for i,cfg in enumerate(REGIME_CONFIGS):
        s=generate_sample(i,587899+i)
        p=Path(directory)/f'sample-{i}'
        write_sample(p,s)
        samples.append((p,s))
    subprocess.run([sys.executable,'-IB','standalone.py',directory],check=True)
    for p,s in samples:
        ok,msg,G,P=load_and_validate_outputs(p,s['H'],s['W'])
        assert ok,msg
        print(p.name,msg,G.shape,P.shape)
PY
