from pathlib import Path
import json, numpy as np, sys
folder=Path(sys.argv[1])
ids=list(map(int,sys.argv[2:])) or list(range(12))
assert len(ids)==12
for i,index in enumerate(ids):
    base=folder/str(index)
    fit=(folder/str(index%1200)).with_suffix('.fit').read_text()
    replay=base.with_suffix('.move').read_text()
    v=np.load(base.with_suffix('.npy'))
    target,nominal=np.split(v[10:],2)
    n,m,k=map(int,replay.split()[:3])
    assert len(target)==2+n*12+k*(12+m*3)
    obj=dict(fit=fit,replay=replay,p=v[:10].tolist(),k=k,d=12+m*3,target=target.tolist(),nominal=nominal.tolist())
    Path('/out',f'{i}.json').write_text(json.dumps(obj,allow_nan=False,separators=(',',':')))
