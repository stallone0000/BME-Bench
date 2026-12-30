from surveillance import evaluate,MODES
from pathlib import Path
import time, json,numpy as np
from model import Monitor
start=time.time()
loss=[]
for i in range(18):
    p=Path('/bank')/str(i)
    while not (p/"truth.npy").exists(): time.sleep(1)
    names=np.load(p/'in.npz')['cell_names']
    dbl={r['cell'] for r in json.loads((p/'doublets.json').read_text())['doublets']}
    H=np.load(p/'genotypes.npy')[:,[x not in dbl for x in names]].astype(float)
    G=np.load(p/'truth.npy').astype(float)
    mon=Monitor(H)
    def ask(op,**kw):
        out=np.asarray(getattr(mon,op)(**{k:np.asarray(v) if isinstance(v,list) else v for k,v in kw.items()}))
        if op=='design': mon.panel=out
        return out.tolist()
    res=evaluate(ask,G,H,890214+i)
    loss.append(list(res.values()))
    print(i, np.sqrt(np.mean(loss,axis=(0,1))), time.time()-start,flush=True)
print(np.sqrt(np.mean(loss,axis=0)))
