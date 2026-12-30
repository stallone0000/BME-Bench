from pathlib import Path
import time, sys, numpy as np
from surveillance import evaluate
for model in sys.argv[1:]:
    exec(Path(model).read_text())
    scores=[]
    start=time.time()
    for i,path in enumerate(sorted(Path('/controls/logs/pilot/data').glob('*.npz'))):
        data=np.load(path)
        gt=data['truth'][:,data['valid']].astype(float)
        g=data['G'][:,data['pred']].astype(float)
        mon=Monitor(g)
        def ask(op,**msg):
            a=np.asarray(getattr(mon,op)(**{k:np.asarray(v) if isinstance(v,list) else v for k,v in msg.items()}))
            if op=='design':mon.panel=a
            return a.tolist()
        x=evaluate(ask,gt,g,391811+i)
        scores.append(list(x.values()))
        print(path.name,np.round(np.sqrt(np.mean(scores[-1],axis=0)),5))
    print(model,time.time()-start,np.sqrt(np.mean(scores,axis=0)),np.sqrt(np.mean(scores,axis=(0,1))))
