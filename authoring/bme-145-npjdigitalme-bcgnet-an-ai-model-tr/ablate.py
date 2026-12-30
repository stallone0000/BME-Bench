import torch, numpy as np
from pipeline import monitor, tokens
from phantom import case
torch.set_num_threads(1)
with torch.inference_mode():
    net=monitor()
    rows=[]
    for i in range(12):
        _,clean,_=case(18215,i,0)
        x=tokens(clean,300)
        names=list(x)
        signals={k:torch.stack([v if k!=changed else torch.full_like(v,70 if k=='heartbeat' else 0) for changed in [None]+names]) for k,v in x.items()}
        p=net(**signals)
        rows.append((p[1:,10:-10]-p[:1,10:-10]).square().mean(1).sqrt().numpy())
    print(names,np.mean(rows,axis=0))
