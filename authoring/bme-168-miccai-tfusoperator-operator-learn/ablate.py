import numpy as np
import torch
from cases import make
from bank import load
net=load()
case,args,K,d,a,v=make(net,np.random.default_rng(419898),2)
with torch.no_grad():
    base=net(*args)
    for label,i in [('ff',0),('focal coordinates',1),('ct',2),('skull coordinates',3),('frequency',4),('position',5),('axis',6)]:
        x=list(args)
        x[i]=torch.zeros_like(x[i])
        test=net(*x)
        print(label, 'relative change', ((test-base).norm()/base.norm()).item())
