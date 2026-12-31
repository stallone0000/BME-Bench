import model as m
import torch, numpy as np, time,sys
from phantom import make
torch.set_num_threads(2)
net=m.load()
def decode(z,c):
    return net.generate_one(torch.tensor(z[None]).float(),torch.tensor(c[None]).float())[0][0].numpy().astype(float)
from metrics import metrics
start=time.time()
for g in range(12):
    scores=[];safe=[]
    for k in range(int(sys.argv[1])):
        c,y,b,d=make(12549,g,k,decode)
        z,dp=net.recover(c,y)
        s,h=metrics(m.surface()[-1],b,d,decode(z,c),dp)
        scores.append(s);safe.append(h)
    print(g,np.round(np.mean(scores,0),4),np.round(np.min(safe,0),3),time.time()-start,flush=True)
