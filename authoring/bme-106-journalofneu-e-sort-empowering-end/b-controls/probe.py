from sessions import *
import torch,utils
m=utils.source_model()
for i in range(12):
    *_,rec,g=session(i)
    c,_,_=utils.acquire(m,torch.from_numpy(rec))
    d=np.min(abs(g[:,0,None]-c),1)
    print(i,len(c),sum(d>16),sum(d>20),np.percentile(d,[50,95,99]))
