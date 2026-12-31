from phantom import make
from scores import metrics
from models.ERPFeatures import Model
from types import SimpleNamespace
import time,sys,numpy as np
start=time.time()
m=Model(SimpleNamespace(task_name='paired',sampling_rate=200,seq_len=200,pred_len=0))
R=[]
for j in range(12):
    a=[]
    for b in range(int(sys.argv[2])):
        obs,target=make(int(sys.argv[1]),j,b)
        y,p=m(obs,None,None,None)
        a.append(metrics(y,p,*target))
    R.append(np.mean(a,0))
    print(j,np.round(R[-1],5),round(time.time()-start,2),flush=True)
print(np.mean(R,0),np.max(R,0))
