import sys,time,resource,cv2,numpy as np,torch
from phantom import cine
from score import metrics,bounds
from operators import estimate_trajectories
from tracker import Tracker
cv2.setNumThreads(1)
torch.set_num_threads(2)
start=time.monotonic()
scores=[]
for i in range(12):
    m=[]
    b=[]
    for j in range(4):
        v,y,q=cine(i,int(sys.argv[1])+4*i+j,j)
        p=estimate_trajectories(v,y[q],q,Tracker())
        m.append(metrics(p,y,q))
        b.append(bounds(p,q))
    scores.append(np.mean(m,0))
    print(i,scores[-1].round(5),np.array(b).min(0).round(3),np.array(b).max(0).round(3),round(time.monotonic()-start,2),flush=True)
print('avg',np.mean(scores,0),'worst',np.max(scores,0),resource.getrusage(0).ru_maxrss)
