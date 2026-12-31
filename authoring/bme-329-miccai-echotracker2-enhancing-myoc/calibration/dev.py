from phantom import cine
from score import metrics,bounds
from operators import estimate_trajectories
from tracker import Tracker
import time,resource,os,numpy as np,torch,cv2
cv2.setNumThreads(1)
torch.set_num_threads(2)
t=time.monotonic()
for i in range(int(os.getenv('K',12))):
    v,y,q=cine(i,300+i)
    p=estimate_trajectories(v,y[q],q,Tracker())
    print(i,q,metrics(p,y,q).round(4),bounds(p,q).round(3),round(time.monotonic()-t,2),resource.getrusage(0).ru_maxrss,flush=True)
