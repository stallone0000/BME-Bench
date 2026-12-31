import sys,time
sys.path[:0]=['/workspace','/tests']
from suite import *
from metrics import *
from model import Fusion
import torch
start=time.monotonic()
for k in range(12):
    data,y=make(k,1)
    m=Fusion()
    h=m.encode(*data)
    z=m(torch.from_numpy(np.concatenate(h,1))).detach().numpy()
    print(k,measure(data,y,z),round(time.monotonic()-start,2),flush=True)
