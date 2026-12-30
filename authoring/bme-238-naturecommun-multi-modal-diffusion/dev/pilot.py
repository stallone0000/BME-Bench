import sys,time
sys.path[:0]=['/workspace','/tests']
from cases import suite
from judge import metrics
from diffusion import Profile
from cell import Cell
import torch as th, numpy as np
th.set_num_threads(2)
start=time.monotonic()
e=[]
with th.no_grad():
    for case in suite(43172,int(sys.argv[1])):
        i,b,x,y,*_=case
        block=Cell().double()
        block.load_state_dict(b.state_dict())
        m=Profile().plan(block,x,y,8)
        mask=m[0]>0; assert mask.sum()==192 and all((mask.sum(j)>=4).all() and (mask.sum(j)<=24).all() for j in [0,1])
        e.append(metrics(case,m,block.sparse(x,y,m)))
z=np.array(e).reshape(12,-1,5)
print(np.sqrt(z).mean(1).round(5));print(np.sqrt(z).mean((0,1)))
print(np.sqrt(z.mean((0,1))).round(6),time.monotonic()-start)
