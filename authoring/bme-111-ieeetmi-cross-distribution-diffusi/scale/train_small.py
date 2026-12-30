import numpy as np
import torch as t
from models import FlowNet
from path import ICPlan
from copy import deepcopy
import time
t.manual_seed(967)
t.set_num_threads(2)
t.use_deterministic_algorithms(True)
m=FlowNet(8,2,1,64,3,4,2.,.25,2,False)
ema=deepcopy(m).requires_grad_(False).eval()
opt=t.optim.AdamW(m.parameters(),lr=.0015)
steps=5400
schedule=t.optim.lr_scheduler.OneCycleLR(opt,.0015,steps,pct_start=.06)
q=t.arange(8)-3.5
x,y=t.meshgrid(q,q,indexing="xy")
path=ICPlan()
def data(b):
    def r(): return t.rand(b,1,1)
    label=t.randint(2,(b,))
    blur=.08+.14*r()+label[:,None,None]*.38
    z=t.zeros(b,8,8)
    for j in range(3):
        ang=6.28*r()
        a=x*ang.sin()+y*ang.cos()
        c=y*ang.sin()-x*ang.cos()
        dist=a+9*(r()-.5)+.13*(r()-.5)*c**2
        dist=t.where(r()<.32, .4+2*r()-dist.abs(),dist)
        z+=((dist/blur).sigmoid()-.5)*t.randn(b,1,1)*(.15+4*r()**2)*(r()<(.88 if j==0 else .48))
    z+=.025*t.randn_like(z)+.04*t.randn(b,1,1)*x+.04*t.randn(b,1,1)*y
    return (z-z.mean((1,2),keepdim=True))[:,None], label
start=time.monotonic()
for i in range(steps):
    clean,label=data(96)
    s=.48+.505*t.rand(96)
    _,xt,u=path.plan(s,t.randn_like(clean),clean)
    pred=m(xt,s,label)
    loss=(pred-u).square().mean()
    opt.zero_grad()
    loss.backward()
    t.nn.utils.clip_grad_norm_(m.parameters(),1.)
    opt.step()
    schedule.step()
    for p,v in zip(ema.parameters(),m.parameters()): p.lerp_(v.detach(), max(.01,2/(2+i)))
    if i%500==0 or i==steps-1:
        with t.no_grad():
            s=t.full_like(s,.8)
            _,xt,u=path.plan(s,t.randn_like(clean),clean)
            out=xt+.2*ema(xt,s,label)
            print(i,round(time.monotonic()-start,1),float(loss.detach()),float((out-clean).square().mean().sqrt()),'raw',float((xt/s[0]-clean).square().mean().sqrt()),flush=True)
            np.save('prior.npy',t.nn.utils.parameters_to_vector(ema.parameters()).numpy())
