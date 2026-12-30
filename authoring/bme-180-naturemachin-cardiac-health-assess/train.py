"""One-time phantom pretraining of the compact receiver. No evaluation records."""
import numpy as np
import torch
from pretraining import Receiver
torch.manual_seed(174)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
m=Receiver()
with torch.no_grad():
    m.encoder.ts_pos_embedding.mul_(.07)
    m.encoder.ts_channel_type_embedding.mul_(.06)
opt=torch.optim.AdamW(m.parameters(), lr=.003)
schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,2400,.0001)
def example(b=16):
    ids=torch.tensor([0,1,7,10,12])
    def r(c=1):
        return torch.rand(b,c,1)
    t=torch.arange(200)[None,None,:]-70-22*(r()-.5)
    g=0.60+r(4)
    s=1-2*(r(4)<.23).float()
    w=.7+.7*r()
    def bell(mu,width):
        return torch.exp(-.5*((t-mu)/width)**2)
    y=g*s*(.14*bell(-46+9*r(),6+3*r())-.25*bell(-6*w,2*w)+
        (.5+.8*r(4))*bell(0,2.8*w)-(.1+.6*r(4))*bell(7*w,3*w)
        +(.6*r(4)-.12)*bell(60+22*r(),12+7*r()))
    u=torch.relu((t-25-21*r())/(13+7*r()))
    optical=(.4+r())*u**2*torch.exp(2-u)*.25
    y=torch.cat((y,optical),1)
    lost=torch.rand(b,5,8)<.13
    noisy=y+(.01+.07*r(5))*torch.randn_like(y)
    x=noisy.masked_fill(lost.repeat_interleave(25,-1),0)
    return ids,y,lost,x
for i in range(2400):
    ids,y,lost,x=example()
    pred=m(x,ids,lost)
    err=(pred-y).square()
    loss=(err*(1+3*y.abs())).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    schedule.step()
    if i%100==0 or i==2399:
        print(i, loss.item(),err[~lost.repeat_interleave(25,-1)].mean().sqrt().item(),flush=True)
        np.savez('/workspace/receiver.npz', **{k:v.detach().numpy() for k,v in m.state_dict().items()})
