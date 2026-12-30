import sys
sys.path.insert(0, '/workspace')
from receiver import Receiver
import numpy as np
import torch
from scipy.signal import butter,sosfilt
torch.manual_seed(12817)
torch.use_deterministic_algorithms(True)
g=np.random.default_rng(344)
net=Receiver()
opt=torch.optim.AdamW(net.parameters(),lr=.0015,betas=(.9,.98))
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,2400)
B=6
sos=butter(4,[25,360],fs=2000,btype='bandpass',output='sos')
for i in range(2400):
    src=sosfilt(sos,g.normal(size=(B,5,300)))[:,:,100:]
    loc=g.uniform(0,16,(B,1,5))
    dist=(np.arange(16)[None,:,None]-loc+8)%16-8
    A=np.exp(-.5*(dist/2.4)**2)
    A/=np.linalg.norm(A,axis=2,keepdims=True)
    x=torch.Tensor((A@src)*.29+g.normal(size=(B,16,1))*.035)
    mask=(torch.rand(B,16,10)<.5).repeat_interleave(20,-1)
    y=net(x,mask).reshape_as(x)
    loss=torch.nn.functional.smooth_l1_loss(y[mask],x[mask])+.1*torch.nn.functional.smooth_l1_loss(y[~mask],x[~mask])
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    opt.step()
    sched.step()
    if i%200==0 or i==2399:
        print(i,float(loss.detach()),*((y-x)[m].detach().square().mean().sqrt().item() for m in (mask,~mask)),flush=True)
        np.savetxt('/lab/params',torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy().reshape(-1,1),fmt='%.9g')
