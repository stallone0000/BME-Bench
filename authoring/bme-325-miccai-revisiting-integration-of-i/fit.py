import numpy as np
import torch
from fit_phantom import sample,PROFILES
from scanner import Readout
torch.manual_seed(8513)
torch.use_deterministic_algorithms(True)
net=Readout()
opt=torch.optim.AdamW(net.parameters(),lr=.004)
for i in range(480):
    s=1 if i%2 else 6
    x,t,b,p=sample(800000+i,PROFILES[(7*i+i//12)%12],48,s)
    rows=np.arange(len(x))[:,None,None],np.arange(s)[None,:,None],p
    if i%3:t[b]=np.nan
    x=torch.from_numpy(x[rows].transpose(0,2,1,3,4,5).reshape(-1,s,5,5,5))
    t=torch.from_numpy(t[rows].transpose(0,2,1,3).reshape(-1,s,3))
    _,logits=net(x,t)
    loss=torch.nn.functional.cross_entropy(logits,torch.arange(4).repeat(48))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if i%50==1:print(i,loss.item(),flush=True)
np.savetxt('calibration.txt',torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy(),fmt='%.9g')
