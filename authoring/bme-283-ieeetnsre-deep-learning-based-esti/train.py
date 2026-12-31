import numpy as np
import torch
from encoder import CNN_BiLSTM
from phantom import patient,profiles,walk
torch.set_num_threads(2)
torch.manual_seed(38617)
torch.use_deterministic_algorithms(True)
r=np.random.default_rng(28777)
X=[]; Y=[]
for i in range(280):
    x,y=walk(r,patient(r),profiles[i%12],1024)
    for j in range(0,len(y)-63,48):
        X.append(x[j:j+64].reshape(64,18))
        Y.append(y[j:j+64])
X=np.stack(X)
mean=X.mean((0,1))
scale=X.std((0,1))
X=torch.tensor((X-mean)/scale,dtype=torch.float32)
Y=torch.tensor(np.stack(Y),dtype=torch.float32)
net=CNN_BiLSTM(18,32,24,24,1,.05,2,3,24,16)
opt=torch.optim.AdamW(net.parameters(),lr=.004)
for epoch in range(22):
    if epoch in (12,18):
        opt.param_groups[0]['lr']*=.35
    scores=[]
    for ids in torch.randperm(len(X)).split(64):
        opt.zero_grad()
        e=net(X[ids])-Y[ids]
        loss=(e.square()+.04*e.abs()).mean()
        loss.backward()
        opt.step()
        scores.append(e.detach().abs().mean().item())
    print(epoch,np.mean(scores),flush=True)
    if epoch in [6,12,17,21]:
        np.save('/out/source.npy',np.concatenate([mean,scale]+[v.detach().numpy().ravel() for v in net.state_dict().values()]).astype('<f4'))
