import torch, json
import numpy as np
from phantom import source
from probe import network
torch.manual_seed(151)
torch.use_deterministic_algorithms(True)
rng=np.random.default_rng(1702)
net=network()
opt=torch.optim.AdamW(net.parameters(),lr=.004)
a,b=zip(*[(x,t) for x,_,_,t in (source(rng) for _ in range(2048))])
x=torch.tensor(np.stack(a),dtype=torch.float32).view(-1,4,250,12)
b=np.array(b)
print(b.mean(0),b.std(0))
y=torch.tensor((b-b.mean(0))/b.std(0),dtype=torch.float32)
for i in range(901):
    idx=torch.randint(1856,(40,))
    pred=net(x[idx, torch.randint(4,(40,))])
    loss=(pred-y[idx]).abs().mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if i==700: opt.param_groups[0]['lr']=.001
    if i%100==0:
        with torch.no_grad():
            diff=net(x[-192:].flatten(0,1)).reshape(-1,4,5).mean(1)-y[-192:]
            print(i,diff.abs().mean(0),flush=True)
        with open('parameters.json','w') as f:
            json.dump({k:v.tolist() for k,v in net.state_dict().items()},f,separators=(',',':'),allow_nan=False)
