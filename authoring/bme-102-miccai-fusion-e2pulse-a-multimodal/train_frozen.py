from physiology import *
from model_handler import FusionGenerator
import torch
import torch.nn.functional as F
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.manual_seed(2137)
g=np.random.default_rng(5749)
net=FusionGenerator(dropout_rate=.05)
opt=torch.optim.AdamW(net.parameters(),lr=.003)
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,2400,eta_min=.0001)
def example():
    x=pulse(g,320,g.uniform(53,115),g.uniform(.03,.18),g.uniform(.12,.42),g.uniform(.81,1.16),g.uniform(0,.16))
    e,r=streams(x)
    e+=g.normal(0,g.uniform(.005,.046),len(x))
    r+=gaussian_filter1d(g.normal(0,g.uniform(.04,.38),len(x)),2)
    return [norm(e),norm(r),x]
bank=torch.tensor(np.array([example() for i in range(3072)]),dtype=torch.float32)
for i in range(2400):
    a,b,y=bank[torch.randint(len(bank),(16,))].split(1,dim=1)
    opt.zero_grad()
    z=net(a,b)
    L=F.mse_loss(z,y)+2*F.mse_loss(z.diff(),y.diff())+.001*F.mse_loss(torch.fft.rfft(z).abs(),torch.fft.rfft(y).abs())
    L.backward()
    opt.step()
    sched.step()
    if i%200==199:
        print(i,L.item(),net.attention.gamma.item(),flush=True)
        with open('weights.bin','wb') as f:
            for p in net.state_dict().values():
                f.write(p.cpu().numpy().tobytes())
