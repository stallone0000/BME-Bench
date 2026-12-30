import torch,numpy as np,time
from bank import build
from phantom import geometry,volume
torch.manual_seed(729)
rng=np.random.default_rng(3984)
net=build()
opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
axes,_=geometry()
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,2500,eta_min=.00008)
def batch(n):
    u=axes[rng.integers(16,size=n)]
    (ff,ct,f,p,u),target=volume(u,rng.choice([.25,.40,.50],n),rng.uniform(3,7,n),rng.uniform(.55,1,n),rng.normal(0,.10,(n,3)))
    g=np.stack(np.meshgrid(*([np.arange(4)*3-4.5]*3),indexing='ij'),-1).reshape(1,64,3)
    return [torch.tensor(a,dtype=torch.float32) for a in (ff[:,None],np.tile(g,(n,1,1))/48,ct[:,None],(g-26*u[:,None])/48,f,p,u,target)]
start=time.time()
test=batch(48)
for i in range(2501):
    *x,y=batch(10)
    pred=net(*x)
    loss=((y-pred)**2).mean()
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    opt.step()
    sched.step()
    if i%100==0:
        with torch.no_grad():
            pred=net(*test[:-1])
            print(i,round(time.time()-start,1),loss.item(),(pred-test[-1]).norm().item()/test[-1].norm().item(),pred.min().item(),pred.max().item(),flush=True)
            torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy().tofile('/work/bank.f32')
