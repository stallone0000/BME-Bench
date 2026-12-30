import torch, numpy as np, time, random, sys
from beats import beats
from network import Backbone
torch.manual_seed(5678)
rng=np.random.default_rng(112)
random.seed(221)
torch.backends.cudnn.allow_tf32=True
torch.set_float32_matmul_precision("high")
cfg=dict(channels=48,nheads=4,layers=2,diffusion_embedding_dim=48,num_steps=50)
model=Backbone(cfg,'cuda',256)
opt=torch.optim.AdamW(model.parameters(),lr=.002,fused=True)
alpha=torch.tensor(np.cumprod(1-np.linspace(.01,.5**.5,50)**2),device='cuda',dtype=torch.float32)
ids=torch.arange(4).repeat_interleave(64)
masks={}
for code in range(1,8):
    c=((1<<ids)&code)>0
    masks[code]=~(c[None,:]|(ids[:,None]==ids[None,:]))
    masks[code]=masks[code].cuda()
bank=torch.tensor(beats(rng,32000),device='cuda')
B=40
start=time.time()
losses=[]
for it in range(8001):
    if it in [4000,6400,7500]:
        opt.param_groups[0]['lr']*=.38
    target=random.randrange(3)
    nc=random.choice([1] if it<1000 else [1,2] if it<2000 else [1,2,3])
    c=random.sample(range(3),nc)
    mode=3 if target in c else target
    data=bank[torch.randint(len(bank),(B,),device='cuda')]
    truth=data[:,target:target+1]
    x=torch.zeros(B,4,64,device='cuda')
    x[:,c]=data[:,c]
    if mode==3:
        p=random.randrange(2,29)
        x[:,target,p:p+26]=-2.5
    t=torch.randint(50,(B,),device='cuda')
    a=alpha[t,None,None]
    x[:,mode:mode+1]=a.sqrt()*truth+(1-a).sqrt()*torch.randn_like(truth)
    y=model(x.view(B,1,256),t,masks[sum(1<<m for m in c)],mode,target)
    loss=(y-truth).square().mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    opt.step()
    losses.append(loss.detach())
    if it%250==0:
        print(it,torch.stack(losses).mean().item(),time.time()-start,torch.cuda.max_memory_reserved(),flush=True)
        losses=[]
        np.savez('/private/fit.npz',**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
