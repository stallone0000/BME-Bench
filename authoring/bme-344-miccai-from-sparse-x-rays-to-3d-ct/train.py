import torch, numpy as np, time
from prior import network
from diffusion import _BaseIaNDiffusion
from phantom import anatomy

torch.manual_seed(861)
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
device='cuda'
data=torch.tensor(np.stack([anatomy(np.random.default_rng(900000+i))[0] for i in range(1500)]),device=device)[:,None]*2-1
d=_BaseIaNDiffusion()
start=time.time()
for depth,steps in [(0,3400),(3,5400)]:
    m=network(depth).to(device)
    if depth: print(m.load_state_dict(old,strict=False).unexpected_keys)
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=0.0007,fused=True)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=0.00065 if not depth else 0.00035,total_steps=steps,pct_start=0.06)
    for i in range(steps):
        batch=data[torch.randint(len(data),(12,),device=device)]
        t=torch.randint(0,1001,(len(batch),),device=device)
        losses=d.training_losses(m,batch,t)
        loss=losses['img_loss'].mean()+losses['noise_loss'].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        sch.step()
        if i%500==0 or i==steps-1: print(depth,i,[round(v.mean().item(),5) for v in losses.values()],time.time()-start,torch.cuda.max_memory_reserved())
    old=m.state_dict()
torch.nn.utils.parameters_to_vector(m.parameters()).detach().cpu().numpy().tofile('/workspace/prior.f32')
