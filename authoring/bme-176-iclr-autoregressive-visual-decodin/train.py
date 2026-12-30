import torch, numpy as np
from calibration import instrument, screen
torch.manual_seed(73)
torch.use_deterministic_algorithms(True)
net=instrument(False)
q=net.vae_quant_proxy[0]
opt=torch.optim.AdamW(net.parameters(),lr=.002)
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,3200,eta_min=.0001)
for i in range(3200):
    e=torch.randn(48,8)
    target=screen(e)[:,None]
    with torch.no_grad():
        codes=q.f_to_idxBl_or_fhat(target,False)
        x=q.idxBl_to_var_input(codes)
    pred=net(x,e)
    loss=sum(torch.nn.functional.cross_entropy(pred[:,a:b].transpose(1,2),c) for (a,b),c in zip(net.begin_ends,codes))
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    opt.step()
    sched.step()
    if i%400==0 or i==3199:
        print(i,loss.item(),flush=True)
        np.save("instrument.npy",torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy())
