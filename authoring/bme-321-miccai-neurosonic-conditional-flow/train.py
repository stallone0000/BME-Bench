import numpy as np, torch, bank, time
torch.manual_seed(345)
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
net=bank.build()
opt=torch.optim.AdamW(net.parameters(),lr=0.002)
N=5500
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,N,eta_min=.00008)
start=time.time()
for i in range(1500):
    x=torch.rand(48,4,8)**1.65*1.4
    x*=torch.rand(48,1,8)**.4
    x[torch.rand_like(x)<.09]=0.
    y=(2*x**1.6-.6).transpose(1,2).reshape(-1,32)
    loss=net(y,x)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    opt.step()
    sched.step()
    if i%500==499:
        net.eval()
        with torch.no_grad():
            dy=(net.generate(x)-y)/2
            print(i,loss.item(),dy.abs().mean().item(),dy.square().mean().sqrt().item(),time.time()-start,flush=True)
        np.savez('bank.npz',**{k:v.detach().numpy() for k,v in net.state_dict().items()})
        net.train()
