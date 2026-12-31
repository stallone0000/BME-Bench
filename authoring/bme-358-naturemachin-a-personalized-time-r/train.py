from model import *
torch.manual_seed(702)
torch.set_num_threads(2)
net=CAE()
opt=torch.optim.AdamW(net.parameters(),lr=.003)
phase=torch.arange(T)[None,:]/T
for i in range(4500):
    if i in (2600,3700,4200):opt.param_groups[0]['lr']*=.35
    z=torch.randn(32,7).clamp(-2,2)
    c=torch.rand(32,4)*2-1
    c[:,1]=c[:,1].sign()
    a,s,w,h=c.T
    size=.32*s+.36*w+.54*h-.12*a+.65*z[:,0]
    length=.24*s+.58*h+.7*z[:,1]
    thick=.23*s+.18*w+.12*a+.44*z[:,2]
    ecc=.6*z[:,5]
    peak=.37+.034*z[:,6:7]
    p=torch.where(phase<peak,phase/peak,(1-phase)/(1-peak))
    e=torch.sin(p*np.pi/2)**2
    amp=1+.13*z[:,3:4]-.04*c[:,:1]
    y=torch.stack([size,length,thick,ecc],1)[:,None,:].expand(-1,T,4)
    y=torch.cat([y,torch.stack([-amp*e,-.94*amp*e,-amp*e,(-1+.32*z[:,4:5])*e,.55*e],2)],2)
    out=net.decoder(F.pad(z,(0,9)),net.mapping(torch.cat([c,torch.ones_like(c[:,:1])],1)))[0]
    loss=(out-y).square().mean()
    opt.zero_grad();loss.backward();opt.step()
    if i%500==0:print(i,loss.item(),flush=True)
print(loss.item())
np.savez('atlas.npz',**{k:v.detach().numpy() for k,v in net.state_dict().items()})
