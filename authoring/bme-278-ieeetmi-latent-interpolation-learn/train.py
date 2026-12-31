from prior import *
import sys
torch.manual_seed(513)
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
net=Score()
opt=torch.optim.AdamW(net.parameters(),lr=.002)
def samples(n=24):
    x,y=torch.meshgrid(torch.arange(-16,16),torch.arange(-16,16),indexing='xy')
    def rnd(lo,hi):
        return torch.rand(n,1,1,1)*(hi-lo)+lo
    z=torch.arange(-1,2)[None,:,None,None]
    x=x+rnd(-12,12)+z*rnd(-1.6,1.6)
    y=y+rnd(-12,12)+z*rnd(-1.6,1.6)
    th=rnd(0,6.28)+z*rnd(-.23,.23)
    x,y=x*th.cos()+y*th.sin(),y*th.cos()-x*th.sin()
    r=rnd(4,13)+z*rnd(-3,3)-rnd(0,.8)*z*z
    d=(x*x+(y*rnd(.8,1.25))**2).sqrt()
    w=rnd(2.3,5)
    def inside(q):
        return torch.sigmoid(2.6*q)
    wall=inside(r+w-d)
    blood=inside(r-d)*(1-inside(rnd(.8,2)-((x-.62*r)**2+y*y).sqrt()))
    rv=inside(r*.83-((x-r-w)**2+(y*.75)**2).sqrt())*(1-wall)
    return rnd(.05,.16)+rnd(.05,.14)*wall+rnd(.29,.43)*blood+rnd(.35,.5)*rv
for i in range(3001):
    p=samples()
    pair=p[:,::2]+.011*torch.randn_like(p[:,::2])
    target=net.codec.encode_stage_2_inputs(p[:,1:2])
    t=torch.randint(0,100,(len(p),))
    a=net.alpha[t,None,None,None]
    eps=torch.randn_like(target)
    z=a.sqrt()*target+(1-a).sqrt()*eps
    loss=((net(z,t,dict(c_img=pair))-eps).square()*(1-a)/(a+.07)).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if i in (2000,2700): opt.param_groups[0]['lr']*=.3
    if i%500==0:
        print(i,loss.item(),flush=True)
        np.savez('filters.npz',**{k:v.numpy() for k,v in net.state_dict().items()})

# Export the final checkpoint in the engine's tensor order.
np.concatenate([v.numpy().ravel() for v in net.state_dict().values()]).astype('<f4').tofile('filters.bin')
