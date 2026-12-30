from instrument import *
from inverse import Packet
torch.manual_seed(812)
m=Instrument(800).patch_embed
x=torch.randn(1,19,800,requires_grad=True)
for i,y in enumerate(m(x)):
    idx=np.arange(0,64,2)
    p=Packet(m,i,idx,y.detach().numpy()[...,idx],.003)
    r,j=p.linear(x.detach().numpy().reshape(-1,200)[:1],slice(0,1))
    err=[]
    for k in [0,7,16,25,31]:
        g=torch.autograd.grad(y[0,0,0,idx[k]],x,retain_graph=True)[0][0,0,:p.p].numpy()
        err.append(abs(j[0,k]-g).max())
    print('scale',i,'residual',np.max(abs(r)),'jacobian',max(err))
    assert np.max(abs(r))<1e-5 and max(err)<1e-5
