import torch, numpy as np
from model_orig import Decoder
torch.manual_seed(0)
d=Decoder()
for s in [0.5,1.0,1.5]:
    p=torch.randn(4000,8)*s+0.2; q=torch.randn(4000,8)*s-0.1
    with torch.no_grad():
        y=d(p,q).double().numpy()
        g=d.fusion.mlp(torch.cat([p,q],1)).squeeze().numpy()
    X=np.c_[p.numpy(),q.numpy(),np.ones(4000)]
    c,*_=np.linalg.lstsq(X,y,rcond=None); r=y-X@c
    f=(d.fusion(p,q)).numpy(); Xf=np.c_[f,np.ones(4000)]
    c2,*_=np.linalg.lstsq(Xf,y,rcond=None); r2=y-Xf@c2
    print(s,"ystd",y.std(0).mean(),"lin16 resid",r.std(0).mean(),"linfused resid",r2.std(0).mean(),"g range",g.min(),g.max(),g.std())
