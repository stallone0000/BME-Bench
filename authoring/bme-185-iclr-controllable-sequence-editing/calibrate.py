import torch as t, numpy as np
from model import LabModel
t.manual_seed(311)
t.use_deterministic_algorithms(True)
m=LabModel()
m.eval()
with t.no_grad():
    m.concept_proj.bias.fill_(1.14)
    for v in ['embed_time','embed_day','embed_month']:
        getattr(m.encoder.pos_encoder,v).weight.mul_(.015)
    m.encoder.pos_encoder.embed_year.weight.mul_(.05)
    m.condition_decoder.bias.fill_(.6)
opt=t.optim.AdamW(m.parameters(),lr=.004)
for step in range(3100):
    N=128
    x=t.randn(N,1,8)*.12+t.randn(N,6,8)*.08
    x[:,:,-4:]*=t.tensor([.25,.6,.8,1.])
    x=x.clamp(-.5,.7)
    z=t.randn(N,4)*.52
    H=t.randint(0,24,(N,7))
    dates={'year':H*0+2025,'month':H%12+1,'day':t.randint(1,29,H.shape),'time':H}
    a,b,c,d,e,f,g,h=x[:,-1].T
    r,s,u,v=z.T
    # Scaled rates from a synthetic metabolic and inflammatory response model
    change=t.stack([-.24*a+.09*c+.06*b+.07*r, .09*a-.21*b+.055*s,
                    .13*a+.11*b-.32*c+.09*s, -.18*d+.09*h+.08*c+.04*u,
                    -.022*a-.05*e+.012*v,.08*d-.06*g+.05*a-.16*f+.026*u,
                    -.12*c-.065*a-.14*g+.03*v,.12*d+.055*b-.2*h+.045*u],1)
    change[:,0]+=.025*(t.sin(H[:,-1]*.262)-t.sin(H[:,-2]*.262))
    args=[{k:q[:,sl] for k,q in dates.items()} for sl in (slice(None,-1),slice(-1,None))]
    rate=m.inference_edit(t.full((N,8),t.nan),x+1,x.bool()&False,*args,z,True)[1]
    loss=(rate-1-change).square().mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step%500==0: print(step,loss.item(),flush=True)
    if step==2400: opt.param_groups[0]['lr']=.001
np.savez('panel.npz',**{k:v.numpy() for k,v in m.state_dict().items() if not k.startswith('encoder.decoder.layers.')})
