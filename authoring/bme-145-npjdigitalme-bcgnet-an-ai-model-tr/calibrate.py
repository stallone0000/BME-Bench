from phantom import physiology
import torch as th, numpy as np
from model import Monitor, RATES
th.set_num_threads(2)
th.manual_seed(517)
rng=np.random.default_rng(670901)
m=Monitor()
data=[physiology(rng,i%12,100)[:2] for i in range(192)]
signals={name:th.tensor(np.stack([item[0][name] for item in data]),dtype=th.float) for name in RATES}
targets=th.tensor(np.stack([item[1] for item in data]),dtype=th.float)
for first, steps in [(True,320),(False,220)]:
    opt=th.optim.Adam(m.parameters(),lr=.003 if first else .001)
    for n in range(steps):
        if n==steps-60: opt.param_groups[0]['lr']*=.35
        idx=th.randint(168,(12,))
        y=targets[idx]
        inputs={k:x[idx] for k,x in signals.items()}
        inputs['heartbeat']+=th.randn_like(inputs['heartbeat'])*.9
        inputs['breath']+=th.randn_like(inputs['breath'])*.08
        p=m(transferred_only=first,**inputs)
        error=(p-y).abs()
        loss=(-error.square()*th.log(1-error+1e-6)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if n%40==0 or n==steps-1:
            with th.no_grad():
                m.eval()
                val=m(transferred_only=first,**{k:x[168:] for k,x in signals.items()})
                print(first,n,loss.item(),((val>.5)!=targets[168:]).float().mean().item(),flush=True)
                m.train()
    np.savez('/private/calibration.npz', **{k:v.detach().numpy() for k,v in m.state_dict().items()})
