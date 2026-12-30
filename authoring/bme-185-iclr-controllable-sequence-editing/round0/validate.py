from model import load_model
from inverse import rollout
from cohorts import cohort,REGIMES,losses,replay
import numpy as np
net=load_model()
r=np.random.default_rng(917)
b,(u,y,a,o)=cohort(net,r,REGIMES[5],3)
v=r.normal(size=u.shape)
p,J=rollout(net,b,u,True)
def assay(u):
    x=replay(net,b,u)
    return np.log((b['mix']@x)[np.arange(3)[:,None],np.arange(b['mix'].shape[1]),b['channel']])
fd=(assay(u+v*1e-6)-assay(u-v*1e-6))/2e-6
err=np.max(abs(fd-np.einsum('nmd,nd->nm',J,v.reshape(3,-1))))
print('maximum directional error',err)
assert err<1e-7
assert np.max(abs(rollout(net,b,u,False)-y))<1e-12
assert np.max(abs(rollout(net,b,u*b['keep'],False)-a))<1e-12
assert not np.any(losses((u,y,a,o),(u,y,a,o)))
for seed in [605973,int(open('/private/stress.seed').read())]:
    rng=np.random.default_rng(seed)
    truth=[cohort(net,rng,reg,96)[1] for reg in REGIMES]
    peak=max(np.max(abs(t[0])) for t in truth)
    ymin=min(np.min(t[1:3]) for t in truth)
    ymax=max(np.max(t[1:3]) for t in truth)
    assert peak<.55 and ymin>=.2 and ymax<=4
    print(seed, 'true peak edit and range of both trajectories',peak,ymin,ymax)
