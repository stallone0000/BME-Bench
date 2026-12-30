import sys
sys.path[:0]=['/workspace','/tests']
import numpy as np
from engine import schedule, reverse
from model import PCAEmbedder
from regimes import sample_record,build_regime_spec
from audit import reference, calibration

proc = schedule()
codec = PCAEmbedder(200,512,20)
rng = np.random.default_rng(3421451)
for r,t,p in [(1,605,2),(3,770,4),(7,999,7),(5,542,6),(10,423,7)]:
    spec,_ = build_regime_spec(rng,r,p)
    if p>2:
        calibration(spec,rng)
    else:
        spec['masks'] &= rng.random(spec['masks'].shape)<.01
    y,x,_ = sample_record(rng,spec,proc,t,p)
    ref = reference(spec,y,x,proc.alphas_cumprod[t])
    eps,(S,L,H) = proc.condition(spec,codec.encode_views(spec,y),x,t)
    m = reverse(proc,x,t,eps).reshape(p,160)@spec['B'].reshape(160,12)
    errors = [float(abs(z-u).max()) for z,u in zip((m,S,L,H),ref)]
    print(p,t,errors)
    assert max(errors)<1e-6
    import clocks
    other = clocks.reference(spec,y,x,proc.alphas_cumprod[t])
    diff = [float(abs(z-u).max()) for z,u in zip(other,ref)]
    print('graph vs dense',diff,flush=True)
    assert max(diff)<1e-6
for r in range(4):
    from regimes import scored
    spec,t=scored(rng,r,11)
    y,x,_=sample_record(rng,spec,proc,t)
    ref=clocks.reference(spec,y,x,proc.alphas_cumprod[t])
    eps,(S,L,H)=proc.condition(spec,codec.encode_views(spec,y),x,t)
    m=reverse(proc,x,t,eps).reshape(30,160)@spec['B'].reshape(160,12)
    errors=[float(abs(z-u).max()) for z,u in zip((m,S,L,H),ref)]
    print('full',r,errors,flush=True)
    assert max(errors)<2e-5
