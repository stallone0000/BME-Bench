import numpy as np
import sys, importlib.util
sys.path.insert(0,'/source')
import phantom_gen as new
from threadpoolctl import threadpool_limits
spec=importlib.util.spec_from_file_location("original","/check/prior_engine/phantom_gen.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
rng=np.random.default_rng(7851082)
checks=[c for _,c in new.generate_boundary_cases()]
for i in range(100):
    d=rng.integers(1,65)
    checks.append(dict(scans=rng.integers(-1,2,(2,8)),theta=rng.uniform(.001,.999,(d,2,7)),cal=rng.uniform(.001,.999,(d,2,8,2))))
with threadpool_limits(1):
    errors=np.array([[np.max(abs(x-y)) for x,y in zip(new.ref_assess(c),old.ref_assess(c))] for c in checks])
print(len(checks),'probability checks, max errors',errors.max(0))
assert errors.max()<1e-12
errors=[]
for spec in new.REGIME_SPECS:
    for idx in range(4):
        c,f=new.generate_regime_phantom(rng,spec,idx)
        post,m=new.ref_assess(c)
        _,fields,k,q=new.diag_feasible_summary(c['scans'],m,c['tau'])
        w=rng.uniform(0,.04,len(c['bath']))
        expected=new.eval_case_losses(c,m,k,fields[0],w,f)
        p=post.reshape(len(post),256).mean(0) @ new.JOINT_BITS
        norm=min(p@(1-new.JOINT_BITS[i]) for i in fields if i.bit_count()<=k)
        organ=(f*(c['organ']@w).max(0)).mean(1)/k
        shortfall=(1-(c['target']@w).reshape(3,8,3).min((0,2))).clip(0)
        residual=(post.reshape(len(post),256) @ (new.JOINT_BITS @ (shortfall**2))).mean()/max(1e-10,norm)
        direct=np.r_[organ,sum(c['bath']*w)/k,residual]
        errors.append(abs(direct-expected))
print(len(errors),'score checks, max errors',np.max(errors,0))
assert np.max(errors)<1e-10
