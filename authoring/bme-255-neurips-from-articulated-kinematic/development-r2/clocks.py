import action_utils as a, suite_gen as g, ref_ops, numpy as np
from threadpoolctl import threadpool_limits
ctx=threadpool_limits(limits=1)
import inspect
oldsrc=inspect.getsource(a.sync_wrist).split('    # A delayed')[0].replace('def sync_wrist','def old')+'    return np.sum(mask*np.log1p(loss),axis=(1,2)).argmin()'
exec(oldsrc,a.__dict__)
new=a.sync_wrist
for seed in (173853389,152558747698720,341871):
    g.MASTER_SEED=seed
    for reg in (2,3,1,0):
        errors=[]
        delta=np.zeros(5)
        for i in range(144):
            c=g.generate_scored_clip(reg,i)
            clean,_=a.clean_bus(c['enc'])
            args=c['pixels'],clean,c['f'],c['baseline']
            lag=new(*args)
            if lag!=3+c['meta']['Lw']:
                errors.append((i,int(lag)-3-c['meta']['Lw']))
            if lag!=a.old(*args):
                for sign,func in ((-1,a.old),(1,new)):
                    a.sync_wrist=func
                    x=a.reconstruct(c['pixels'],c['enc'],c['f'],c['baseline'],c['sigma'])
                    delta+=sign*ref_ops.score_clip(c['Q'],x,c['f'])/144
        print(seed,reg,errors,delta.round(8).tolist(),flush=True)
