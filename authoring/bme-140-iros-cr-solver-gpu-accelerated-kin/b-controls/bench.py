import sys, time, os, json
sys.path.insert(0,'/tests'); sys.path.insert(0,'/workspace')
import numpy as np, physics as ph, fixtures as fx
from multiprocessing import Pool
def one(i):
    from arm.traj_optimizer import TrajOptimizer
    c,_=fx.generate(i)
    for v in c.values(): v.flags.writeable=False
    t0=time.time(); u=TrajOptimizer(c).optimize_tip_traj_follow(); dt=time.time()-t0
    m,p=ph.score(c,u)
    return i,m,p,dt,u
if __name__=='__main__':
    ids=[int(x) for x in sys.argv[2].split(',')] if len(sys.argv)>2 else range(fx.COUNT)
    with Pool(int(os.environ.get('NP','6'))) as pool: res=pool.map(one,ids)
    pw=[]; out={}
    for i,m,p,dt,u in res:
        pw.append(p); f=ph.failures(m)
        print(f'{i:2d} {fx.FAMILIES[i//3][:12]:12s} t={dt:5.1f}s',' '.join(f'{k}={m[k]:.3f}' for k in m), f, flush=True)
        out[i]=dict(metrics=m,fail=f,sec=dt)
        np.save(f'/out/u{i:02d}.npy',u)
    v=np.mean(pw,0)**(1/ph.ORDERS)
    print('pooled',np.round(v,4),'limits',ph.POOL,'headroom%',np.round(100*(1-v/ph.POOL),1))
    json.dump(dict(cases=out,pooled=v.tolist()),open('/out/bench.json','w'),indent=1)
