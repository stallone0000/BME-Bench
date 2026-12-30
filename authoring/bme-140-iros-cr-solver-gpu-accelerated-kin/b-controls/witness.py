import sys; sys.path.insert(0,'/tests')
import numpy as np, physics as ph, fixtures as fx
np.set_printoptions(precision=3,suppress=True,linewidth=200)
pw=[];
for i in range(fx.COUNT):
    c,u=fx.generate(i)
    m,p=ph.score(c,u); pw.append(p)
    print(i,fx.FAMILIES[i//3][:10],c['radii'].size,' '.join(f'{k}={m[k]:.3f}' for k in m), ph.failures(m))
v=np.mean(pw,0)**(1/ph.ORDERS); print('pooled',v, 'limits',ph.POOL, 'headroom%',100*(1-v/ph.POOL))
