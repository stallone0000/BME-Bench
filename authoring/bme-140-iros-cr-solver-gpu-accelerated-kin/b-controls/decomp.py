import sys; sys.path.insert(0,'/tests')
import numpy as np, physics as ph, fixtures as fx
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for kn in [dict(hf_amp=0,rot_amp=0),dict()]:
    rows=[]
    for i in range(fx.COUNT):
        c,u=fx.generate(i,**kn); m,p=ph.score(c,u); rows.append([m['P'],m['R'],m['V'],m['A'],m['J']])
        if kn:
            q,T,X,*_=ph.arrays(c,u); i0,j0=np.triu_indices(37,12)
            far=(ph.swept(X[:,:,i0]-X[:,:,j0])-7).min()
            print(i, 'far-self', round(far,3), 'speed', round(m['speed'],2),'acc',round(m['accel'],2),'bend',round(m['realized'],3))
    print(kn, np.array(rows).max(0), (np.mean(np.array(rows)**ph.ORDERS,0))**(1/ph.ORDERS))
