import sys; sys.path.insert(0,'/tests')
import numpy as np, physics as ph, fixtures as fx
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for sp in [0,.3,.6]:
    rows=[]
    for i in range(fx.COUNT):
        c,u=fx.generate(i,du_amp=0,hf_amp=0,rot_amp=0,spread=sp); m,p=ph.score(c,u); rows.append([m['P'],m['R']])
    print(sp, np.array(rows).T)
