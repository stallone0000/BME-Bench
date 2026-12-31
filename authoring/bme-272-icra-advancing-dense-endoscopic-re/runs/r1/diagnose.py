import numpy as np,sys
import tracking as tr, mapping as mp
from renderer import lift
from synth_endoscope import generate_burst, REGIMES
from threadpoolctl import threadpool_limits
np.set_printoptions(precision=3,suppress=True)
threadpool_limits(1)
for j in range(int(sys.argv[1])):
 b=generate_burst(REGIMES[j%12],54327+j)
 K=b['K']
 arr=tuple(np.stack(a) for a in zip(*(lift(d,c,K) for d,c in zip(b['depth_obs'],b['rgb_obs']))))
 prior=b['prior']
 P,(frames,_) = tr.track(*arr,K,prior)
 z=frames[0]['guide']
 for sigma,steps in [(.38,3),(0.,3),(0.,2),(0.,4),(0.,4)]:
    z,c=mp.combine(frames,P,K,z)
    print(j,'z',np.std(z[6:-6,6:-6]-b['depth_gt'][6:-6,6:-6]), 'trans',np.linalg.norm(P[1:,:3,3]-b['poses_gt'][1:,:3,3],axis=1))
    model=tr.reference(z,c,K,sigma)
    for i in range(1,7):
        tr.fit(frames[i],P[i],prior[i],K,model,sigma,steps,False)
 print('diff',P[1:,:3,3]-b['poses_gt'][1:,:3,3], 'scan',np.stack([f['params'][:6] for f in frames[1:]])-b['scan_gt'][1:].reshape(6,6))
 model=tr.reference(b['depth_gt'],b['rgb_gt'],K,0)
 for i in range(1,7):
    tr.fit(frames[i],P[i],prior[i],K,model,0,6,False)
 print('perfect model',np.linalg.norm(P[1:,:3,3]-b['poses_gt'][1:,:3,3],axis=1))
