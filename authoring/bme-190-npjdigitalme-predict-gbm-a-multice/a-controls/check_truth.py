"""Verify public geometry requirements on the generator's own deformation."""
import sys
sys.path.insert(0,'/tests')
from b_phantom_gen import REGIMES,generate_phantom_case
from b_metrics import jacobian_det,oriented_cells,round_trip_rms
import numpy as np
for seed in [7319462,912873641]:
    stats = []
    for r,spec in enumerate(REGIMES):
        for i in range(40):
            c=generate_phantom_case(spec,i,seed+r*1009+i*97)
            f,g,h=c['f_star'],c['g_star'],c['spacing']
            assert oriented_cells(f,h) and oriented_cells(g,h)
            j=np.stack([jacobian_det(x,h) for x in (f,g)])
            rt=round_trip_rms(f,g,h,c['brain'],c['post'][0]>0)
            assert np.isin(c['follow'],[1,3]).any() and (c['follow']==3).any()
            stats.append((j.min(),j.max(),rt))
    v=np.array(stats)
    print(seed,len(v),v[:,0].min(),v[:,1].max(),v[:,2].max(),flush=True)
    assert v[:,0].min()>=.45 and v[:,1].max()<=2.25 and v[:,2].max()<=.045
