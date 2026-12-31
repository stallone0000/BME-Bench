import sys
sys.path.insert(0, '/tests')
import torch
import verify_bme216 as m
dev=torch.device('cuda:0')
lo,hi=1.,1.
for spec in m.REGIME_SPECS:
    r=m.REGIME_SPECS.index(spec)
    for p in range(12):
        pair,t,spacing,tracks,b=m.generate_pair(spec,p,4216000+r*100+p,r,dev)
        assert tracks.shape==(2,len(t)*16,6)
        assert all(torch.isfinite(x).all() for x in (pair,t,tracks,b))
        assert torch.linalg.det(m.physical_jacobian_f64(t,spacing)).amin()>0
        assert b.abs().amax()<=3 and m._max_face_abs_f32(t)==0
        mn,mx=m.cell_volume_ratios_minmax(t)
        assert mn>.05 and mx<6
        lo,hi=min(lo,mn),max(hi,mx)
    print(spec.name,lo,hi,flush=True)
