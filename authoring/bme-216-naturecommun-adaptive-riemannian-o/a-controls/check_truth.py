import sys
sys.path[:0]=['/tests','/workspace']
import torch
import hidden_grader as m
from sensor import rectify_scan
dev=torch.device('cuda:0')
lo,hi=1.,1.
gmin,gmax=1.,0.
for cfg in m.build_pair_configs():
    pair,tracks,t,b,labels=m.generate_pair_data(cfg,dev)
    assert tracks.shape==(2,len(t)*16,6)
    assert all(torch.isfinite(x).all() for x in (pair,t,tracks,b))
    assert torch.linalg.det(m.physical_jacobian_f64(t,cfg.spacing)).amin()>0
    assert b[:,:,0].abs().amax()<=3 and b[:,:,1:].abs().amax()<=1.85
    assert m.max_outer_face_abs(t)==0
    ok,mn,mx=m.check_discrete_volume_ratios(t)
    assert ok
    lo,hi=min(lo,mn),max(hi,mx)
    frac=labels.float().mean().item()
    gmin,gmax=min(gmin,frac),max(gmax,frac)
    assert frac>.5
    if cfg.pair_id%24==0:
        out=rectify_scan(pair,b.float())
        ref=m.ref_rectify_scan(pair,b.float())
        torch.testing.assert_close(out,ref,atol=1e-5,rtol=1e-5)
print('Truth and reference checks passed, corner extrema',lo,hi,'genuine fractions',gmin,gmax)
