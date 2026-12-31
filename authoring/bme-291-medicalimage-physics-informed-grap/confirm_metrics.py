"""Cross-check the six errors on two physically valid fields per group."""
import sys
import numpy as np
from pathlib import Path
from types import SimpleNamespace
T=Path(__file__).resolve().parents[2]/'tasks'/Path(__file__).resolve().parent.name
sys.path[:0]=[str(T/'environment'),str(T/'tests')]
import run_verifier as grader
from main import diagnostics
max_diff=0.
for cfg in grader.REGIMES.values():
    payload,v=grader.generate_case(np.random.default_rng([cfg['seed'],573]),cfg)
    d=SimpleNamespace(**payload)
    k=d.section
    r=d.radius[k]
    bulk=d.flux/(np.pi*r*r)
    c,m,t=diagnostics(d,v)
    for scale in (0.,.024):
        # Remove or add a small in-plane registration angle.
        a=np.cos(scale)
        b=np.sin(scale)
        u=(v@d.axes)@np.array([[a,-b,0],[b,a,0],[0,0,1.]])@d.axes.T
        # Move axial flow between points in the same section at equal area.
        uz=v@d.axes[:,2]
        u+=scale*(bulk-uz)[:,None]*d.axes[:,2]*(~d.wall)[:,None]
        C,M,Tau=diagnostics(d,u)
        got,errs=grader.validate_case_output(payload,v,dict(ok=True,u=u,C=C,M=M,T=Tau))
        assert not errs,errs
        uv=(v@d.axes)
        ref=uv[:,2]
        core=np.concatenate([sorted(np.flatnonzero((k==i)&~d.wall),key=lambda j:-ref[j])[:6] for i in range(len(d.z))])
        G=~d.wall & ~np.isfinite(d.measure).any(axis=(1,2))
        diff=(u@d.axes-uv)/bulk[:,None]
        t_err=np.linalg.norm((Tau-t)*(r[d.wall]/(.004*bulk[d.wall]))[:,None],axis=1)
        expected=[np.linalg.norm(diff[core,2])/np.sqrt(len(core)),
                  np.linalg.norm(diff[:,:2]-d.slope*diff[:,2:])/np.sqrt(len(u)),
                  t_err.mean(),np.abs((C-c)*r/bulk).mean(),
                  np.linalg.norm((M-m)*(r/(1060*bulk**2))[:,None],axis=1).mean(),
                  np.linalg.norm(diff[G])/np.sqrt(G.sum())]
        np.testing.assert_allclose(got,expected,atol=1.e-12,rtol=1.e-12)
        max_diff=max(max_diff,abs(got-expected).max())
print('12 comparisons on physically admissible fields. Maximum absolute difference',max_diff)
