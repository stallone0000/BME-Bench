"""Additional physical invariants. Run inside the solved image."""
from pathlib import Path
import sys
sys.path[:0] = ['/workspace','/tests']
import engine
from fixtures import generate_hidden_records
from models import Denoiser
import numpy as np

rows = generate_hidden_records(Path('/tests/data'))
for i in (0, 80, 94, 103, 112):
    rec = rows[i]
    A,y,ref,pts = (rec[k] for k in ('A','y','reference','points'))
    model = Denoiser()
    assert (model.restore(np.zeros_like(ref), 0., 11., A, ref, pts) == 0).all()
    corrected = engine.condition(A,y,ref,pts)
    assert np.max(abs(corrected.mean(axis=0))) < 1.e-12
    assert not np.any(corrected[:, :6]) and not np.any(corrected[:, -6:])
    offset = 7.*np.cos(.2*np.arange(y.shape[1]))
    shifted = engine.condition(A,y+offset,ref,pts)
    np.testing.assert_allclose(shifted,corrected,atol=1e-10,rtol=0)
    U,s,V=np.linalg.svd(A,full_matrices=False)
    denom=s*s+2.e-6
    f=(s/denom)*(1+2.e-6/denom)
    obs=U.T@corrected
    h=V.T@(f[:,None]*obs)
    keep=s>1.e-3*s[0]
    np.testing.assert_allclose((V[keep]@h)/f[keep,None],obs[keep],atol=1e-10,rtol=0)
    print(rec['record_id'], 'relative conditioned error',np.linalg.norm(corrected-rec['Y'])/np.linalg.norm(rec['Y']), 'common-mode residual',abs(shifted-corrected).max())
