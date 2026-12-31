import numpy as np
from pathlib import Path
from instrument import features, maps, volumes
from generator import REGIMES, generate_subject, recorder, vigilance
from scoring import POOLED_LIMITS, REGIME_LIMITS, score_subject

doc = Path('CONTRACT.md').read_text()
for k,lim in POOLED_LIMITS.items():
    line, = [l for l in doc.splitlines() if l.startswith('| '+k.capitalize()+' |')]
    assert list(map(float,line.split('|')[-3:-1])) == [lim,REGIME_LIMITS[k]]
print('Ten limits match')
rng = np.random.default_rng(41436)
for _ in range(500):
    gains = recorder(rng,48)
    assert .30 <= (gains<.8).mean() <= .70
    assert np.all((gains>=.956*.43)&(gains<=1.044))
    shift, delta = vigilance(rng,np.zeros((144,6,10)))
    assert np.max(abs(np.sign(delta).reshape(3,48).mean(1))) <= .21
    assert .44 <= abs(delta[0]) <= .54 and np.all(abs(delta)==abs(delta[0]))
    assert not shift[:,:,6:].any()
    assert np.all((shift[:,:,0]>0).sum(1)==3)
    for block in np.split(delta,3):
        stops = np.flatnonzero(np.diff(block))+1
        assert all(6<=w<=12 for w in np.diff(np.r_[0,stops]))
        assert len(block)-stops[-1]<=12
print('500 latent sequence checks passed')
for i,spec in enumerate(REGIMES):
    s = generate_subject(1890265+i,spec,i+3,.4,features,maps,volumes)
    inputs,truth=s['inputs'],s['truth']
    mask = inputs['mask']
    a,b,v = [truth[k+'_q'] for k in ('A','B','V')]
    np.testing.assert_allclose(np.einsum('nr,rzyx->nzyx',b,maps(inputs['atlas'],mask)),v,atol=1e-12)
    assert np.isfinite(inputs['power']).all((2,3)).sum(1).min()>=10
    assert np.max(abs(a))<=2 and np.max(abs(b))<=3.8
    assert not np.any(v[:,~mask])
    p,q = a*.92,b*.86 + rng.normal(0,.03,b.shape)
    w = volumes(q,truth['basis_f64'])
    errors = score_subject(p,a,q,b,w,v,mask)
    total = 0
    for x,y in zip(v,w):
        def windows(vol):
            return np.lib.stride_tricks.sliding_window_view(np.pad(vol,1),(3,3,3))[mask].reshape(-1,27)
        X,Y=windows(x),windows(y)
        u,z=X.mean(1),Y.mean(1)
        cov=((X-u[:,None])*(Y-z[:,None])).mean(1)
        sim=(2*u*z+.01)*(2*cov+.03)/((u*u+z*z+.01)*(X.var(1)+Y.var(1)+.03))
        total+=(1-sim).mean()
    cutoff=np.percentile(abs(b),90,method='linear')
    active=abs(b)>=cutoff
    rest=q[abs(b)<=.04]
    l1=lambda u: np.linalg.norm(u.ravel(),1)
    expected=[.08,np.linalg.norm((v-w)[:,mask])/np.linalg.norm(v[:,mask]),(total/len(v))**.5,
              l1((b-q)[active])/l1(b[active]),np.linalg.norm(rest)/np.sqrt(rest.size)]
    np.testing.assert_allclose(list(errors.values()),expected,rtol=1.e-12)
    print('Independent metric agreement',i+1,expected)
