import numpy as np
from pathlib import Path
from instrument import features, maps, volumes
from workloads import generate_subject, POOLED_LIMITS, REGIME_LIMITS
from metrics import score_subject

doc = Path('CONTRACT.md').read_text()
for k,lim in POOLED_LIMITS.items():
    line, = [l for l in doc.splitlines() if l.startswith('| '+k.capitalize()+' |')]
    assert list(map(float,line.split('|')[-3:-1])) == [lim,REGIME_LIMITS[k]]
print('Ten limits match')
for i in range(6):
    s = generate_subject(i,121,features,maps,volumes,seed_tag=79620934)
    m = s['M']
    mask = s['mask']
    a,b,v = [s[k][m:] for k in ('A_true','B_true','V_true')]
    np.testing.assert_array_equal(volumes(b,s['basis']),v)
    assert np.isfinite(s['power']).all((2,3)).sum(1).min()>=10
    assert np.max(abs(a))<=2 and np.max(abs(b))<=3.8
    assert not np.any(v[:,~mask])
    p,q,w = a*.92,b*.86,v*.86
    errors = score_subject(np.concatenate([np.zeros_like(a[:m]),p]),q,w,s)
    total = 0
    for x,y in zip(v,w):
        def windows(vol):
            return np.lib.stride_tricks.sliding_window_view(np.pad(vol,1),(3,3,3))[mask].reshape(-1,27)
        X,Y=windows(x),windows(y)
        u,z=X.mean(1),Y.mean(1)
        cov=((X-u[:,None])*(Y-z[:,None])).mean(1)
        sim=(2*u*z+.01)*(2*cov+.03)/((u*u+z*z+.01)*(X.var(1)+Y.var(1)+.03))
        total+=(1-sim).mean()
    rms=lambda x:float(np.mean(x**2)**.5)
    cutoff=np.sort(abs(b).ravel())[517:519].mean()
    expected=[.08,.14,(total/len(v))**.5,rms(.14*b[abs(b)>=cutoff]),rms(q[abs(b)<=.04])]
    np.testing.assert_allclose(list(errors.values()),expected,rtol=1.e-12)
    print('Independent metric agreement',i+1,expected)
