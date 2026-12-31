"""Private generator audit. Instrument latent variables in a separate process only."""
from pathlib import Path
import numpy as np
src = Path('/tests/hidden_phantoms.py').read_text()
src = src.replace('    log_y = log_y + sweep_off[:, None, :]', '''    clean = log_y.copy()
    interference = np.zeros_like(log_y)
    log_y = log_y + sweep_off[:, None, :]''')
src = src.replace('        log_y[e] += cfg["artifact"] * load[:, None] * z', '''        interference[e] = cfg["artifact"] * load[:, None] * z
        log_y[e] += interference[e]''')
src = src.replace('    measured[miss_mask] = np.nan','''    measured[miss_mask] = np.nan
    original = measured.copy()
    identity = np.tile(np.arange(F)[None,:,None], (E,1,M))''')
src = src.replace('measured[e, group, sl] = measured[e, rng.permutation(group), sl]', '''order_now = rng.permutation(group)
                    measured[e, group, sl] = measured[e, order_now, sl]
                    identity[e,group,sl] = order_now[:,None]''')
src = src.replace('    return study, truth','    return study, truth, locals()')
env = {}
exec(src,env)
print("regime switched_fraction artifact_rms monitor_sd unavailable_fraction")
for i,cfg in enumerate(env['REGIMES']):
    s,t,d=env['generate_preparation'](i,0)
    link=d['identity']
    assert np.all(np.sort(link,axis=1)==np.arange(72)[None,:,None])
    assert np.all(s['pool'][link]==s['pool'][None,:,None])
    assert np.all(link[:,:,:24]==np.arange(72)[None,:,None])
    assert np.all(np.diff(link.reshape(3,72,4,24),axis=3)==0)
    np.testing.assert_equal(np.take_along_axis(d['original'],link,axis=1), s['measured'])
    for p in (s["pattern"],t['pattern_test']):
        np.testing.assert_allclose(p.sum(2),0.,atol=1e-14)
        np.testing.assert_allclose(np.maximum(p,0).sum(2),1.)
    z=d["interference"]
    for axis in [1,2]:
        np.testing.assert_allclose(z.sum(axis),0.,atol=1e-12)
    assert np.all(np.linalg.matrix_rank(z)==1)
    off = d["sweep_off"]
    np.testing.assert_allclose(off.sum(1),0.,atol=1e-12)
    eps=d['log_y']-off[:,None]-z-d['clean']
    np.testing.assert_allclose(eps[~d['out_mask']].std(),cfg['noise_sigma'],rtol=.05)
    ratio=s["monitor"]-(off[:,1::2]-off[:,::2])
    sd=np.nanstd(ratio[~d['fault']])
    assert .006<sd<.018
    print(cfg['name'],*(round(v,4) for v in ((link!=np.arange(72)[None,:,None]).mean(),z.std(),sd,np.isnan(s["measured"]).mean())))
