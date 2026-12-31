"""Cross-check test metrics, window edges, weak and voltage boundaries in Docker."""
from pathlib import Path
import numpy as np
from phantom_suite import compute_metrics
from run_verifier import REGIME_CEILINGS, MEAN_CEILINGS, MAX_WALL_SEC, validate_output
from scipy.ndimage import uniform_filter1d

def measure(x):
    return np.linalg.norm(x.ravel())

y=np.zeros((4,2,1000))
y[1,0,0]=-52
y[2,1,-1]=np.nextafter(52.,np.inf)
y[3,0,375:390]=np.linspace(-29,11,15)
y[3,1,391:410]=np.linspace(15,-17,19)
w=[1,3]
for p in (y,0*y,-y,2*y,np.random.default_rng(606).normal(size=y.shape)):
    actual=compute_metrics(p,y)
    assert actual['n_weak_epochs']==2 and actual['n_inactive_epochs']==1
    kept=np.sign(y)*np.clip(np.sign(y)*p,0,np.abs(y))
    err=p-y
    low=lambda x:uniform_filter1d(x,21,axis=-1,mode='constant')
    expect=[measure(kept-y)/measure(y),measure(p-kept)/measure(y),
            measure(np.diff(err))/measure(np.diff(y)),measure(low(err))/measure(low(y)),
            measure(err[w])/measure(y[w]),measure((kept-y)[w])/measure(y[w])]
    np.testing.assert_allclose([actual[k] for k in MEAN_CEILINGS],expect,atol=1e-12)
p=np.zeros((1,2,1000))
p[0,1,:2]=[130.,65.]
assert validate_output(p,1)[0]
p[0,1,0]=np.nextafter(130.,np.inf)
assert not validate_output(p,1)[0]
p[0,1,:2]=[130.,64.999]
assert not validate_output(p,1)[0]
p[0,1,0]=np.nan
assert not validate_output(p,1)[0]
assert not validate_output(y.astype('i'),4)[0]
lines=[line.split('|') for line in Path('CONTRACT.md').read_text().splitlines() if line.startswith('| ') and 'N(' in line]
assert [float(line[3]) for line in lines]==list(MEAN_CEILINGS.values())
assert [float(line[4]) for line in lines]==list(REGIME_CEILINGS.values())
assert MAX_WALL_SEC==1170 and '1185s' in Path('/tests/test.sh').read_text()
print('PASS: full precision six-axis parity, epoch edges, weak selection, output limits, public thresholds and watchdog')
