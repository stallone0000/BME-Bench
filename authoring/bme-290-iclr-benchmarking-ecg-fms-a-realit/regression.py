"""Private tests for beat selection, sparse measurements and clipped windows."""
import sys
import numpy as np
sys.path[:0] = ['/workspace', '/tests']
from pipeline import restore, VectorTransform
from phantom import generate_record, sample_field

def inspect_fit(leads, field, triggers):
    values = {}
    def capture(frame, event, arg):
        if event == 'return' and frame.f_code is VectorTransform.estimate.__code__:
            for name in ('out','usable','observed'):
                values[name] = frame.f_locals[name]
    sys.setprofile(capture)
    try:
        result = restore(leads, field, triggers)
    finally:
        sys.setprofile(None)
    return values, result

field = sample_field(np.random.default_rng(674))
def waveform(r):
    lag = np.arange(1000)[:, None] - r
    return np.exp(-.5*(lag/1.5)**2).sum(1)[:,None] * [1., .4, .15] @ field.T

for edge in range(9):
    r = np.arange(edge, 990, 100)
    z = waveform(r)
    z[991+edge] = [1.2, -.7, .5] @ field.T
    z[505, 3] = np.nan
    flags, _ = inspect_fit(z, field, r)
    assert 0 not in flags['usable'] and not flags['out'][0]
print('Edge triggers 0..8 with opposite-end impulses excluded from classification')

r = np.arange(50, 1000, 100)
y = waveform(r)
for remaining in (0,1,2,6):
    for center in (450,441):
        z = y.copy()
        z[center-4:center+5, remaining:] = np.nan
        flags, (d,x) = inspect_fit(z, field, r)
        assert not flags['observed'][center] and 4 not in flags['usable']
        assert not flags['out'][4] and abs(x[450,0]-1) < .1
        print('Center', center, 'remaining leads', remaining, 'recovered peak', float(x[450,0]))
z = y.copy()
z[r] = np.nan
flags, _ = inspect_fit(z, field, r)
assert not len(flags['usable']) and not flags['out'].any()
z = y.copy()
z[450] *= -1
flags, _ = inspect_fit(z, field, r)
assert flags['out'][4]
for index, sample in [(10,255),(11,280)]:
    z, h, r, c, d, y = generate_record(index,0)
    b,x = restore(z,h,r)
    err = abs(x @ h.T - y)
    print('R%d[0]'%(index+1), 'sample', sample, 'observed', np.isfinite(z[sample]).sum(),
          'max lead error', err[sample].max(), 'gap MAE', err[np.isnan(z)].mean())
    assert err[np.isnan(z)].mean() < .025
    blackout = np.isfinite(z).sum(1) < 3
    points = np.flatnonzero(blackout)
    print('Blackout samples', points.tolist(), 'nearby triggers',
          r[np.min(abs(points[:,None]-r),axis=0) < 15].tolist(),
          'maximum blackout error', err[blackout].max())
    assert err[blackout].max() < .25
r = np.array([0, 999])
z = waveform(r)
z[100:115] = np.nan
restore(z, field, r)
print('Two partial boundary beats passed')
