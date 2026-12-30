"""Independent read-back of the contract operators and hard-limit extrema."""
import sys
sys.path.extend(['/workspace','/tests'])
from regimes import generate_case, REGIME_SPECS
from wrist.resampling import cancel, contact_gain
import numpy as np
from scipy.signal import butter, sosfiltfilt
from wrist.pipeline import process, analyse, intensities


def cross_check(trace):
    z = sosfiltfilt(butter(4,[.8,20], btype='bandpass', fs=100, output='sos'),
                    trace, axis=0, padtype='odd',padlen=27)
    z[:200] = z[-200:] = 0
    mag = np.sqrt((z*z).sum(axis=1))
    hits = np.flatnonzero(mag>max(.1,mag.mean()+mag.std()))
    groups = np.split(hits,np.flatnonzero(np.diff(hits)>100)+1)
    spans = [(g[0],g[-1]+1) for g in groups if len(g) and 50<=g[-1]+1-g[0]<=5000]
    signal, mask, bouts = analyse(trace)
    assert spans==bouts and sum(j-i for i,j in spans)==mask.sum()
    np.testing.assert_allclose(z,signal,atol=1e-13)
    np.testing.assert_allclose(intensities(signal,bouts),
                               [np.sqrt(np.mean(mag[i:j]**2)) for i,j in spans],atol=1e-13)
    return len(spans)



# A broadband input with a strong low-frequency component and a pure
# 150 ms delay exercises both the usable passband and the last tap.
rng = np.random.default_rng(93071)
t = np.arange(60001) / 100.
bed = sosfiltfilt(butter(4, [.85, 19.5], fs=100, btype='bandpass', output='sos'),
                  rng.normal(size=len(t))) * .13 + .1*np.sin(2*np.pi*1.05*t)
v = np.pad(bed[:-15], (15, 0))[:,None] * np.array([.5, -.4, .25])
x = np.broadcast_to([0., 0., 1.], v.shape)
err = 1000*np.mean(np.linalg.norm(cancel(x + v, bed) - x, axis=1))
print('lag15_low_band_mg',err)
assert err < 1.
np.testing.assert_array_equal(cancel(x, np.zeros_like(bed)), x)

# Linear contact at two extremes with a completely masked 50 s interval.
# The local centroid and the interpolation should recover its slope exactly.
trust = np.ones(len(t))
trust[10000:15000] = 0
trust[45000:50000] = 0
gain = .15 + 2.2*t/t[-1]
y = gain[:,None]*v
y[trust == 0] += rng.normal(size=(10000,3))
fit = contact_gain(v, y, trust, np.ones(len(t)))
err = np.max(np.abs(fit[trust == 0] - gain[trust == 0]))
print('masked_gain_max_abs_error',err)
assert err < 1e-7
np.testing.assert_array_equal(contact_gain(v,y,trust*0,gain),gain)

for i in range(len(REGIME_SPECS)):
    for j in range(2):
        case = generate_case(i,j)
        c,y = process(*(case[k] for k in ('epochs','time','xyz','temp','bed')))
        print('bouts', i, j, cross_check(case['X']), cross_check(y), flush=True)
