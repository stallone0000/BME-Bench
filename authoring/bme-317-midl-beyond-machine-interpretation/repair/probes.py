"""Additional private regression cases. Run after installing the oracle."""
from itertools import combinations, product
import numpy as np
from ecg_data import L, limb_calibration
from ecg_loss import encode
from stream import process
from b_phantom import generate_boundary_probe
from b_grade import check_physical_invariants

# Both polarities, including the former ill-conditioned denominator.
beats = np.zeros((2, 10, 12, 156))
beats[0, :, 6:8, 60:80] = 5.
beats[0, :, 10:, 60:80] = -5.
beats[1] = -beats[0]
angle, cond = encode(beats)
assert np.isfinite(angle).all() and np.max(np.abs(angle)) <= 10
assert np.max(np.abs(cond)) == 2.
np.testing.assert_allclose(cond[0, :20], -cond[1, :20])
print('Opposite terminal forces, peak descriptor', abs(cond).max())

# Full-rank two-axis trace, no gain priors on sign or location.
t = np.arange(156)
base = L @ np.array([np.cos(t*.4), np.sin(t*.24)])
errors = []
for n in range(3):
    for pair in combinations(range(6), n):
        for g in product([.5, 2.], repeat=n):
            gains = np.ones(6)
            gains[list(pair)] = g
            h = limb_calibration(base * gains[:, None])
            errors.append(abs(h * gains - 1.).max())
assert max(errors) < .005
print('Gain hypotheses tested', len(errors), 'maximum residual gain error', max(errors))

# Saturate both limb and chest channels after real preprocessing.
raw, marks, _ = generate_boundary_probe()
out = process(10*raw, marks)
ok, info = check_physical_invariants(*out)
assert ok and info['max_abs_beat'] == 5.
assert np.max(abs(out[0][:,:,:6])) > 4.999
print('Saturation', info)
