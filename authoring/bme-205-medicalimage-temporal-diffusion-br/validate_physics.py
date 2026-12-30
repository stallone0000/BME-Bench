"""Compare the independent phantom renderer, protected code and inverse model."""

import sys
import numpy as np

sys.path[:0] = ["/tests", "/workspace"]
import synth_regimes as generator
import inference

for seed in (0, 5000000):
    errors = np.zeros(4)
    count = 0
    for regime in range(12):
        for study in range(5):
            case, truth = generator.generate_study(regime, study + seed)
            q, warp, shift = (truth[name] for name in ("q", "warp", "shift"))
            assert np.max(abs(warp)) <= 5 and np.max(abs(shift)) <= 6
            assert (np.diff(case["time"]) > 0).all() and (case["tree"][:, 3] > 0).all()
            assert np.min(q[:15]) >= 0.4 and np.max(q[:15]) <= 2
            assert -0.03 <= q[15] <= 0.23 and 0.055 <= q[16] <= 0.21 and 5 <= q[17] <= 16
            b, v, u = inference.render(case, q, warp, shift)
            assert 20 < v.max() <= 255 and 0 <= u.min() <= u.max() <= 1 + 1e-10
            model = inference.flow.fit(case)
            model.p = np.r_[1 / q[:-3], q[-3:]]
            observed = (b, v, u, model.signal() / q[-1])
            errors = np.maximum(
                errors,
                [np.max(abs(arr - truth[name])) for arr, name in zip(observed, ("B", "V", "U", "U"))],
            )
            count += 1
    print(seed, count, "max absolute errors B V U inverse-U", errors)
    assert count == 60 and errors.max() < 1.0e-9

# Quantify the phase model independently of the unknown scanner reference.
phase = np.linspace(-1.1, 2.4, 24)
angles = np.column_stack((phase, 2 * phase))
signal = np.column_stack((0.8 + np.cos(phase), -0.44 + 0.2 * np.sin(phase) + np.cos(2 * phase)))
pred = inference.harmonic(angles, signal, np.ones(len(phase)), 0.075)
print("DC and two harmonics, max absolute error", np.max(abs(signal - pred)))
assert np.max(abs(signal - pred)) < 1.0e-12

# Check frame deviations after projection off the fitted phase subspace.
rng = np.random.default_rng(36091)
warp = truth["warp"].copy()
r = case["phase"][:, 0]
X = np.column_stack((np.ones(len(r)), np.cos(r), np.sin(r), np.cos(2 * r), np.sin(2 * r)))
Q = np.linalg.qr(X)[0]
outside = np.eye(len(r)) - Q @ Q.T
flat = warp.reshape(len(r), -1)
jitter = outside @ flat
target = flat - jitter + 0.06 * jitter / jitter.std()
case["cine"] = inference.render(case, q, target.reshape(warp.shape), shift)[0] + rng.normal(
    size=b.shape
) * float(case["sigma"])
estimate = np.zeros_like(warp)
inference.register(case, estimate)
inference.register(case, estimate, np.zeros_like(b), final=True)
observed = outside @ estimate.reshape(len(r), -1)
expected = outside @ target
gain = np.sum(observed * expected) / np.sum(expected**2)
print("0.06 px off-phase jitter recovery slope", gain)
assert 0.85 < gain < 1.15
