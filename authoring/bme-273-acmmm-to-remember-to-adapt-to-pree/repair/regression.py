"""Private checks for camera assignment, edge coverage and actual engine updates."""
import json
import numpy as np
import torch
from phantom import generate_suite
from trainer import propose, observations, RppgEstimatorTrainer

torch.set_num_threads(1)
from trainer import _pulse_bin
from utils.util import _noise_variance
from scipy.fft import dct

# Exercise the installed peak search with both boundary bins, leakage and
# distractors far enough away to have no overlapping smoothing support.
for k in range(13, 55):
    trace = np.zeros(300)
    trace[k] = 1
    trace[[8, 59]] = 2
    assert _pulse_bin(trace) == k
for bpm in (40, 41, 44, 47, 157, 159, 160):
    for phase in np.arange(8) * np.pi / 4:
        signal = np.cos(2*np.pi*bpm*np.arange(300)/1800 + phase)
        assert abs(3*_pulse_bin(dct(signal, norm='ortho')) - bpm) <= 3

# Controlled covariance with exact population noise. Both systems have
# identical noise fingerprints and orthogonal five-dimensional signals.
rng = np.random.default_rng(423)
directions = np.linalg.qr(rng.normal(size=(30, 10)))[0]
white = rng.normal(size=(300, 30))
white = np.sqrt(300) * np.linalg.qr(white - white.mean(0))[0]
memory = {}
for sid, active in [(0, 5), (1, 5), (0, 1), (1, 2)]:
    basis = directions[:, sid*5:sid*5 + active]
    cov = .25*np.eye(30) + 8*basis@basis.T
    np.testing.assert_allclose(_noise_variance(cov), .25, atol=1e-9)
    video = (white @ np.linalg.cholesky(cov).T).reshape(300,10,3)
    spectra, _, _ = observations(video, memory)
    assert spectra is memory["bank"][sid]["spectra"]
assert len(memory["bank"]) == 2

summary = {}
for spec, streams in generate_suite():
    gains, norms, changed = [], [], 0
    for pairs in streams:
        engine = RppgEstimatorTrainer()
        memory = {}
        seen = set()
        for sid, pair in zip(spec['schedule'], pairs, strict=True):
            x = pair['X_cal']
            seen.add(sid)
            evidence = observations(x, memory)
            assert len(memory['bank']) == len(seen)
            assert evidence[0] is memory['bank'][sid]['spectra']
            st, te = engine.student.numpy().astype(float), engine.teacher.numpy().astype(float)
            v = propose(evidence, st, te, memory)
            norms.append(float(np.linalg.norm(v)))
            y = engine.continue_tta(x, v)
            changed += int(not np.array_equal(engine.student.numpy(), .8*st.astype('f')))
            gains.append(float(pair['a'] @ y.ravel()))
    assert len(gains) == 192 and .2 <= min(gains) <= max(gains) <= 1.8
    assert max(norms) <= 2 and changed > 0
    summary[spec['id']] = dict(pairs=len(gains), gain_min=min(gains), gain_max=max(gains),
                               max_norm=max(norms), updates=changed)
print(json.dumps(summary, indent=2))
