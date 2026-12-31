"""Private checks for camera assignment, edge coverage and actual engine updates."""
import json
import numpy as np
import torch
from phantom import generate_suite
from trainer import propose, observations, RppgEstimatorTrainer

torch.set_num_threads(1)
# Exercise peak selection in the installed hook, with a pure DCT basis trace.
from unittest.mock import patch
original = np.argmax
for k in (13, 14, 15, 53, 54):
    x = np.zeros((300,10,3))
    x[:, :8, 1] = np.cos(np.pi*k*(np.arange(300)+.5)/300)[:,None]
    evidence = observations(x, {})
    with patch.object(np, 'argmax', wraps=original) as argmax:
        propose(evidence, np.zeros((10,3)), np.zeros((10,3)), {})
    energy = argmax.call_args.args[0]
    assert energy.shape == (42,) and original(energy) == k-13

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
