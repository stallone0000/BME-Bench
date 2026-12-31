import numpy as np
from trainer import RppgEstimatorTrainer, propose, observations

rng = np.random.default_rng(84)
x = rng.normal(0, 0.2, (300, 10, 3))
x[:, :8, 1] += np.sin(np.arange(300)[:, None] * 0.25)
x -= x.mean(0)
model = RppgEstimatorTrainer()
memory = {}
for _ in range(2):
    evidence = observations(x.copy(), memory)
    w = np.asarray(propose(evidence, model.student.numpy().copy(),
                           model.teacher.numpy().copy(), memory), dtype=float)
    assert w.shape == (10, 3) and np.isfinite(w).all()
    assert np.linalg.norm(w) <= 2
    assert np.isfinite(model.continue_tta(x, w)).all()
print('Interface OK')
