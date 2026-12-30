import numpy as np
import torch
from src.panel import Camera, Panel
from src.review import review, run_shift

torch.manual_seed(7)


def camera():
    return Camera(torch.randn(8, 3 * 12 * 12) / 30, torch.randn(8) / 10)


panel = Panel(camera(), camera())
x = torch.rand(24, 3, 12, 12, dtype=torch.float64)
t = torch.zeros(24, 27, dtype=torch.float64)
t[:, 0] = 0.43
t[:, 1] = 1.0
with torch.no_grad():
    v = panel.predict(x[:12], t[:12]).numpy()

# 1. Lesion uncertainty review interface check
out = review(
    panel,
    v,
    np.arange(12) % 6,
    x[12:],
    t[12:],
    np.arange(144).reshape(12, 12) % 6,
    np.ones(12) / 12,
    6,
    torch.full((3, 12, 12), 0.1, dtype=torch.float64),
    t[0].clone(),
    0.25,
)
for a, shape in zip(out, ((5,), (12, 6), (12, 14), (12,)), strict=True):
    assert isinstance(a, np.ndarray) and a.shape == shape and np.isfinite(a).all()


# 2. Causal clinic triage shift interface check
class _TinyStream:
    def __init__(self, imgs, charts, ys):
        self._imgs = imgs
        self._charts = charts
        self._ys = ys

    def observe_charts(self, day):
        return self._charts[day]

    def acquire_images(self, day, mask):
        return self._imgs[day][np.flatnonzero(mask)]

    def reveal_feedback(self, past_day):
        return self._ys[past_day]


stream = _TinyStream(
    [x[12:20] for _ in range(4)],
    [t[12:20] for _ in range(4)],
    [np.arange(8, dtype=np.int64) % 6 for _ in range(4)],
)
acq, w_seq, p_seq, s_seq = run_shift(
    panel, v, np.arange(12) % 6, stream, 4, 12, 6, 0.10, 2
)
assert acq.shape == (4, 8) and acq.dtype == bool and int(acq.sum()) <= 12
assert w_seq.shape == (4, 5) and np.isfinite(w_seq).all()
assert p_seq.shape == (4, 8, 6) and np.isfinite(p_seq).all()
assert s_seq.shape == (4, 8, 6) and s_seq.dtype == bool and (s_seq.sum(-1) >= 1).all()
print("interface OK")
