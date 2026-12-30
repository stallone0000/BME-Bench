import numpy as np
import torch
from src.panel import Camera, Panel
from src.review import review

torch.manual_seed(7)
r = np.random.default_rng(7)
def camera():
    return Camera(torch.randn(8, 3*12*12) / 30, torch.randn(8) / 10)

panel = Panel(camera(), camera())
x = torch.rand(24, 3, 12, 12, dtype=torch.float64)
t = torch.zeros(24, 27, dtype=torch.float64)
t[:, 0] = .43
t[:, 1] = 1
v = panel.predict(x[:12], t[:12]).numpy()
out = review(panel, v, np.arange(12) % 6, x[12:], t[12:],
             np.arange(144).reshape(12, 12) % 6, np.ones(12)/12, 6)
for a, shape in zip(out, ((5,), (12, 6), (12, 14), (12,)), strict=True):
    assert isinstance(a, np.ndarray) and a.shape == shape and np.isfinite(a).all()
print("interface OK")
