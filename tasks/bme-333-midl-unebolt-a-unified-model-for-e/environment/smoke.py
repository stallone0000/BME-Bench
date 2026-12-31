import torch
from pipeline import run

torch.manual_seed(42)
a = torch.randn(26, 11)
x = torch.randn(48, 26, 200)
y = run(x, torch.randn(33, 32), x[:19], a[:, :8], a[:, 8:])
assert y.shape == (4, 32) and torch.isfinite(y).all()
print("interface OK")
