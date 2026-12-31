import torch
from models.session import Session

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
z = torch.zeros
run = Session(z(2, 1, 9, 30), z(2, 1, 8, 9), z(2, 1, 8, 1))
q = run.predict(z(2, 1, 5, 30), z(2, 1, 8, 9), z(2, 1, 8, 1))
r = z(2, 45, 12)
r[..., 2] = 768
r[..., 3::4] = 1
u = run.control(z(2, 30), z(2, 9), r, z(2, 45, 1))
assert q.shape == (2, 1, 4, 6) and u.shape == (2, 30, 9)
assert q.isfinite().all() and u.isfinite().all()
print("Interface only OK")
