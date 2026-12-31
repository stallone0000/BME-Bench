import sys
import torch
import numpy as np
sys.path[:0] = ['/workspace', '/tests']
from models.plant import pose, Drive
from models.policy import Policy
from models.dynamics import Dynamics
from phantom import geometry, Bench, B
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(1)
q = torch.randn(1000,6)
q[0] = 0
m = np.max(abs(geometry(q.numpy()) - pose(q).numpy()))
assert m < 1e-10
print('geometry maximum discrepancy', m)
sim = Bench(7125)
drive = Drive()
obs = sim.reset(1)
h = torch.zeros(B,27)
lv = torch.zeros(B,18)
memory_error = 0
policy = Policy(Dynamics())
for _ in range(64):
    raw = torch.randn(B,9)*15
    u = policy.constrain_control(raw)
    assert float(u.abs().max()) <= 10 and float(u.view(-1,3).sum(1).abs().max()) < 1e-10
    obs = sim.step(u.numpy()[:, None], .5)
    lv,h = drive.advance(lv,u,h)
    np.testing.assert_allclose(lv.numpy(), obs[:,0,:18], atol=1e-11)
    diff = h.numpy()-np.concatenate([sim.fast,sim.slow,sim.relax], -1)[:,0]
    memory_error = max(memory_error, abs(diff).max())
assert memory_error < 1e-11
print('factory memory maximum discrepancy',memory_error)
