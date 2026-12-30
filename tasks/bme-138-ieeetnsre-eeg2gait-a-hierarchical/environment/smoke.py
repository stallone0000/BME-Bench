import numpy as np
from graph import SensorGraph
from trajectory import Trajectory

g = np.random.default_rng(1)
xyz = g.normal(size=(59, 3)) * 40.0
lead = g.normal(size=(59, 12))
grad = g.normal(size=(2, 59, 12)) * 0.02
nuis = g.normal(size=(59, 8))
sig = np.ones(59)
atlas = g.normal(size=(2, 9, 3))
n = 48
cut = 24
eeg = g.normal(size=(n, 59))

z, d = SensorGraph.restore(eeg, xyz, lead, grad, nuis, sig)
graph = SensorGraph(xyz, lead)
tok = graph.encode(z @ lead.T)
y = Trajectory.decode(tok, graph, lead, atlas)
for arr, width in zip((z, d, y), (12, 2, 6)):
    assert arr.shape == (n, width) and arr.dtype == np.float64 and np.isfinite(arr).all()

eeg_pert = eeg.copy()
eeg_pert[cut:] = g.normal(size=(n - cut, 59))
zp, dp = SensorGraph.restore(eeg_pert, xyz, lead, grad, nuis, sig)
assert np.max(np.abs(zp[:cut] - z[:cut])) <= 1e-9 and np.max(np.abs(dp[:cut] - d[:cut])) <= 1e-9
tok_pert = tok.copy()
tok_pert[cut:] = g.normal(size=(n - cut, 12))
yp = Trajectory.decode(tok_pert, graph, lead, atlas)
assert np.max(np.abs(yp[:cut] - y[:cut])) <= 1e-9
print('Interface and causality check OK')
