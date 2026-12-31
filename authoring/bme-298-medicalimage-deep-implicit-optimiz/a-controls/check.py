"""Independent smoke of physics, branch activity, precision and admissibility."""
import torch, numpy as np
from solver import diffeo as engine
from solver.sampling import bilinear_grid_sampling
from models.lku2d import FeatureBank
from generate_cases import generate_all_cases
from verify_main import compute_pair_metrics, METRIC_KEYS
from models.material import wall_modes

torch.manual_seed(0)
torch.set_num_threads(1)
y, x = np.indices((96, 96))
xy = np.stack([x, y], -1).astype(float)
projections = []
for s, truth in generate_all_cases():
    u = truth['u_true']
    metrics, error = compute_pair_metrics(u, s, truth)
    assert error is None and all(metrics[k] == 0 for k in METRIC_KEYS[:4])
    assert metrics['min_detJ'] >= .39 and metrics['max_norm'] < 17
    m = s['mask']
    basis, _ = wall_modes(xy, m)
    row = []
    for matrix in [basis[..., :28], basis]:
        pred = matrix @ np.linalg.lstsq(matrix[m], u[m], rcond=None)[0]
        metrics, error = compute_pair_metrics(pred, s, truth)
        row.append(metrics['area_err'])
    projections.append(row)
values = np.array(projections).reshape(12, 6, 2)
print('noiseless projection area linear / curved pooled', values.mean((0,1)), 'R09', values[8].mean(0))
assert values[:, :, 1].mean() < .5 * values[:, :, 0].mean()
x=torch.randn(1,3,32,32)
g=torch.randn(1,8,9,2, requires_grad=True)
z=bilinear_grid_sampling(x,g)
v=torch.nn.functional.grid_sample(x,g,padding_mode='border',align_corners=False)
torch.testing.assert_close(v,z,rtol=1e-5,atol=1e-5)
torch.testing.assert_close(torch.autograd.grad(z.sum(),g)[0],torch.autograd.grad(v.sum(),g)[0],rtol=1e-4,atol=1e-4)
print('sampler and derivative OK')
with torch.no_grad():
    features=FeatureBank().eval()(s)
orig = engine.IFTLayer.backward
def capture(ctx,d):
    result=orig(ctx,d)
    print('VJP',d.shape, [g.norm().item() for g in result[1:3]])
    assert all(0<g.norm()<float('inf') for g in result[1:3])
    return result
engine.IFTLayer.backward = staticmethod(capture)
u=engine.register(features, s['marks'])
engine.IFTLayer.backward = staticmethod(lambda ctx,d: (None,torch.zeros_like(ctx.saved_tensors[1]),torch.zeros_like(ctx.saved_tensors[2]),None,None))
v=engine.register(features, s['marks'])
print('max wall response to readout learning',np.linalg.norm(u-v,axis=-1)[s['mask']].max())
assert not np.array_equal(u,v)
