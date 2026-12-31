"""Independent smoke of physics, branch activity, precision and admissibility."""
import torch, numpy as np
from solver import diffeo as engine
from solver.sampling import bilinear_grid_sampling
from models.lku2d import FeatureBank
from phantom import case, metrics, PROTOCOLS
torch.manual_seed(0)
torch.set_num_threads(1)
for seed in [1729,7305218]:
    truth_rows=[]
    for i in range(len(PROTOCOLS)):
        for j in range(6):
            s,truth=case(seed,i,j)
            row = metrics(s,truth,truth[0])
            assert np.all(row[:4]==0)
            assert row[5]>=.39 and row[6]<17
            assert s['pitch'].min()>=4 and s['pitch'].max()<=9
            truth_rows.append(row)
    print('true motion',seed, np.min(truth_rows,axis=0)[5], np.max(truth_rows,axis=0)[6])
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
