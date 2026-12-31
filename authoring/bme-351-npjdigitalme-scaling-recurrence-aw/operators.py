import numpy as np
import torch
from model import UnifiedSeqEHRDataset, load_decoder, forecast, visit_batch

ds = UnifiedSeqEHRDataset()
y = np.array([[1,0],[1,0],[0,1],[1,1],[1,0],[1,1],[1,1]])
w = ds._compute_temporal_weights(y)
assert np.array_equal(w[:,0],[1,.5,1,.25,.125,.1,.1])
assert (w[y==0]==1).all()
print('weights',w.T)
net = load_decoder()
print('frozen',sum(t.numel() for t in net.parameters()), 'parameters')
assert all(not t.requires_grad for t in net.parameters())
p = dict(tier=np.array([1,2]),day=np.array([[30,60,104],[24,65,98]]))
first = np.array([[[1,2,4],[4,4,4]],[[1,2,4],[4,4,4]]])
a = forecast(net,p,first)
print('max chart effect',np.max(abs(a[:,0]-a[:,1])))
print('max horizon effect',np.max(abs(a[:,:,0]-a[:,:,1])))
assert np.max(abs(a[:,0]-a[:,1])) > .001
assert np.max(abs(a[:,:,0]-a[:,:,1])) > .0001
active = np.arange(4)[None,:,None]>=first[:,0,None,:]
def build(h):
    return visit_batch(p['tier'],np.pad(p['day'],((0,0),(1,0))),active,h)
base = build([730,1825])
b = net(*base).reshape(2,2,-1)
for i,hd in enumerate([730,1825]):
    assert torch.allclose(net(*build([hd])),b[:,i],atol=1e-5)
assert not base[-1][:,-2,-1].any() and not base[-1][:,-1,-2].any()
print('isolated query check passed')
