"""A shape and import check on one tiny artificial batch."""
import numpy as np
import torch

from panel import ROOT, frozen, encode_panel, readout

torch.manual_seed(0)
model = frozen()
with np.load(ROOT / 'panel.npz') as data:
    atlas = dict(data)
x = (1+np.arange(8*72).reshape(8,72)%7).astype(np.int64)
controls = np.ones((4,72),np.int64)
args = dict(counts=x, block=np.arange(8)//2, standard=controls, empty=controls,
            axis=np.tile([-1.,1.],36), track=np.zeros(8), tracer=np.full(8,.1))
p,h = model.intervene(**args,**atlas)
for a,shape in [(p,(8,72)),(h,(8,4,24))]:
    assert isinstance(a,np.ndarray) and a.shape == shape
    assert a.dtype in (np.float32,np.float64)
r,q = readout(model, encode_panel(model,p)+torch.tensor(h,dtype=torch.float32))
assert r.shape == (8,24) and q.shape == (8,72)
print("Interface OK")
