"""One tiny interface check. No accuracy checks."""
import torch
from bench import sensor, measure

torch.set_num_threads(1)
model = sensor(31)
pilot = torch.randn(1,3,2,200)
mask = torch.tensor([[[True,False],[False,False],[False,True]]])
readout = torch.randn(7,3,2,200)*mask[0,...,None]
basis = torch.randn(10,3,2,200)
z, a = measure(model,pilot,mask,readout,basis)
data = torch.randn(7,12,dtype=torch.float64)
x, h = model.recover(a,data,0.01,2,1,3)
for tensor,shape,dtype in [(z,(7,3,2,200),torch.float32), (a,(7,10),torch.float64),
                           (x,(9,12),torch.float64), (h,(1,12),torch.float64)]:
    assert tensor.shape == shape and tensor.dtype == dtype
    assert torch.isfinite(tensor).all() and tensor.device.type == 'cpu'
print("Interface OK")
