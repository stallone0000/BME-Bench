"""One tiny call with arbitrary values. Only the interface is checked."""
import torch
from bench import Frame, acquire, sensor

torch.set_num_threads(1)
model = sensor(31)
pilot = torch.randn(1, 3, 2, 200)
mask = torch.tensor([[[True, False], [False, False], [False, True]]])
readout = torch.randn(7, 3, 2, 200) * mask[0, ..., None]
basis = torch.randn(10, 3, 2, 200)
data = torch.randn(7, 12, dtype=torch.float64)
frame = Frame(0, torch.ones(3, dtype=torch.float64), 0., torch.randn(1, 3, 2, 200),
              torch.empty(3, 0, dtype=torch.float64), torch.eye(7, dtype=torch.float64))
z, a, (x, h) = acquire(model, frame, pilot, mask, readout, basis, data, .01, 2, 1, 3)
for tensor, shape, dtype in [(z, (7,3,2,200), torch.float32), (a, (7,10), torch.float64),
                             (x, (9,12), torch.float64), (h, (1,12), torch.float64)]:
    assert tensor.shape == shape and tensor.dtype == dtype
    assert torch.isfinite(tensor).all() and tensor.device.type == 'cpu'
print("Interface OK")
