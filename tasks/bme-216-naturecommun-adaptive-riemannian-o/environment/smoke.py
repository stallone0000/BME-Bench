import torch
from registration import LiteLNCCLoss
from sensor import lattice, observe

torch.manual_seed(17)
e = LiteLNCCLoss(kernel_size=[5], smooth_dr=0.002)
e.set_scales([1])
e.set_iterations([1])
e.set_current_scale_and_iterations(1, 1)
p = torch.rand(2, 2, 9, 9, 9, device='cuda')
u = p.new_zeros((9, 9, 9, 3))
s = (0.2, 0.2, 0.4)
if hasattr(e, "rectify"):
    with torch.no_grad():
        shift = e.rectify(u, u.new_empty((2, 0, 6)), s, 1)
        assert shift.shape in ((2, 9, 2), (2, 9, 3, 2)) and shift.isfinite().all()
g = observe(e, p, u, lattice(u))
with torch.no_grad():
    v = e.advance(u, g, s, 1, 0, 1)
    for z in (v, e.inverse(v, s)):
        assert z.shape == u.shape and z.is_cuda and z.dtype == u.dtype and z.isfinite().all()
print('GPU interface OK')
