import torch
from cell import Cell
from diffusion import Profile

torch.manual_seed(7)
p = Profile()
b = Cell().double()
x, y = [p.path(*torch.randn(2, 8, dtype=torch.double), torch.tensor([50, 2])) for _ in range(2)]
m = p.plan(b, x, y, 3)
assert m.shape == (2, 8, 8) and m.dtype == torch.double
z = b.sparse(x, y, m)
assert len(z) == 4 and all(t.shape == x.shape and t.dtype == x.dtype for t in z)
print("interface OK")
