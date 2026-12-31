import torch
from physics import reconstruct

if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(4)
    shape = (8, 8, 6)
    scan = dict(
        mask=torch.ones(4, 8, 6, dtype=torch.bool),
        maps=torch.ones(4, *shape, dtype=torch.complex64) / 2,
        control=torch.randn(4, 4, *shape, dtype=torch.complex64) * 0.01,
        label=torch.zeros(4, 4, *shape, dtype=torch.complex64),
        survey=torch.rand(*shape),
        sigma=torch.tensor(0.01),
        examples=torch.rand(2, *shape),
        targets=torch.rand(2, 4, *shape),
    )
    out = reconstruct(scan)
    print("interface OK", out.shape, out.dtype)
