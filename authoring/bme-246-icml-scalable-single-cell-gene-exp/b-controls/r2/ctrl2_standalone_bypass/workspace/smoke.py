import torch
from panel import run, checkpoint, profiles


def sample():
    genes = torch.arange(96, 0, -1)
    n = 12
    counts = torch.zeros(n, 96, dtype=torch.long)
    counts[:, 2] = 1
    counts[:, 5] = -1
    return genes, dict(
        counts=counts,
        depth=torch.full((n,), 8.0, dtype=torch.double),
        ambient=torch.ones(96, dtype=torch.double) / 96,
        spike=torch.full((96,), 6, dtype=torch.long),
        exposure=6.0,
        paths=torch.stack([torch.arange(n).reshape(6, 2)] * 3),
        pairs=torch.arange(n).reshape(3, 2, 2),
        band=torch.arange(96) % 2,
        tags=torch.zeros(3, 2, 2, 2, dtype=torch.long),
    )


if __name__ == "__main__":
    import sys

    genes, a = sample()
    with torch.no_grad():
        p, t = profiles(*checkpoint(7), genes)
        assert p.shape == t.shape == (15, 96)
        if "--panel" not in sys.argv:
            w, f = run(7, genes, a)
            assert w.shape == (12, 15) and f.shape == (12,)
            for x in w, f:
                assert x.dtype == torch.float64 and x.device.type == "cpu"
                assert torch.isfinite(x).all() and (x >= 0).all() and (x <= 1).all()
            assert (w.sum(1) - 1).abs().max() <= 1e-7
    print("OK")
