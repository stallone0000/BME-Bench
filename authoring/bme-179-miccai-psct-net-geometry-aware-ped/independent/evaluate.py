import sys, time, resource
import numpy as np
import torch

sys.path[:0] = ["/tests", "/workspace"]
from cases import make, REGIMES
from back_pro import Backprojector, DRRBackProject


def require(ok, message):
    if not ok:
        raise ValueError(message)


def tensor(x, like):
    require(
        type(x) == torch.Tensor
        and x.shape == like.shape
        and x.device == like.device
        and x.dtype == like.dtype
        and torch.isfinite(x).all().item(),
        "invalid CUDA tensor",
    )


def compare(x, y):
    tensor(x, y)
    require(torch.allclose(x, y, rtol=2e-4, atol=2e-6), "incorrect calibrated response or gradient")


def run(inputs, check):
    cam, data, valid, atlas, modes, sigma = inputs
    support = atlas == 0
    inputs = (cam.mat, cam.source, data, valid, atlas, modes)
    versions = tuple(x._version for x in inputs)
    bp = Backprojector(cam)
    s = torch.stack((data, valid.float()))
    length = cam(torch.ones_like(atlas)[None])
    inv = torch.where(length > 1e-3, length.reciprocal(), 0)
    if check:
        z = torch.randn(3, 2, cam.d, cam.d, device=data.device, requires_grad=True)
        q = DRRBackProject.apply(z, cam)
        compare(q, cam.adjoint(z.detach() * inv))
        g = torch.randn_like(q)
        compare(torch.autograd.grad(q, z, g)[0], cam(g) * inv)
        fused = bp(z[:, 0], z[:, 1])
        compare(fused, cam.adjoint(z.detach() * inv) * 0.5)
        compare(torch.autograd.grad(fused, z, g)[0], cam(g) * inv * 0.5)
    prior = bp(s[:, 0], s[:, 1])
    compare(prior, cam.adjoint(s * inv) * 0.5)
    with torch.no_grad():
        out = bp.refine(prior, data, valid, atlas, modes, sigma)
    require(versions == tuple(x._version for x in inputs), "modified scanner or data")
    tensor(out, atlas)
    require(
        (out.min() >= 0) and (out.max() <= 1) and not out[support].count_nonzero(),
        "support or density",
    )
    return out


def score(x, cam, targets):
    t, p, extra = targets

    def rel(u, v):
        return float((u - v).norm() / v.norm())

    def edges(u):
        return torch.cat([u.diff(dim=j).flatten() for j in range(3)])

    return [
        rel(x, t),
        float((x - t).flatten().topk(24).values.mean()),
        float((t - x).flatten().topk(24).values.mean()),
        rel(edges(x), edges(t)),
        rel(cam(x[None])[0], p),
        rel(extra(x[None]), extra(t[None])),
    ]


def main(seed=810326087, repeats=12):
    start = time.monotonic()
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.cuda.get_device_name(), flush=True)
    rows = []
    for i in range(len(REGIMES)):
        batch = []
        for j in range(repeats):
            inputs, targets = make(i, [seed, i, j])
            x = run(inputs, j == 0)
            batch.append(score(x, inputs[0], targets))
            del x, inputs, targets
        rows.append(np.mean(batch, axis=0))
        print(
            i,
            " ".join("%.7f" % x for x in rows[-1]),
            "%.2fs" % (time.monotonic() - start),
            flush=True,
        )
    print("pool", *np.mean(rows, axis=0), flush=True)
    print(
        "reserved",
        torch.cuda.max_memory_reserved(),
        "rss_kb",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )

    metrics = np.asarray(rows)
    pooled = np.mean(metrics, 0)
    cap = np.array([0.0386, 0.0607, 0.0676, 0.054, 0.02115, 0.0236])
    worst = np.array([0.044, 0.202, 0.212, 0.062, 0.0254, 0.0276])
    # Regional safety accounts for boundary damage as well as focal error.
    local = metrics.copy()
    local[:, 1:3] += 2 * metrics[:, 3:4]
    print("worst", *local.max(axis=0))
    print("local failures", (local > worst).astype(int).tolist())
    print("pool failures", (pooled > cap).astype(int).tolist())
    require(np.all(local <= worst) and np.all(pooled <= cap), "accuracy gates")
    require(torch.cuda.max_memory_reserved() <= 2 * 1024**3, "device budget")


if __name__ == "__main__":
    main()
