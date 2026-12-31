"""Acquisition and variant generation. All pixels are in native array order."""

from types import SimpleNamespace
import torch
from physics import MulticoilMRI, conjugate_gradient
from method import Search


def _data_consistent(x, zero_filled, y, physics, config):
    def normal_operator(z):
        return z + config.gamma * physics.adjoint(physics.forward(z))

    x = conjugate_gradient(normal_operator, x + config.gamma * zero_filled, x, config.cg_iters)
    return physics.replace_measured(x, y)


def _project(eps, max_norm):
    return eps.flatten(1).renorm(p=2, dim=0, maxnorm=max_norm).view_as(eps)


def reconstruct(prior, kspace, maps, mask, boxes):
    H, W = prior.shape
    x0 = prior.reshape(1, 1, H, W)
    y = kspace.unsqueeze(0)
    mask = mask.expand(H, W).reshape(1, 1, H, W)
    physics = MulticoilMRI(maps.unsqueeze(0), mask)
    y = y * mask
    zero_filled = physics.adjoint(y)
    config = SimpleNamespace(gamma=12.0, cg_iters=5, epsilon=3.0)
    bounds = boxes.tolist()

    def encode(x):
        image = x[0, 0].abs()
        return torch.stack([image[t:b, l:r].flatten() for l, t, r, b in bounds])

    def dc(x):
        return _data_consistent(x, zero_filled, y, physics, config)

    def check(x, shape):
        if (
            type(x) is not torch.Tensor
            or x.shape != shape
            or x.dtype != torch.complex64
            or x.device.type != "cpu"
            or not x.isfinite().all()
        ):
            raise ValueError("Expected finite CPU complex64 image(s)")
        return x.detach().clone()

    original = dc(x0)
    solver = Search(
        prior.clone(),
        kspace.clone(),
        maps.clone(),
        mask.flatten()[:W].clone(),
        boxes.clone(),
        original[0, 0].clone(),
    )
    start = check(solver.start(), (2, H, W))
    eps = _project(start[:, None] - x0, config.epsilon)
    features = [encode(original)] + [encode(dc(x0 + e)) for e in eps]
    for step in range(4):
        i = step % 2
        delta = eps[i : i + 1].clone().requires_grad_(True)
        x = dc(x0 + delta)
        current = encode(x)
        distance = sum(
            torch.norm(features[j] - current, dim=1).sum() for j in range(3) if j != i + 1
        )
        (grad,) = torch.autograd.grad(distance, delta)
        proposal = solver.update(
            step, (x0 + delta).detach()[0, 0].clone(), x.detach()[0, 0].clone(), grad[0, 0].clone()
        )
        eps[i] = _project(check(proposal, (H, W))[None, None] - x0, config.epsilon)
        features[i + 1] = encode(dc(x0 + eps[i]))
    return torch.stack([dc(x0 + e)[0, 0] for e in eps])
