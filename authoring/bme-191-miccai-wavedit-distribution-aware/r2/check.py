"""Independent Fourier, covariance, risk propagation and closed-loop sensitivity checks."""

import sys

sys.path[:0] = ["/workspace", "/tests"]
import torch
from hidden_physics import *
from dense_reference import solve_dense_reference
from sampling import Bridge
from flow import VolumeFlow

torch.set_grad_enabled(False)
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
gen = torch.Generator().manual_seed(32751)
P, Y = build_phantom_and_truth((1, 1, 12, 16, 20), "multiscale", 0, gen)
mu = haar_dwt_3d(P)
sig = build_sigma(mu.shape, "multiscale", gen)
z = torch.randn(mu.shape, generator=gen)
zero = torch.zeros_like(z)
mask, obs, A = scan(Y, (0, 1, 2, 3), 0)
# Recreate coil modulation in pixel space. Compare signed inverse parity-fold
# against the measured Fourier lines without using any reference eigensystem.
for q in range(4):
    signs = torch.tensor([1, (-1) ** (q % 2), (-1) ** (q // 2), (-1) ** ((q % 2) + (q // 2))])
    gain = unpack(2 * A[..., q, :] * signs)
    for dim in (2, 3, 4):
        gain = gain.repeat_interleave(2, dim=dim)
    raw = torch.fft.fftn(Y * gain, dim=(2, 3), norm="ortho")
    expected = torch.zeros_like(raw)
    expected[:, :, q // 2 :: 2, q % 2 :: 2] = raw[:, :, q // 2 :: 2, q % 2 :: 2]
    back = haar_idwt_3d(unpack(pack(obs)[..., q, None] * signs / 2))
    discrepancy = (torch.fft.fftn(back, dim=(2, 3), norm="ortho") - expected).abs().max().item()
    print("shot", q, "max Fourier discrepancy", discrepancy)
    assert discrepancy < 1e-12


def rms(x):
    return x.square().mean().sqrt().item()


print("spread conservation", float((spread(z).sum(2) - z.sum(2)).abs().max()))
for stage in range(3):
    ac, b, enc = scan(Y, [0, 2, 3][: stage + 1], 0)

    def field(m=mu, c=zero):
        return HiddenPreviewField(z, m, sig, ac, b, "multiscale", stage, 6173, enc, c)

    f = field()
    op = Bridge(f, z, mu, sig)
    g = f.geom
    err = (op.center - g.m).abs().max().item()
    cov = (
        (op.U @ torch.diag_embed(op.var) @ op.U.mT - g.U @ torch.diag_embed(g.s.square()) @ g.U.mT)
        .abs()
        .max()
        .item()
    )
    print("stage", stage, "QR vs covariance max center and covariance discrepancy", err, cov)
    assert max(err, cov) < 1e-12
    m, I, R = solve_dense_reference(f)
    print("velocity RMS change with history", rms(f(0.9, m, zero)[0] - f(0.9, m, R)[0]))
    context = f._neighbor_context
    v = f(0.9, m, R)[0]
    f._neighbor_context = lambda x: context(x.flip(2)).flip(2)
    print("velocity RMS change reversing slice gradient", rms(v - f(0.9, m, R)[0]))
    if stage:
        a = mu + 0.8 * (1 - prev_r) * (haar_dwt_3d(prev_I) - mu)
        _, img, h = solve_dense_reference(field(a, prev_r))
        _, img0, h0 = solve_dense_reference(field(a, zero))
        print("carry ablation image and risk RMS", rms(img - img0), rms(h - h0))
        print("atlas ablation image RMS", rms(img0 - I))
        I, R = img, h
    prev_I, prev_r = I, R
