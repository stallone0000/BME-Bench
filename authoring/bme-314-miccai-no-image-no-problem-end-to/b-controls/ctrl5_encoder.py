"""Line-token front end and editable latent encoder."""

import torch
from operators import PatchEmbed


@torch.no_grad()
def tokenize(x, kspace_mask):
    B, S, T, H, W = x.shape
    patch_embed = PatchEmbed([S, T, H, W], 2, [1, H, 1], 2 * H, bias=False).to(x.device)
    patch_embed.proj.weight.copy_(
        torch.eye(2 * H, device=x.device).reshape(2 * H, 2, 1, H, 1)
    )
    x = torch.view_as_real(x)
    x = torch.einsum("bsthwc->bscthw", x)
    x = patch_embed(x)
    mask = kspace_mask[:, :, :, 0, :].reshape(B, -1)
    x = x[mask < 1, :].reshape(B, -1, x.shape[2])
    ids = torch.where(mask < 1)[1].reshape(B, -1)
    return x, ids, (B, S, T, H, W)


def encode(tokens, ids, shape):
    """Control 5: Strong parametric GPU k-space inverse solver (elliptical m<=2, linear phase/bias, standard L2 loss without peripheral fault rejection or higher-order local wall modes)."""
    import math
    from operators import fft2c_mri, ifft2c_mri

    B, S, T, H, W = shape
    dev = tokens.device
    k = torch.zeros((B, S * T * W, H), device=dev, dtype=torch.complex64)
    m_flat = torch.zeros((B, S * T * W), device=dev, dtype=torch.bool)
    k[torch.arange(B, device=dev)[:, None], ids] = torch.complex(tokens[..., :H], tokens[..., H:])
    m_flat.scatter_(1, ids, True)
    k = k.view(B, S, T, W, H).transpose(3, 4).contiguous()
    mask = m_flat.view(B, S, T, 1, W)

    y, x = torch.meshgrid(
        torch.arange(-16.0, 16.0, device=dev),
        torch.arange(-16.0, 16.0, device=dev),
        indexing="ij",
    )

    central = k.clone()
    central[..., :15] = 0
    central[..., 18:] = 0
    img = ifft2c_mri(central)
    a = img.abs().square()
    a_sum = a.sum((-1, -2)).clamp(min=1e-6)
    cx = (a * x).sum((-1, -2)) / a_sum
    cy = (a * y).sum((-1, -2)) / a_sum
    ph = torch.angle(k[..., 16, 16])
    size = (k[..., 16, 16].abs() * 32.0 / math.pi).sqrt()
    r_in = (size - 1.35).clamp(3.0, 8.0)

    # 13 parameters: cx, cy, r_in, r_out, ph0, ph_x, ph_y, gain, wall_c, e2c, e2s, bx, by
    p = torch.zeros((13, B, S, T), device=dev, dtype=torch.float32)
    p[0] = cx
    p[1] = cy
    p[2] = r_in
    p[3] = size + 1.45
    p[4] = ph
    p.requires_grad_()

    scales = torch.tensor(
        [1.0, 1.0, 1.0, 1.0, 0.25, 0.35, 0.35, 0.10, 0.08, 0.45, 0.45, 0.20, 0.20],
        device=dev,
    )[:, None, None, None]

    def render():
        v = p[..., None, None]
        dx = x - v[0]
        dy = y - v[1]
        r = (dx * dx + dy * dy + 1e-5).sqrt()
        u = dx / r
        w = dy / r
        c2 = u * u - w * w
        s2 = 2.0 * u * w
        ell = v[9] * c2 + v[10] * s2
        ri = v[2] + ell
        ro = v[3] + ell
        c = torch.sigmoid((ri - r) * 4.0)
        e = torch.sigmoid((ro - r) * 4.0)
        wall = (0.43 + v[8]).clamp(0.15, 0.75)
        mag = ((1.0 - wall) * c + wall * e) * (1.0 + v[7] + v[11] * x / 10.0 + v[12] * y / 10.0).clamp(min=0.1)
        field = v[4] + v[5] * x / 10.0 + v[6] * y / 10.0
        return c, e, torch.polar(mag, field)

    m1 = torch.zeros_like(p)
    v1 = torch.zeros_like(p)
    for it in range(85):
        c, e, z = render()
        res = fft2c_mri(z) * mask - k
        # Standard L2 k-space fidelity (no peripheral line fault rejection)
        loss = (res.real.square() + res.imag.square()).sum()
        d = p - p.roll(1, 3)
        d2 = d - d.roll(-1, 3)
        loss = loss + 0.10 * d2[:4].square().sum() + 0.5 * d[5:7].square().sum()
        loss = loss + 5.0 * d[7:9].square().sum() + 0.8 * d[9:11].square().sum()
        loss = loss + 2.0 * d[11:].square().sum() + 0.15 * p[9:11].square().sum()
        loss = loss + 3.0 * p[7:9].square().sum() + 3.0 * p[11:].square().sum()
        (g,) = torch.autograd.grad(loss, p)
        with torch.no_grad():
            m1 = 0.85 * m1 + 0.15 * g
            v1 = 0.965 * v1 + 0.035 * g * g
            lr = 0.16 * (0.5 + 0.5 * math.cos(math.pi * it / 85)) + 0.004
            p.add_(-lr * scales * m1 / (v1.sqrt() + 1e-6))

    with torch.no_grad():
        return render()
