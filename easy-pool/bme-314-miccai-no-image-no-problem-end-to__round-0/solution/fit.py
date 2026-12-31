from operators import fft2c_mri, ifft2c_mri
import math


def unpack(tokens, ids, shape):
    B, S, T, H, W = shape
    k = torch.zeros(B, S * T * W, H, dtype=torch.complex64)
    m = torch.zeros(B, S * T * W, dtype=torch.bool)
    k[torch.arange(B)[:, None], ids] = torch.complex(*tokens.chunk(2, -1))
    m.scatter_(1, ids, True)
    return k.view(B, S, T, W, H).transpose(3, 4).contiguous(), m.view(B, S, T, 1, W)


def encode(tokens, ids, shape):
    with torch.device(tokens.device):
        return fit(tokens, ids, shape)


def fit(tokens, ids, shape):
    k, mask = unpack(tokens, ids, shape)
    B, S, T, H, W = shape
    y, x = torch.meshgrid(
        torch.arange(-16, 16.0), torch.arange(-16, 16.0), indexing="ij"
    )
    # Estimate coarse location and circular phase from central projections.
    central = k.clone()
    central[..., :15] = central[..., 18:] = 0
    img = ifft2c_mri(central)
    a = img.abs().square()

    def moment(f):
        return (a * f).sum((-1, -2)) / a.sum((-1, -2))

    cx, cy = moment(x), moment(y)
    phase = torch.angle(k[..., 16, 16])
    size = (k[..., 16, 16].abs() * 32 / math.pi).sqrt()
    radius = (size - 1.35).clamp(3, 8)
    # Parameters along axis zero: offsets (2), radii (2), phase plane (3),
    # gain and wall level, paired angular coefficients (8), bias slopes (2)
    # and a mixed field term. Fit one state at each cine time and slice.
    p = torch.zeros(20, B, S, T)
    p[:4] = torch.stack([cx, cy, radius, size + 1.45])
    p[4] = phase
    p.requires_grad_()
    scales = torch.tensor(
        [
            1,
            1,
            1,
            1,
            0.22,
            0.38,
            0.38,
            0.10,
            0.07,
            0.48,
            0.48,
            0.44,
            0.44,
            0.42,
            0.42,
            0.3,
            0.3,
            0.22,
            0.22,
            0.2,
        ]
    )[:, None, None, None]

    def render():
        v = p[..., None, None]
        dx, dy = x - v[0], y - v[1]
        r = (dx.square() + dy.square() + 1e-5).sqrt()
        u, w = dx / r, dy / r
        a, b = u * u - w * w, 2 * u * w
        ell = v[9] * a + v[10] * b
        shift = v[11] * u + v[12] * w
        skew = v[13] * (u * a - w * b) + v[14] * (u * b + w * a)
        ripple = v[15] * (a * a - b * b) + v[16] * (2 * a * b)
        ri = v[2] + ell + skew + ripple
        ro = v[3] + ell + shift + 0.5 * skew + 0.5 * ripple
        c = torch.sigmoid((ri - r) * 4.2)
        e = torch.sigmoid((ro - r) * 4.2)
        wall = 0.43 + v[8]
        mag = ((1 - wall) * c + wall * e) * (1 + v[7] + v[17] * x / 10 + v[18] * y / 10)
        field = v[4] + v[5] * x / 10 + v[6] * y / 10 + v[19] * x * y / 80
        return c, e, torch.polar(mag, field)

    m = s = 0.0
    for i in range(85):
        c, e, z = render()
        res = fft2c_mri(z) * mask - k
        err = res.real.square() + res.imag.square()
        if i >= 18:
            # Robust line influence for motion-corrupted outer samples
            energy = err.sum(-2, keepdim=True).detach()
            weights = (0.20 / (energy + 0.20)).square()
            weights[..., 15:18] = 1.0
            err = err * weights
        loss = err.sum()
        # Curvature penalty on periodic motion. Nuisance parameters and
        # angular deformations should vary more slowly than position.
        d = p - p.roll(1, 3)
        d2 = d - d.roll(-1, 3)
        loss = loss + 0.09 * d2[:4].square().sum() + 0.5 * d[5:7].square().sum()
        loss = loss + 6 * d[7:9].square().sum() + 0.6 * d[9:17].square().sum()
        loss = loss + 2 * d[17:].square().sum() + 0.12 * p[9:17].square().sum()
        loss = loss + 3 * p[7:9].square().sum() + 3 * p[17:19].square().sum()
        (g,) = torch.autograd.grad(loss, p)
        with torch.no_grad():
            m = 0.84 * m + 0.16 * g
            s = 0.965 * s + 0.035 * g * g
            lr = 0.165 * (0.5 + 0.5 * math.cos(math.pi * i / 85)) + 0.004
            p.add_(-lr * scales * m / (s.sqrt() + 1e-6))
    with torch.no_grad():
        return render()
