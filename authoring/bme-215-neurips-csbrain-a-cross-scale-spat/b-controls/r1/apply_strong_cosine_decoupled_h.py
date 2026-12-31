"""Control 6: ultra-strong competent baseline (cosine marginal sync + prior + 52-step nonlinear packet fit,
but commits to marginal acquisition gains h without joint (h, source, packet) Schur coupling).
"""
import sys
from patch_common import patch_firmware

RECOVER_BODY = """    def recover(self, raw, lost, field, spectrum, envelope, floor, packet, sigma):
        return _recover_strong_cosine(self, raw, lost, field, spectrum, envelope, floor, packet, sigma)"""

EXTRA_CODE = """
import math as _math

def _regress_ab(pred, packet, width):
    a = 1.0
    for it in range(5):
        if it == 0:
            b = (packet - pred).median(1, keepdim=True).values
        w = 1.0 / (1.0 + ((a * pred + b - packet) / width).square())
        den = w.sum(1, keepdim=True)
        u = (w * pred).sum(1, keepdim=True) / den
        v = (w * packet).sum(1, keepdim=True) / den
        h = w * (pred - u)
        a = ((h * (packet - v)).sum((1, 3), keepdim=True)
             / (h * (pred - u)).sum((1, 3), keepdim=True).clamp_min(1e-8)).clamp(0.68, 1.37)
        b = v - a * u
    return a, b

def _recover_strong_cosine(m, raw, lost, field, spectrum, envelope, floor, packet, sigma):
    n = lost.shape[-1]
    k = field.size(1)
    z = torch.arange(200, dtype=torch.double)
    cos = (_math.pi / 200 * z[:, None] * (z + 0.5)).cos() * 0.1
    cos[0] /= _math.sqrt(2.0)
    bins = (z * n / 2).round().long()
    bins[0] = 1
    power = spectrum.double()[:, bins].square().T
    env = envelope.double().view(k, n, 200).square().mean(2).T
    pairs = torch.cartesian_prod(torch.arange(-2, 3), torch.arange(-2, 3))
    shifted = torch.stack([raw[0].roll(i, -1) for i in range(-2, 3)])
    idx = torch.arange(19)
    waves = shifted[pairs[:, idx % 2] + 2, idx]
    costs, proposals, filled = [], [], []
    for p in range(n):
        leads = idx[~lost[0, :, p]]
        a = field[leads].double()
        cov = ((power * env[p])[:, None] * a) @ a.T
        cov += floor[0].square() * (torch.eye(len(leads)) - 1.0 / 19.0)
        inv = torch.linalg.inv(cov)
        x = waves[:, leads, p].double() @ cos.T
        gram = torch.einsum("bif,fij,bjf->bij", x, inv, x)
        g = torch.ones_like(x[:, :, 0])
        for _ in range(6):
            grad = (gram @ g.unsqueeze(-1)).squeeze(-1) - 200.0 / g
            hess = gram + torch.diag_embed(200.0 / g.square())
            g = (g - torch.linalg.solve(hess, grad.unsqueeze(-1)).squeeze(-1)).clamp(0.67, 1.5)
        costs.append(0.5 * torch.einsum("bi,bij,bj->b", g, gram, g) - 200.0 * g.log().sum(1))
        y = waves[:, :, p].clone()
        y[:, leads] *= g.float().unsqueeze(-1)
        proposals.append(y)
        cross = ((power * env[p])[:, None] * field.double()) @ a.T
        cross += floor[0].square() * (torch.eye(19)[:, leads] - 1.0 / 19.0)
        est = torch.einsum("fij,bjf->bif", cross @ inv, x * g.unsqueeze(-1)) @ cos
        filled.append(est.float())

    score = torch.stack(costs, 1)
    filled = torch.stack(filled, 1)
    best = score.argmin(0)
    context = filled[best, torch.arange(n)].transpose(0, 1).unsqueeze(0).contiguous()

    def mismatch():
        pred = m(context)[..., :16]
        a, b = _regress_ab(pred, packet, 0.5)
        return torch.log1p(((a * pred + b - packet) / 0.48).square()).sum((0, 3))

    for p in range(n):
        order = score[:, p].argsort()
        if score[order[1], p] - score[order[0], p] > 90:
            continue
        loss_l = []
        for j in order[:6]:
            if score[j, p] - score[order[0], p] > 90:
                break
            context[0, :, p] = filled[j, p]
            err = mismatch()[:, p]
            vis_p = ~lost[0, :, p]
            loss_l.append(score[j, p] + 2.5 * (err[vis_p].sum() + 0.25 * err[~vis_p].sum()))
        best[p] = order[torch.stack(loss_l).argmin()]
        context[0, :, p] = filled[best[p], p]

    # Commit to initial marginal gains (base) without joint gain-source-packet coupling!
    base = torch.stack(proposals, 1)[best, torch.arange(n)].transpose(0, 1).contiguous()
    aligned = waves[best, :, torch.arange(n)].transpose(0, 1).contiguous()

    mask = lost[0].repeat_interleave(200, 1)
    obs = ~mask
    nr = mask.sum(0)
    var = floor[0] ** 2

    def synth(v):
        return field @ (torch.fft.irfft(torch.fft.rfft(v) * spectrum) * envelope)

    def adj(x):
        return torch.fft.irfft(torch.fft.rfft((field.T @ x) * envelope) * spectrum)

    def precision(x):
        return obs * (x + (obs * x).sum(0) / nr) / var

    def normal(v):
        return v + adj(precision(synth(v)))

    def cg(rhs, iters):
        v = torch.zeros_like(rhs)
        r = rhs.clone()
        d = r.clone()
        rr = r.square().sum()
        for _ in range(iters):
            if rr < 1e-7:
                break
            w = normal(d)
            st = rr / (w * d).sum()
            v += st * d
            r -= st * w
            nw = r.square().sum()
            d = r + (nw / rr) * d
            rr = nw
        return v

    def project(x):
        return mask * (x - (mask * x).sum(0) / nr)

    def complete(signal, traces):
        return torch.where(obs, traces, signal - ((traces - signal) * obs).sum(0) / nr)

    traces_fixed = base.flatten(1)
    initial = synth(cg(adj(precision(traces_fixed)), 300))
    center = complete(initial, traces_fixed)

    def post(g):
        contrast = project(g)
        signal = synth(cg(adj(contrast), 36))
        return complete(signal, torch.zeros_like(traces_fixed)) + var * contrast

    def code(x):
        return m(x.view_as(raw))[..., :packet.size(-1)]

    def eval_at(x, p):
        u = x.detach().requires_grad_(True)
        pred = code(u)
        a, b = _regress_ab(pred.detach(), packet, 0.27)
        err = a * pred + b - packet
        sc = sigma * (0.28 / 0.055)
        loss = ((err / sc).square() + 1.0).log().sum() * (sc ** 2) * 0.5
        pen = 0.016 * (sigma / 0.055) ** 2
        g = torch.autograd.grad(loss, u)[0] + pen * p
        val = loss.item() + pen * 0.5 * ((x - center) * p).sum().item()
        return val, g

    x = center
    p = torch.zeros_like(x)
    value, g = eval_at(x, p)
    history = []
    sc_l = 1.0
    for _ in range(45):
        q = g.clone()
        alphas = []
        for s, y, den, r in reversed(history):
            a = (s * q).sum() / den
            alphas.append(a)
            q -= a * y
        z_dir = sc_l * post(q)
        step = q * sc_l
        for (s, y, den, r), a in zip(history, reversed(alphas)):
            b_v = (y * z_dir).sum() / den
            z_dir += s * (a - b_v)
            step += r * (a - b_v)
        for trial in range(8):
            val, grad = eval_at(x - z_dir, p - step)
            if val < value:
                break
            step *= 0.5
            z_dir *= 0.5
        else:
            break
        y0 = grad - g
        den0 = -(y0 * z_dir).sum()
        if den0 > 0:
            history.append((-z_dir, y0, den0, -step))
            if len(history) > 15:
                history.pop(0)
            sc_l = min(2.0, sc_l * 1.12) if trial == 0 else sc_l * (0.5 ** trial)
        p -= step
        x = x - z_dir
        g, value = grad, val

    gains = ((aligned * x.view_as(base)).sum(-1) /
             aligned.square().sum(-1).clamp_min(1e-20)).clamp(0.651, 1.519)
    traces = (aligned * gains[..., None]).flatten(1)
    x = complete(x, traces)
    if x.abs().max() > 1.0:
        ratio = torch.maximum(traces.abs().amax(0), traces.sum(0).abs() / nr)
        ratio = ratio.view(-1, 200).amax(1).clamp_min(1.0)
        traces = (aligned * (gains / ratio).clamp_min(0.651)[..., None]).flatten(1)
        lo, hi = -10.0, 10.0
        for _ in range(32):
            shift = (lo + hi) / 2.0
            x1 = torch.where(obs, traces, (x + shift).clamp(-1.0, 1.0))
            pos = x1.sum(0) > 0
            lo, hi = torch.where(pos, lo, shift), torch.where(pos, shift, hi)
        x = x1
    x = x.view_as(raw)
    return x, code(x)
"""

if __name__ == "__main__":
    patch_firmware(sys.argv[1], RECOVER_BODY, EXTRA_CODE)
