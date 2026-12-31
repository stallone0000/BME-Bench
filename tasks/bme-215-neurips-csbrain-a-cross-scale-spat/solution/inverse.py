"""Estimate archive synchronization, receiver calibration and missing EEG."""
import math

import torch


def regress(pred, packet, width):
    """Profile a positive block gain and separate feature pedestals with IRLS."""
    a = 1.
    for _ in range(5):
        if _ == 0:
            b = (packet - pred).median(1, keepdim=True).values
        w = 1 / (1 + ((a * pred + b - packet) / width).square())
        den = w.sum(1, keepdim=True)
        u = (w * pred).sum(1, keepdim=True) / den
        v = (w * packet).sum(1, keepdim=True) / den
        h = w * (pred - u)
        a = ((h * (packet - v)).sum((1, 3), keepdim=True)
             / (h * (pred - u)).sum((1, 3), keepdim=True).clamp_min(1e-8)).clamp(.68, 1.37)
        b = v - a * u
    return a, b


def synchronize(m, raw, lost, field, spectrum, envelope, floor, packet):
    # Approximate the visible marginal in independent cosine bins. Evaluate
    # all pointer pairs cheaply, including the Jacobian of the ADC gains.
    n = lost.shape[-1]
    k = field.size(1)
    z = torch.arange(200, dtype=torch.double)
    cos = (math.pi / 200 * z[:, None] * (z + .5)).cos() * .1
    cos[0] /= math.sqrt(2)
    bins = (z * n / 2).round().long()
    bins[0] = 1
    power = spectrum.double()[:, bins].square().T
    env = envelope.double().view(k, n, 200).square().mean(2).T
    pairs = torch.cartesian_prod(torch.arange(-2, 3), torch.arange(-2, 3))
    shifted = torch.stack([raw[0].roll(i, -1) for i in range(-2, 3)])
    idx = torch.arange(19)
    waves = shifted[pairs[:, idx % 2]+2, idx]
    costs, proposals, filled = [], [], []
    for p in range(n):
        leads = idx[~lost[0, :, p]]
        a = field[leads].double()
        cov = ((power * env[p])[:, None] * a) @ a.T
        cov += floor[0].square() * (torch.eye(len(leads)) - 1/19)
        inv = torch.linalg.inv(cov)
        x = waves[:, leads, p].double() @ cos.T
        gram = torch.einsum("bif,fij,bjf->bij", x, inv, x)
        g = torch.ones_like(x[:, :, 0])
        for _ in range(6):
            grad = (gram @ g.unsqueeze(-1)).squeeze(-1) - 200/g
            hess = gram + torch.diag_embed(200/g.square())
            g = (g - torch.linalg.solve(hess, grad.unsqueeze(-1)).squeeze(-1)).clamp(.67, 1.5)
        costs.append(.5 * torch.einsum("bi,bij,bj->b", g, gram, g) - 200*g.log().sum(1))
        y = waves[:, :, p].clone()
        y[:, leads] *= g.float().unsqueeze(-1)
        proposals.append(y)
        cross = ((power * env[p])[:, None] * field.double()) @ a.T
        cross += floor[0].square() * (torch.eye(19)[:, leads] - 1/19)
        est = torch.einsum("fij,bjf->bif", cross @ inv, x * g.unsqueeze(-1)) @ cos
        filled.append(est.float())

    # Resolve absolute timing using the nonlinear response to whole-cap
    # proposals. Change one patch at a time to retain temporal context.
    score = torch.stack(costs, 1)
    filled = torch.stack(filled, 1)
    best = score.argmin(0)
    context = filled[best, torch.arange(n)].transpose(0, 1).unsqueeze(0).contiguous()

    def mismatch():
        pred = m(context)[..., :16]
        a, b = regress(pred, packet, .5)
        return torch.log1p(((a * pred + b - packet) / .48).square()).sum((0, 3))

    for p in range(n):
        order = score[:, p].argsort()
        if score[order[1], p] - score[order[0], p] > 90:
            continue
        loss = []
        for j in order[:6]:
            if score[j, p] - score[order[0], p] > 90:
                break
            context[0, :, p] = filled[j, p]
            err = mismatch()[:, p]
            vis = ~lost[0, :, p]
            loss.append(score[j, p] + 2.5 * (err[vis].sum() + .25 * err[~vis].sum()))
        best[p] = order[torch.stack(loss).argmin()]
        context[0, :, p] = filled[best[p], p]
    values = torch.stack(proposals, 1)[best, torch.arange(n)].transpose(0, 1)
    aligned = waves[best, :, torch.arange(n)].transpose(0, 1)
    return values.contiguous(), aligned.contiguous()


def recover(m, raw, lost, field, spectrum, envelope, floor, packet, sigma):
    """Condition a Gaussian forward model, then fit the corrupted packet in the conditional metric."""
    base, aligned = synchronize(m, raw, lost, field, spectrum, envelope, floor, packet)
    mask = lost[0].repeat_interleave(200, 1)

    obs = ~mask
    nr = mask.sum(0)

    def synth(v):
        return field @ (torch.fft.irfft(torch.fft.rfft(v) * spectrum) * envelope)

    def adj(x):
        return torch.fft.irfft(torch.fft.rfft((field.T @ x) * envelope) * spectrum)

    var = floor[0] ** 2

    # Inverse of the visible submatrix of common-average noise covariance.
    # Its rank-one correction depends on the number of missing channels.
    def precision(x):
        return obs * (x + (obs * x).sum(0) / nr) / var

    # Marginalize per-lead gain perturbations around the initial estimate.
    # A second-order expansion of -200 log(g) supplies the local curvature.
    traces0 = base.transpose(0, 1)
    count = lost[0].sum(0)
    gram = (traces0 @ traces0.mT) / count[:, None, None] + torch.diag_embed(traces0.square().sum(2))
    inv = torch.linalg.inv(gram.double() / var + 210 * torch.eye(19)).float()

    def gain_rhs(x):
        return (traces0 * x.view_as(base).transpose(0, 1)).sum(-1)

    def solve_gain(r):
        return (inv @ r.unsqueeze(-1)).squeeze(-1)

    def observed(g):
        return (base * g.T.unsqueeze(-1)).flatten(1)

    def normal(v):
        h = synth(v)
        delta = solve_gain(gain_rhs(precision(h)))
        return v + adj(precision(h - observed(delta)))

    def cg(rhs, n):
        v = torch.zeros_like(rhs)
        r = rhs.clone()
        d = r.clone()
        rr = r.square().sum()
        for j in range(n):
            if rr < 1e-7:
                break
            w = normal(d)
            step = rr / (w * d).sum()
            v += step * d
            r -= step * w
            new = r.square().sum()
            d = r + (new / rr) * d
            rr = new
        return v

    def project(x):
        return mask * (x - (mask * x).sum(0) / nr)

    def complete(signal, traces):
        return torch.where(obs, traces, signal - ((traces - signal) * obs).sum(0) / nr)

    # Schur complement solves for the joint source/gain posterior.
    def post(g):
        contrast = project(g)
        r = gain_rhs(g - (g * mask).sum(0) / nr)
        rhs = adj(contrast + precision(observed(solve_gain(r))))
        signal = synth(cg(rhs, 42))
        dg = solve_gain(r + gain_rhs(precision(signal)))
        return complete(signal, observed(dg)) + var * contrast

    anchor = observed(solve_gain(torch.full_like(count[:, None].expand(-1, 19), 410.0, dtype=torch.float)))
    initial = synth(cg(adj(precision(anchor)), 480))
    center = complete(initial, observed(solve_gain(410 + gain_rhs(precision(initial)))))

    def code(x):
        return m(x.view_as(raw))[..., : packet.size(-1)]

    # Keep the precision-weighted innovation p paired with the waveform.
    # A heavy-tailed packet likelihood limits the effect of telemetry spikes.
    def eval_at(x, p):
        u = x.detach().requires_grad_(True)
        pred = code(u)
        a, b = regress(pred.detach(), packet, .27)
        err = a * pred + b - packet
        scale = sigma * (0.28 / 0.055)
        loss = ((err / scale).square() + 1).log().sum() * scale**2 * 0.5
        penalty = 0.016 * (sigma / 0.055) ** 2
        g = torch.autograd.grad(loss, u)[0] + penalty * p
        val = loss.item() + penalty * 0.5 * ((x - center) * p).sum().item()
        return val, g

    x = center
    p = torch.zeros_like(x)
    value, g = eval_at(x, p)
    history = []
    scale = 1.0
    # Limited-memory BFGS with primal and dual secants. Reuse the same
    # covariance action throughout backtracking to avoid nested solves.
    for it in range(52):
        q = g.clone()
        alphas = []
        for s, y, den, r in reversed(history):
            a = (s * q).sum() / den
            alphas.append(a)
            q -= a * y
        z = scale * post(q)
        step = q * scale
        for (s, y, den, r), a in zip(history, reversed(alphas)):
            b = (y * z).sum() / den
            z += s * (a - b)
            step += r * (a - b)
        for trial in range(8):
            val, grad = eval_at(x - z, p - step)
            if val < value:
                break
            step *= 0.5
            z *= 0.5
        else:
            break
        y0 = grad - g
        den0 = -(y0 * z).sum()
        if den0 > 0:
            history.append((-z, y0, den0, -step))
            if len(history) > 15:
                history.pop(0)
            scale = min(2.0, scale * 1.12) if trial == 0 else scale * (0.5**trial)
        p -= step
        x = x - z
        g, value = grad, val
    # Restore exact ray membership and CAR after iterative arithmetic.
    gains = ((aligned * x.view_as(base)).sum(-1) /
             aligned.square().sum(-1).clamp_min(1e-20)).clamp(.651, 1.519)
    traces = (aligned * gains[..., None]).flatten(1)
    x = complete(x, traces)
    if x.abs().max() > 1:
        # Reduce only the affected patch gains to regain feasibility.
        ratio = torch.maximum(traces.abs().amax(0), traces.sum(0).abs() / nr)
        ratio = ratio.view(-1, 200).amax(1).clamp_min(1.)
        traces = (aligned * (gains / ratio).clamp_min(.651)[..., None]).flatten(1)
        lo, hi = -10., 10.
        for _ in range(32):
            shift = (lo + hi) / 2
            x1 = torch.where(obs, traces, (x + shift).clamp(-1, 1))
            pos = x1.sum(0) > 0
            lo, hi = torch.where(pos, lo, shift), torch.where(pos, shift, hi)
        x = x1
    x = x.view_as(raw)
    return x, code(x)
