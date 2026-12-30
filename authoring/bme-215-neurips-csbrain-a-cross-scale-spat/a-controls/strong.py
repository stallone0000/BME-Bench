import torch


def recover(m, raw, lost, field, spectrum, envelope, floor, packet, sigma):
    mask = lost[0].repeat_interleave(200, 1)
    data = raw[0].flatten(1)
    obs = ~mask
    nr = mask.sum(0)

    def fit(x):
        err = (data - x) * obs
        return torch.where(obs, data, x - err.sum(0) / nr)

    def synth(v):
        return field @ (torch.fft.irfft(torch.fft.rfft(v) * spectrum) * envelope)

    def adj(x):
        return torch.fft.irfft(torch.fft.rfft((field.T @ x) * envelope) * spectrum)

    var = floor[0] ** 2

    def precision(x):
        return obs * (x + (obs * x).sum(0) / nr) / var

    def normal(v):
        return v + adj(precision(synth(v)))

    rhs = adj(precision(data))
    v = torch.zeros_like(rhs)
    r = rhs.clone()
    d = r.clone()
    rr = r.square().sum()
    for j in range(360):
        if rr < 1e-7:
            break
        w = normal(d)
        step = rr / (w * d).sum()
        v += step * d
        r -= step * w
        new = r.square().sum()
        d = r + (new / rr) * d
        rr = new
        if rr < 1e-7:
            break

    def code(x):
        return m(x.view_as(raw))[..., : packet.size(-1)]

    x = fit(synth(v)).view_as(raw)
    # Approximate innovation spectrum from the calibrated source mixture
    # with an explicit white noise floor. Fit telemetry robustly.

    psd = (spectrum.square() * envelope.square().mean(1, keepdim=True)).sum(0)
    shape = (0.16 * psd + var).sqrt()

    def estimate():
        u = torch.fft.irfft(torch.fft.rfft(coeff) * shape)
        dx = mask * (u - (mask * u).sum(0) / nr)
        return x + dx.view_as(raw)

    coeff = torch.zeros_like(data, requires_grad=True)
    solver = torch.optim.LBFGS(
        [coeff], max_iter=80, history_size=16, line_search_fn="strong_wolfe"
    )

    def closure():
        solver.zero_grad()
        r = (code(estimate()) - packet) / 0.28
        cost = (
            0.5 * 0.28**2 * torch.log1p(r.square()).sum() + 0.017 * coeff.square().sum()
        )
        cost.backward()
        return cost

    solver.step(closure)
    out = estimate().detach()
    return out, code(out)
