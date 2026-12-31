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
    return x, code(x)
