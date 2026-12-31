from pathlib import Path
p=Path('inverse.py')
s=p.read_text()
s=s.replace('    power = spectrum','    bins[0] = 1\n    power = spectrum')
s=s.replace('    return torch.stack(proposals, 1)[score.argmin(0), torch.arange(n)].transpose(0, 1).unsqueeze(0).contiguous()', '''    best = score.argmin(0)
    values = torch.stack(proposals, 1)[best, torch.arange(n)].transpose(0, 1)
    aligned = waves[best, :, torch.arange(n)].transpose(0, 1)
    return values.contiguous(), aligned.contiguous()''')
s=s.replace('    raw = synchronize','    base, aligned = synchronize').replace('data = raw[0].flatten(1)','data = base.flatten(1)')
s=s[:s.index('    def fit')] + s[s.index('    def synth'):]
s=s.replace('    def normal(v):\n        return v + adj(precision(synth(v)))','''    # Marginalize per-lead gain perturbations around the initial estimate.
    # A second-order expansion of -200 log(g) supplies the local curvature.
    y = base.transpose(0, 1)
    count = lost[0].sum(0)
    gram = (y @ y.mT) / count[:, None, None] + torch.diag_embed(y.square().sum(2))
    inv = torch.linalg.inv(gram.double() / var + 210 * torch.eye(19)).float()

    def gain_rhs(x):
        return (y * x.view_as(base).transpose(0, 1)).sum(-1)

    def solve_gain(r):
        return (inv @ r.unsqueeze(-1)).squeeze(-1)

    def observed(g):
        return (base * g.T.unsqueeze(-1)).flatten(1)

    def normal(v):
        h = synth(v)
        delta = solve_gain(gain_rhs(precision(h)))
        return v + adj(precision(h - observed(delta)))''')
s=s[:s.index('    # Conditional scalp')] + '''    def complete(signal, traces):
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

''' + s[s.index('    def code'):]
s=s.replace('range(42)', 'range(52)').replace('0.026','0.016')
s=s[:s.index('    # In a saturated')] + '''    # Restore exact ray membership and CAR after iterative arithmetic.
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
'''
p.write_text(s)
