from pathlib import Path
r=Path(__file__).parent
p=r.parents[2]/'tasks'/r.parent.name/'solution/solve.sh'
s=(r/'first.sh').read_text().replace("mesh = np.linspace(0., end, budget)", """sizes = np.ones(budget-1)
    sizes[:3] = [.15, .42, .76]
    sizes[-9:] = np.linspace(.96, .34, 9)
    mesh = np.r_[0., sizes.cumsum()] * (end/sizes.sum())
    samples = []""")
s=s.replace('if i:\n            if mesh[anchor] < monitor <= u:', '''samples.append((y, logs[:, :, None, None, None]))
        if i >= 2:
            right = mesh[anchor+1]
            if mesh[anchor] < monitor <= right:''').replace('mesh[anchor], u, 6)\n            anchor = i','mesh[anchor], right, 6)\n            anchor += 1')
s=s.replace('    y, h = state\n    final', '''    y, _ = advance(state, mesh[anchor], end, 6)
    # Evaluate the causal convolution at the terminal time using two-sided
    # interpolation of the smooth data and exact Gaussian velocity factors.
    h = torch.zeros_like(mu)
    for i in range(len(mesh)-1):
        if end-mesh[i+1] > 3.5:
            continue
        j = min(max(0, i-2), len(mesh)-6)
        pos, w, basis, _ = rule(mesh[i], mesh[i+1], tuple(mesh[j:j+6]))
        for u, wt, factors in zip(pos, w, basis.T):
            t = 1.006*(1-math.exp(-u))
            q = (1-t)**2 + t*t*variance
            d, z = torch.zeros_like(mu), torch.zeros_like(mu)
            s = torch.zeros_like(samples[0][1])
            for k, coeff in enumerate(factors, start=j):
                d.add_(shifts[k], alpha=float(coeff))
                z.add_(samples[k][0], alpha=float(coeff))
                s.add_(samples[k][1], alpha=float(coeff))
            v = center+(t*variance-(1-t))/q.sqrt()*z + (1-t)*sigma/q*d
            e = (parity(torch.where(mask, line, v))-mu).square()*(-s).exp()
            h.add_(e/(1+e), alpha=float(8*wt*math.exp(8*(u-end))))
    final''')
p.write_text(s)
