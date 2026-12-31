from pathlib import Path
p=Path('r1/diag/inverse.py')
s=p.read_text().replace('    costs, proposals = [], []','    costs, proposals, filled = [], [], []')
s=s.replace('        proposals.append(y)','''        proposals.append(y)
        cross = ((power * env[p])[:, None] * field.double()) @ a.T
        cross += floor[0].square() * (torch.eye(19)[:, leads] - 1/19)
        est = torch.einsum("fij,bjf->bif", cross @ inv, x * g.unsqueeze(-1)) @ cos
        filled.append(est.float())''')
s=s[:s.index('    # Resolve')] + '''    # Resolve absolute timing using the nonlinear response to whole-cap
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
''' + s[s.index('    values = torch.stack'):]
p.write_text(s)
