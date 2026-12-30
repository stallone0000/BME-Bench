from pathlib import Path
s=Path("repair/before.sh").read_text()
s=s.replace('    return offset','''    # Preserve the gauge even if extrapolation saturates the response.
    offset = np.clip(offset, -8., 8.)
    offset -= offset.mean(0)
    offset /= np.maximum(1., np.max(abs(offset), axis=0)/8.)
    return np.clip(offset, -8., 8.)''')
s=s.replace('    scale = np.linalg.norm(L,axis=1,keepdims=True)','    scale = np.maximum(np.linalg.norm(L,axis=1,keepdims=True), 1e-8)')
s=s.replace('def disentangle(adata, pred, B):','def fields(adata, pred, B):')
s=s.replace('    # Paired niche means','''    return g, f, factors


def disentangle(adata, pred, B):
    g, f, factors = fields(adata, pred, B)
    # Paired niche means''')
s=s.replace('np.linalg.solve(wj@joint,','np.linalg.solve(wj@joint+1e-9*np.eye(joint.shape[1]),').replace('np.linalg.solve(wb@B,','np.linalg.solve(wb@B+1e-9*np.eye(B.shape[1]),')
s=s.replace('        return decompose(adata,adata.X,18,True)','''        pred = decompose(adata, adata.X, 20)
        return np.clip(refine(adata, pred), 0., 40.)''').replace('iters,final=False','iters')
s=s.replace('    pred = np.array([np.nanmedian(x[group==k],0) for k in range(6)])[group]','''    # Coverage is guaranteed only over BOTH slides in at least one niche.
    # Masked medians also handle a completely unmeasured niche.
    measured = np.ma.masked_invalid(x)
    center = np.ma.median(measured, axis=0).filled(20.)
    paired = np.array([np.ma.median(measured[group%3 == k], axis=0).filled(center)
                       for k in range(3)])
    pred = np.array([np.ma.median(measured[group == k], axis=0).filled(paired[k%3])
                     for k in range(6)])[group]''')
s=s[:s.index('    if final:')]+'''    return pred


def refine(adata, pred):
    from coverage_qc import fields
    x = adata.X
    n, p = x.shape
    # Estimate shared expression axes separately from mixture and group means.
    g, f, u = fields(adata, pred, np.empty((p, 0)))
    u /= np.maximum(u.std(0), 1e-6)
    slide = g[:, 3:].sum(1)
    niche = g[:, :3] + g[:, 3:]
    # Common niche deviations, recurrence and niche-specific recurrence.
    Z = np.c_[niche, slide, g[:, 3:], u]
    F = np.c_[f, 1-f.sum(1)]
    beta = np.zeros((p, Z.shape[1]+3))
    beta[:, :3] = pred.mean(0)[:, None]
    # Robust Gauss-Newton. E is the positive per-cell abundance, with the
    # same three components on both slides. The Jacobian consists of their
    # fractional contributions to the predicted abundance.
    for j in range(8):
        E = np.exp2(beta[:, :3].T)
        mix = F@E
        fit = np.log2(mix) + Z@beta[:, 3:].T
        J = F[None, :, :] * E.T[:, None, :] / mix.T[:, :, None]
        design = np.concatenate([J, np.broadcast_to(Z, (p, *Z.shape))], axis=2)
        delta = x-pred if j == 0 else x-fit
        weight = np.isfinite(delta) * np.clip((.77-np.nan_to_num(delta))*5, 0., 1.)
        w = weight.T[:, :, None]*design
        normal = w.transpose(0,2,1) @ design
        target = np.nan_to_num(x-fit).T
        rhs = (w.transpose(0,2,1)@target[:, :, None])[:, :, 0]
        # Softly pool uncommon cell types and borrow across paired niches.
        prior = np.zeros_like(normal)
        prior[:, :3, :3] = .14*(np.eye(3)-1/3)
        penalty = np.r_[np.full(3, 2.), 1., np.full(3, 4.), np.full(8, 1.)]
        if j > 1:
            penalty = .18 + .055/(beta[:, 3:]**2+.035**2)
        idx = np.arange(3, beta.shape[1])
        prior[:, idx, idx] = penalty
        rhs -= (prior@beta[:, :, None])[:, :, 0]
        step = np.linalg.solve(normal+prior+1e-7*np.eye(beta.shape[1]), rhs[:, :, None])
        beta += np.clip(step[:, :, 0], -2., 2.)
    fit = np.log2(F@np.exp2(beta[:, :3].T)) + Z@beta[:, 3:].T
    residual = np.nan_to_num(x-fit)
    clean = residual*np.clip((.69-residual)*5,0.,1.)
    # Subtract expected projection noise from each protein's within-slide
    # variance before retaining spatial structure.
    for s in (0, 1):
        rows = slide == s
        centered = fit[rows]-fit[rows].mean(0)
        var = np.mean(centered**2, axis=0)
        noise = np.mean(np.minimum(clean[rows]**2, .4**2), axis=0)
        gain = np.clip(1-.05*noise/(var+1e-9),0.,1.)
        fit[rows] -= (1-gain)*centered
    return fit + .18*clean
PY
'''
import sys
Path(sys.argv[1]).write_text(s)
