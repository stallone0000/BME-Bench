from pathlib import Path

code = Path("model.py").read_text()
head = code.split("def modes")[0]
Path("strong_competent_baseline/survival.py").write_text(
    code.split("def restore_joint")[0]
    + """
def restore_joint(central, local, x):
    # Joint protocol classification, then expert regressions and robust
    # reconstructions with stream-specific biological and nuisance spaces.
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        c, l, values = (v.reshape(len(v), -1) for v in (central, local, x))
        mu, bio, tech, estimates = panel(c, l)
        d0,d1 = [decode(values, mu, bio, tech, a)[0] for a in estimates]
        # Keep all three branches aligned to the selected version.
        group = d0 < d1
        out = np.empty_like(x)
        for m in range(3):
            sl = slice(m*16, (m+1)*16)
            # Re-express the joint expert in its local biological basis.
            basis = modes(c[:, sl]-mu[sl], .05)
            # Project through central scores using marginal covariances.
            project = np.linalg.pinv(basis) @ bio[sl]
            for take, coef in zip((group,~group), estimates):
                mapped = np.vstack((coef[0,sl], project@coef[1:,sl]))
                _, pred = decode(values[take,sl], mu[sl], basis, tech[sl], mapped)
                out[take,m] = pred
        return np.where(np.isfinite(x), out.clip(-12,12), np.nan)
"""
)
Path("decoupled_or_static/survival.py").write_text(
    head
    + """
def restore(central, local, x):
"""
    + Path("../r0/a-controls/strong_competent_baseline.inc").read_text()
)
Path("standalone_bypass/survival.py").write_text(
    head
    + """
def restore_joint(central, local, x):
    # A standalone multi-output ridge predictor trained on QC pairs.
    a,b,v = [z.reshape(len(z),-1) for z in (local,central,x)]
    med = np.median(a,0)
    a = (a-med).clip(-3.,3.)
    weights = np.linalg.solve(a.T@a + 5*np.eye(a.shape[1]), a.T@(b-b.mean(0)))
    y = b.mean(0)+np.nan_to_num(v-med).clip(-3.,3.)@weights
    return np.where(np.isnan(x), np.nan, y.reshape(x.shape).clip(-12,12))
"""
)
