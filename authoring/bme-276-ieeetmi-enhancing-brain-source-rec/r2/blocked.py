from pathlib import Path
import re
r=Path(__file__).resolve().parent
t=r.parents[2]/'tasks'/r.parent.name
p=t/'tests/b_grader.py'
s=(r/'first/dev-tests/b_grader.py').read_text()
s=s.replace('Sparse','Noise').replace('regime_sparse','regime_noise')
i=s.index('# Independent hidden')
j=s.index('MASTER_SEED')
s=s[:i]+'''# Eight acquisition settings crossed with all four within-train stresses.
# Columns are reference scale, cable scale, contact probability, noise interval.
STRESS = {
    "Reference": (1.30, 0.65, 0.35, 0.12, 0.28),
    "Pickup":    (0.70, 1.30, 0.45, 0.15, 0.30),
    "Contact":   (0.75, 0.80, 0.80, 0.15, 0.29),
    "Noise":     (0.60, 0.70, 0.40, 0.24, 0.39),
}
HIDDEN_SESSIONS = [
    dict(id="s0", head="head0.npz", M=61, G=0.42, w_lo=10.5, w_hi=26., t_split=256, lam=0.18),
    dict(id="s1", head="head1.npz", M=61, G=0.42, w_lo=10.5, w_hi=26., t_split=384, lam=0.82),
    dict(id="s2", head="head0.npz", M=60, G=0.45, w_lo=12., w_hi=28., t_split=288, lam=0.34),
    dict(id="s3", head="head1.npz", M=60, G=0.45, w_lo=12., w_hi=28., t_split=352, lam=0.76),
    dict(id="s4", head="head0.npz", M=59, G=0.50, w_lo=10., w_hi=27., t_split=320, lam=0.12),
    dict(id="s5", head="head1.npz", M=59, G=0.50, w_lo=10., w_hi=27., t_split=256, lam=0.88),
    dict(id="s6", head="head0.npz", M=50, G=0.35, w_lo=12., w_hi=30., t_split=352, lam=0.42),
    dict(id="s7", head="head1.npz", M=53, G=0.35, w_lo=12., w_hi=30., t_split=288, lam=0.68),
]

'''+s[j:]
s=s.replace('    nfrac = _stratified_uniform(rng, cfg["nf_lo"], cfg["nf_hi"], B)','''    # Block on both train identity and actual burst status.
    regime = np.empty(B, dtype=np.int64)
    for start in range(0, B, 32):
        for state, count in [(False, 3), (True, 5)]:
            idx = start + np.flatnonzero(active[start:start+32] == state)
            regime[idx] = rng.permutation(np.repeat(np.arange(4), count))
    nfrac = np.empty(B)
    params = list(STRESS.values())
    for group, (_, _, _, lo, hi) in enumerate(params):
        nfrac[regime == group] = _stratified_uniform(rng, lo, hi, B//4)''')
s=s.replace('        u = rng.normal()', '        R, C, prob, _, _ = params[regime[t]]\n        u = rng.normal()').replace('cfg["p_fault"]','prob').replace('cfg["R"]','R').replace('cfg["C"]','C')
s=s.replace('        "active": active,','        "regime": regime,\n        "active": active,').replace('"regime": cfg["regime"]','"regime": sess["regime"]')
s=s.replace('L, xyz, active):','L, xyz, active, regime):').replace('truth["active"])','truth["active"], truth["regime"])')
i=s.index('    metrics = {\n        "Current"')
j=s.index('    return True, "ok", metrics',i)
s=s[:i]+'''    def scores(mask):
        return {
            "Current": float(cur[mask].mean()),
            "Quiet": float(fld[mask & ~active].mean()),
            "Transport": float(tr[mask].mean()),
            "Peak": float(peak[mask].mean()),
            "Burst": float(fld[mask & active].mean()),
        }

    metrics = scores(np.ones(B, dtype=bool))
    metrics["min_frob"] = min_f
    metrics["max_frob"] = max_f
    metrics["by_stress"] = {name: scores(regime == i) for i, name in enumerate(STRESS)}
'''+s[j:]
s=s.replace(' for c in HIDDEN_SESSIONS if c["regime"] == regime]', ' for c in HIDDEN_SESSIONS]').replace('session_metrics[sid][k] for sid','session_metrics[sid]["by_stress"][regime][k] for sid')
p.write_text(s)
