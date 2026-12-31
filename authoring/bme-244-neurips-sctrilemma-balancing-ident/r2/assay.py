from pathlib import Path
import sys
base=Path(sys.argv[1])
p=base/'tests/run_eval.py'
s=p.read_text().replace('SEED_MASTER = 2026123107','SEED_MASTER = 932880117').replace('Independent blind hidden verifier for Paired Panel Recovery','Overlapping lysate pools and frozen posterior intervention').replace('B=24, N=864','B=24, N=576').replace('24, 36, 72, 6','24, 24, 72, 6').replace('>= 70:', '>= 46:')
s=s.replace('    mix = (1.0 - a_true[:, None]) * Y_unshuf + a_true[:, None] * amb[block_unshuf]', '''    # Indexed three-cell pools. Each source is split between its own and
    # the preceding well. Unknown yields are shared between both aliquots.
    nxt = np.roll(np.arange(N).reshape(-1, 3), -1, axis=1).ravel()
    lin_mass = rng.normal(0, 0.24, K)
    log_yield = (lin_mass[lineage_unshuf] + w @ rng.normal(0, 0.10, 3)
                 + rng.normal(0, 0.32 if regime != "Prevalence" else 0.46, N))
    mass = np.exp(log_yield.clip(-1.2, 1.2))
    # A valve offset per sublibrary and a shared condition shift, with
    # individual split noise. No row reveals flow direction or yield.
    shift = rng.choice([-1., 1.]) * (0.63 if regime == "Drift" else 0.29)
    bias = (2 * (np.arange(B) // 2 % 2) - 1) * shift + rng.normal(0, 0.34, B)
    split = sigmoid(bias[block_unshuf] + rng.normal(0, 0.14, N)).clip(0.2, 0.8)
    own = mass * split
    donated = mass * (1 - split)
    assert np.allclose(own + donated, mass)
    share = (own / (own + donated[nxt]))[:, None]
    pooled = share * Y_unshuf + (1 - share) * Y_unshuf[nxt]
    mix = (1.0 - a_true[:, None]) * pooled + a_true[:, None] * amb[block_unshuf]''')
s=s.replace('emp_depths * amb, np.full((B, G), 14.0)','4 * emp_depths * amb, np.full((B, G), 95.0)').replace('std_depths * p_std, np.full((B, G), 18.0)','5 * std_depths * p_std, np.full((B, G), 140.0)').replace('0.0, 0.045, size=N','0.0, 0.032, size=N')
s=s.replace('cfg["amp_sd"], size=N','0.7 * cfg["amp_sd"], size=N').replace('cfg["depth_med"]),','2.6 * cfg["depth_med"]),').replace('180.0, 4500.0','400.0, 8500.0').replace('    theta_gene = rng.uniform','    theta_gene = 2.8 * rng.uniform')
s=s.replace('    # 8. Shuffle cell rows deterministically (CONTRACT.md: "Scored rows are shuffled.")\n    perm = rng.permutation(N)','''    # Keep physical incidence intact when randomizing triplet order.
    perm = np.arange(N).reshape(-1, 3)[rng.permutation(N // 3)].ravel()
    assert np.array_equal(nxt[perm], np.roll(perm.reshape(-1, 3), -1, axis=1).ravel())''')
s=s.replace('    state = float(np.sqrt(np.mean(E_state ** 2)))','''    # Private variation must survive both lineage and pool averaging.
    residual = E.reshape(-1, 3, 24)
    private = residual - residual.mean(axis=1, keepdims=True)
    state = float(np.sqrt(0.5 * np.mean(E_state ** 2) + 0.5 * np.mean(private ** 2)))''')
s=s.replace('    context = float(sum_norms / (N * math.sqrt(24.0)))','''    # Include systematic displacement of the weaker source at each well.
    share = truth["share"]
    weak = np.where(share < 0.5, np.arange(N), np.roll(np.arange(N).reshape(-1, 3), -1, axis=1).ravel())
    weak_context = sum(float(np.linalg.norm(E[weak[group_key == g]].sum(0)))
                       for g in np.unique(group_key))
    context = float((sum_norms + weak_context) / (2 * N * math.sqrt(24.0)))''').replace('"Y": Y_unshuf[perm].astype(np.float64),','"Y": Y_unshuf[perm].astype(np.float64),\n            "share": share[perm, 0],')
p.write_text(s)
