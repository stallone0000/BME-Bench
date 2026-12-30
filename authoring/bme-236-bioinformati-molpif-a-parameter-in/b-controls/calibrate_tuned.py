import ctypes, os, time
import numpy as np
from scipy.optimize import linear_sum_assignment

from explore_pareto import compute_contacts, exact_dp, case_targets, eval_ensemble, solve_with_weights
from explore_real_mols import run_sa
from calibrate_12groups import CACHE_HEAVY, CACHE_H, gen_case

GROUPS_V2 = [
    ("G01_core_balanced",        CACHE_HEAVY, dict(N_range=(6, 10), H_range=(2, 3), P_range=(8, 16), t_range=(0.10, 0.22), scale_range=(1.8, 3.0), torsion_deg=16)),
    ("G02_large_n_stress",       CACHE_HEAVY, dict(N_range=(11, 14), H_range=(2, 4), P_range=(10, 18), t_range=(0.08, 0.20), scale_range=(2.0, 3.2), torsion_deg=15)),
    ("G03_multipose_torsion",    CACHE_HEAVY, dict(N_range=(6, 10), H_range=(4, 5), P_range=(10, 18), t_range=(0.09, 0.21), scale_range=(1.8, 3.0), torsion_deg=16, prior_alpha=1.5)),
    ("G04_single_pose_graph",    CACHE_HEAVY, dict(N_range=(6, 12), H_range=(1, 1), P_range=(6, 16), t_range=(0.08, 0.22), scale_range=(1.8, 3.2), torsion_deg=0)),
    ("G05_disconnected_sites",   CACHE_HEAVY, dict(N_range=(6, 11), H_range=(2, 3), P_range=(8, 16), t_range=(0.10, 0.22), scale_range=(2.0, 3.2), mask_mode="disconnected", torsion_deg=12)),
    ("G06_high_noise_early_t",   CACHE_HEAVY, dict(N_range=(6, 10), H_range=(2, 4), P_range=(8, 16), t_range=(0.04, 0.09), scale_range=(1.5, 2.2), torsion_deg=15)),
    ("G07_late_t_tiny_simplex",  CACHE_HEAVY, dict(N_range=(6, 11), H_range=(2, 3), P_range=(8, 16), t_range=(0.22, 0.32), scale_range=(2.8, 4.0), torsion_deg=14)),
    ("G08_dense_pocket",         CACHE_HEAVY, dict(N_range=(6, 10), H_range=(2, 4), P_range=(18, 24), t_range=(0.10, 0.22), scale_range=(1.8, 3.0), torsion_deg=15, pocket_radii=(2.6, 4.8))),
    ("G09_sparse_pocket",        CACHE_HEAVY, dict(N_range=(6, 10), H_range=(2, 4), P_range=(1, 4), t_range=(0.10, 0.22), scale_range=(1.8, 3.0), torsion_deg=15, pocket_radii=(2.8, 4.5))),
    ("G10_explicit_h_large_L",   CACHE_H,     dict(N_range=(6, 10), H_range=(2, 3), P_range=(8, 16), t_range=(0.10, 0.22), scale_range=(2.0, 3.2), torsion_deg=14, min_L=35)),
    ("G11_internal_ring_core",   CACHE_HEAVY, dict(N_range=(6, 10), H_range=(2, 3), P_range=(8, 16), t_range=(0.10, 0.22), scale_range=(1.8, 3.0), mask_mode="internal", torsion_deg=14)),
    ("G12_extreme_frames_edges", CACHE_HEAVY, dict(N_range=(6, 11), H_range=(2, 5), P_range=(4, 24), t_range=(0.07, 0.26), scale_range=(1.6, 3.8), torsion_deg=14, prior_alpha=1.0, frame_shift=70.0)),
]

w = (1/0.00621, 1/0.0485, 1/0.0382, 1/0.01515)
rng = np.random.default_rng(20261231)
sa_means = []
two_means = []
greedy_means = []
for gname, pool, kw in GROUPS_V2:
    es_sa, es_2, es_g = [], [], []
    for k in range(42):
        c = gen_case(rng, pool, **kw)
        con = compute_contacts(c["xyz"], c["pocket"])
        m, b, _ = exact_dp(c)
        tgt = case_targets(c, con, m, b)
        # 1. Greedy marginal matching (NO local search)
        H, N, _ = m.shape
        pose_p = m.sum((1, 2)) / N
        raw = pose_p * 8.0; counts = np.floor(raw).astype(int)
        rem = 8 - counts.sum()
        if rem > 0: counts[np.argsort(-(raw - counts))[:rem]] += 1
        gp = np.repeat(np.arange(H), counts)
        rm = m.copy() * 8.0; gl = np.zeros((8, N), dtype=int)
        for s in range(8):
            _, col = linear_sum_assignment(-rm[gp[s]] - 0.1 * rm.sum(0))
            gl[s] = col
            for i in range(N): rm[gp[s], i, col[i]] -= 1.0
        es_g.append(eval_ensemble(gp, gl, tgt))
        # 2. Single-start 2-opt
        es_2.append(solve_with_weights(c, con, m, b, w))
        # 3. SA40k (2 restarts)
        es_sa.append(run_sa(c, con, m, b, w, steps=40000, restarts=2))
    m_sa, m_2, m_g = np.mean(es_sa, 0), np.mean(es_2, 0), np.mean(es_g, 0)
    sa_means.append(m_sa); two_means.append(m_2); greedy_means.append(m_g)
    ok_sa = (m_sa[0]<=0.00875 and m_sa[1]<=0.0625 and m_sa[2]<=0.0458 and m_sa[3]<=0.01875)
    print(f"{gname:24s} | SA: X={m_sa[0]:.5f} Y={m_sa[1]:.5f} B={m_sa[2]:.5f} R={m_sa[3]:.5f} ({'OK' if ok_sa else 'FAIL'}) | 2opt: X={m_2[0]:.5f} Y={m_2[1]:.5f} B={m_2[2]:.5f} R={m_2[3]:.5f}")

for label, arr in [("SA40k-2r", sa_means), ("2opt-1s", two_means), ("Greedy", greedy_means)]:
    p = np.mean(arr, 0)
    mx = np.max(arr, 0)
    print(f"\n{label:10s} POOLED: X={p[0]:.5f} ({(1-p[0]/0.00621)*100:+.1f}%) Y={p[1]:.5f} ({(1-p[1]/0.0485)*100:+.1f}%) B={p[2]:.5f} ({(1-p[2]/0.0382)*100:+.1f}%) R={p[3]:.5f} ({(1-p[3]/0.01515)*100:+.1f}%)")
    print(f"{label:10s} MAXGRP: X={mx[0]:.5f} ({(1-mx[0]/0.00875)*100:+.1f}%) Y={mx[1]:.5f} ({(1-mx[1]/0.0625)*100:+.1f}%) B={mx[2]:.5f} ({(1-mx[2]/0.0458)*100:+.1f}%) R={mx[3]:.5f} ({(1-mx[3]/0.01875)*100:+.1f}%)")
