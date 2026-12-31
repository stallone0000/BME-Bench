"""Wrong Control 3: Decoupled / naive partial solver.
- Direct register-only somatic + raw affinity + raw date (no batch offset)
- Averages ladder without calibration or length regression, ignores recovery, uses raw purity
- Releases whenever naive H >= 5.5 (ignores 6.0 NEG rule and link uncertainty)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def reconcile_decoupled_naive(case: dict):
    depth = np.asarray(case["depth"], dtype=float)
    alt = np.asarray(case["alt"], dtype=float)
    purity = np.clip(np.asarray(case["purity"], dtype=float), 0.01, 0.999)
    day = np.asarray(case["day"], dtype=float)
    affinity = np.asarray(case["affinity"], dtype=float)
    panels = case["panels"]
    candidates = case["candidates"]
    qc = case["qc"]

    T, K, L = depth.shape
    B = T - 1

    prim_id = np.full((B, K, 2), -1, dtype=int)
    prim_call = np.full((B, K, 2), "NA", dtype=object)
    for b in range(B):
        for j in range(2):
            for c in candidates.get(panels[b][j], []):
                if not c.get("family", False) and not c.get("planned", False):
                    r = int(c["row"])
                    prim_id[b, r, j] = int(c["id"])
                    prim_call[b, r, j] = str(c["call"])

    reg_vaf = (alt[0] + 0.5) / (depth[0] + 1.0)
    P = np.zeros((B, K, K), dtype=float)
    Y = np.full((B, K, 2), -1, dtype=int)

    ladder = np.asarray(qc["ladder"], dtype=float)
    bulk = np.asarray(qc["bulk"], dtype=float)

    for b in range(B):
        t = b + 1
        b_vaf = (alt[t] + 0.5) / (depth[t] + 1.0)
        score = np.zeros((K, K), dtype=float)
        for s in range(K):
            for i in range(K):
                # Simple L2 VAF distance
                s_som = -15.0 * float(np.mean((b_vaf[i] - reg_vaf[s]) ** 2))
                s_aff = 2.0 * float(affinity[t * K + i, s])
                s_day = 0.0
                if np.isfinite(day[0, s]) and np.isfinite(day[t, i]):
                    s_day = -0.15 * abs(float(day[t, i] - day[0, s]))
                score[s, i] = s_som + s_aff + s_day

        # Sinkhorn
        m = np.exp(score - score.max())
        for _ in range(30):
            m /= m.sum(axis=1, keepdims=True) + 1e-12
            m /= m.sum(axis=0, keepdims=True) + 1e-12
        P[b] = m

        ri, ci = linear_sum_assignment(-P[b])
        for s, i in zip(ri, ci):
            for j in range(2):
                if prim_call[b, i, j] == "NA" or prim_id[b, i, j] < 0:
                    continue
                # Naive: raw ladder average (no reference subtraction, no slope, no recovery)
                a_est = float(np.mean(ladder[t, i]))
                if np.isfinite(bulk[b, i, j]):
                    a_est = 0.5 * (a_est + float(bulk[b, i, j]))
                h_est = a_est + float(np.log2(purity[t, i]))
                if h_est >= 5.5:
                    Y[b, s, j] = int(prim_id[b, i, j])

    return P, Y
