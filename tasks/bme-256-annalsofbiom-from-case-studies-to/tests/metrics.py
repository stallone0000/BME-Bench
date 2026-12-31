"""Exact CONTRACT.md hard gates, 6-metric scorer, and 12-regime aggregator."""
import math
import numpy as np

POOLED_LIMITS = {
    "field": 9.04,
    "transport": 2.10,
    "jet": 20.0,
    "shear": 0.01402,
    "oscillation": 0.00918,
    "continuity": 0.760,
}

WORST_REGIME_LIMITS = {
    "B_field_jet": 1.28,
    "B_transport_continuity": 1.22,
    "B_shear_oscillation": 1.23,
    "median_shear": 0.0178,
    "median_oscillation": 0.0125,
}

METRIC_KEYS = ("field", "transport", "jet", "shear", "oscillation", "continuity")


def grid_geometry(N, Z, spacing, radius):
    d, dy, h = float(spacing[0]), float(spacing[1]), float(spacing[2])
    assert abs(d - dy) < 1e-12, "Transverse spacings must be equal"
    coords_1d = (np.arange(N, dtype=np.float64) - (N - 1) / 2.0) * d
    X, Y = np.meshgrid(coords_1d, coords_1d, indexing="ij")
    r = np.hypot(X, Y)
    R = float(radius)
    lumen = r < R
    outside = r >= R
    shell = (r >= R - 0.9 * d) & (r < R)
    cont_xy = r[1:-1, 1:-1] < (R - d)
    return {
        "d": d,
        "h": h,
        "R": R,
        "X": X,
        "Y": Y,
        "r": r,
        "lumen": lumen,
        "outside": outside,
        "shell": shell,
        "cont_xy": cont_xy,
    }


def check_hard_gates(V, expected_shape, spacing, radius):
    """Return list of hard-gate violation strings (empty if all pass)."""
    errs = []
    if type(V) is not np.ndarray:
        errs.append(f"type={type(V).__name__} is not exact np.ndarray")
        return errs
    if tuple(V.shape) != tuple(expected_shape):
        errs.append(f"shape={V.shape} != expected {expected_shape}")
        return errs
    if V.dtype not in (np.dtype("float32"), np.dtype("float64")) or not V.dtype.isnative:
        errs.append(f"invalid dtype={V.dtype!r} (byteorder={V.dtype.byteorder!r})")
        return errs
    if not np.isfinite(V).all():
        errs.append("non-finite values detected")
        return errs
    geom = grid_geometry(expected_shape[0], expected_shape[2], spacing, radius)
    outside = geom["outside"]
    if np.any(V[outside] != 0.0):
        max_out = float(np.max(np.abs(V[outside])))
        errs.append(f"non-zero outside lumen r>=R (max_abs={max_out:.6g})")
    Vf = V.astype(np.float64, copy=False)
    max_speed = float(np.max(np.linalg.norm(Vf, axis=-1)))
    if max_speed > 3000.0:
        errs.append(f"max speed {max_speed:.3f} > 3000.0 mm/s")
    return errs


def _shear_and_osi(W, geom):
    shell = geom["shell"]
    r_s = geom["r"][shell]
    nx = geom["X"][shell] / r_s
    ny = geom["Y"][shell] / r_s
    denom = np.maximum(geom["R"] - r_s, 0.12 * geom["d"])

    ws = W[shell]  # (M_xy, Z, T, 3)
    dot = nx[:, None, None] * ws[..., 0] + ny[:, None, None] * ws[..., 1]
    wt = ws.copy()
    wt[..., 0] -= nx[:, None, None] * dot
    wt[..., 1] -= ny[:, None, None] * dot
    tau = 0.004 * wt / denom[:, None, None, None]  # Pa

    tau_norm = np.linalg.norm(tau, axis=-1)  # (M_xy, Z, T)
    A = np.mean(tau_norm, axis=2)  # (M_xy, Z)
    mean_tau = np.mean(tau, axis=2)  # (M_xy, Z, 3)
    O = 0.5 * (1.0 - np.linalg.norm(mean_tau, axis=-1) / np.maximum(A, 1e-12))
    return A, O


def score_scan(V, U, spacing, radius):
    """Compute all 6 CONTRACT.md metrics in float64."""
    Vf = np.asarray(V, dtype=np.float64)
    Uf = np.asarray(U, dtype=np.float64)
    N, _, Z, T, _ = Uf.shape
    geom = grid_geometry(N, Z, spacing, radius)
    d, h = geom["d"], geom["h"]
    lumen = geom["lumen"]

    E = Vf - Uf

    # 1. Field: mean ||E|| over lumen (all slices & frames)
    field = float(np.mean(np.linalg.norm(E[lumen], axis=-1)))

    # 2. Transport: RMS over (k, l) of (d^2/1000) * sum_{lumen} E_z
    ez_sum = np.sum(E[lumen][..., 2], axis=0)  # (Z, T)
    transport = float(np.sqrt(np.mean(((d * d / 1000.0) * ez_sum) ** 2)))

    # 3. Jet: mean ||E|| where U_z >= 95th percentile of lumen U_z (linear interp, include ties)
    uz_lumen = Uf[lumen][..., 2].ravel()
    p95 = float(np.percentile(uz_lumen, 95.0, method="linear"))
    E_lumen = E[lumen]  # (M_xy, Z, T, 3)
    U_lumen_z = Uf[lumen][..., 2]  # (M_xy, Z, T)
    jet_sel = U_lumen_z >= p95
    jet = float(np.mean(np.linalg.norm(E_lumen[jet_sel], axis=-1)))

    # 4 & 5. Shear and Oscillation over shell voxels (all slices)
    A_U, O_U = _shear_and_osi(Uf, geom)
    A_V, O_V = _shear_and_osi(Vf, geom)
    shear = float(np.sqrt(np.mean((A_V - A_U) ** 2)))
    oscillation = float(np.sqrt(np.mean((O_V - O_U) ** 2)))

    # 6. Continuity: RMS of discrete div(E) at r < R - d and k=1..Z-2, all frames
    divE = (
        (E[2:, 1:-1, 1:-1, :, 0] - E[:-2, 1:-1, 1:-1, :, 0]) / (2.0 * d)
        + (E[1:-1, 2:, 1:-1, :, 1] - E[1:-1, :-2, 1:-1, :, 1]) / (2.0 * d)
        + (E[1:-1, 1:-1, 2:, :, 2] - E[1:-1, 1:-1, :-2, :, 2]) / (2.0 * h)
    )
    continuity = float(np.sqrt(np.mean(divE[geom["cont_xy"]] ** 2)))

    return {
        "field": field,
        "transport": transport,
        "jet": jet,
        "shear": shear,
        "oscillation": oscillation,
        "continuity": continuity,
    }


def _median_of_8(vals):
    s = sorted(float(v) for v in vals)
    assert len(s) == 8, f"Expected 8 scans per regime, got {len(s)}"
    return 0.5 * (s[3] + s[4])


def _B(a, b):
    return math.sqrt(0.5 * (a * a + b * b))


def aggregate_regimes(regime_scores):
    """
    regime_scores: dict[regime_name -> list[8 scan metric dicts]]
    Returns full summary including pooled, per-regime stats, worst-regime, and pass/fail booleans.
    """
    assert len(regime_scores) == 12, f"Expected 12 regimes, got {len(regime_scores)}"
    per_regime = {}
    for rname, scans in regime_scores.items():
        assert len(scans) == 8, f"Regime {rname} has {len(scans)} scans != 8"
        means = {m: float(np.mean([s[m] for s in scans])) for m in METRIC_KEYS}
        norm = {m: means[m] / POOLED_LIMITS[m] for m in METRIC_KEYS}
        stats = {
            "B_field_jet": _B(norm["field"], norm["jet"]),
            "B_transport_continuity": _B(norm["transport"], norm["continuity"]),
            "B_shear_oscillation": _B(norm["shear"], norm["oscillation"]),
            "median_shear": _median_of_8([s["shear"] for s in scans]),
            "median_oscillation": _median_of_8([s["oscillation"] for s in scans]),
        }
        checks = {k: bool(stats[k] <= WORST_REGIME_LIMITS[k]) for k in WORST_REGIME_LIMITS}
        per_regime[rname] = {
            "means": means,
            "normalized": norm,
            "regime_stats": stats,
            "checks": checks,
            "passed": all(checks.values()),
        }

    pooled = {
        m: float(np.mean([per_regime[r]["means"][m] for r in per_regime]))
        for m in METRIC_KEYS
    }
    pooled_checks = {m: bool(pooled[m] <= POOLED_LIMITS[m]) for m in METRIC_KEYS}
    pooled_headroom = {
        m: (POOLED_LIMITS[m] - pooled[m]) / POOLED_LIMITS[m] for m in METRIC_KEYS
    }

    worst_regime = {}
    worst_regime_checks = {}
    worst_regime_headroom = {}
    for k, lim in WORST_REGIME_LIMITS.items():
        worst_r = max(per_regime.keys(), key=lambda r: per_regime[r]["regime_stats"][k])
        val = per_regime[worst_r]["regime_stats"][k]
        worst_regime[k] = {"value": val, "limit": lim, "regime": worst_r}
        worst_regime_checks[k] = bool(val <= lim)
        worst_regime_headroom[k] = (lim - val) / lim

    all_passed = all(pooled_checks.values()) and all(worst_regime_checks.values())
    return {
        "pooled": pooled,
        "pooled_limits": dict(POOLED_LIMITS),
        "pooled_checks": pooled_checks,
        "pooled_headroom": pooled_headroom,
        "worst_regime": worst_regime,
        "worst_regime_checks": worst_regime_checks,
        "worst_regime_headroom": worst_regime_headroom,
        "per_regime": per_regime,
        "all_accuracy_passed": all_passed,
    }
