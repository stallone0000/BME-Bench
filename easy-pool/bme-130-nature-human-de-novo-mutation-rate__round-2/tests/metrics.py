"""Exact quantitative scoring and hard-constraint validation per CONTRACT.md."""

from __future__ import annotations

import math
import numpy as np

METRIC_NAMES = (
    "inheritance",
    "change",
    "event",
    "call_error",
    "rate",
    "recurrence",
)

SCOPE_NAMES = (
    "Separated",
    "Dense",
    "Stable",
    "Unstable",
    "Low clone",
    "High clone",
    "Paired",
    "Dropout",
    "Slow relay",
    "Fast relay",
    "Pooled",
)

# Exact inclusive upper bounds from CONTRACT.md Quantitative gates table.
GATES: dict[str, dict[str, float]] = {
    "Separated":  {"inheritance": 0.10970, "change": 0.07320, "event": 0.05632, "call_error": 0.04162, "rate": 0.01889, "recurrence": 0.07996},
    "Dense":      {"inheritance": 0.10502, "change": 0.07094, "event": 0.05611, "call_error": 0.04093, "rate": 0.01890, "recurrence": 0.07920},
    "Stable":     {"inheritance": 0.10467, "change": 0.07091, "event": 0.05669, "call_error": 0.04156, "rate": 0.01890, "recurrence": 0.08063},
    "Unstable":   {"inheritance": 0.10959, "change": 0.07304, "event": 0.05574, "call_error": 0.04098, "rate": 0.01889, "recurrence": 0.07852},
    "Low clone":  {"inheritance": 0.10318, "change": 0.06923, "event": 0.05321, "call_error": 0.03864, "rate": 0.01847, "recurrence": 0.07104},
    "High clone": {"inheritance": 0.11094, "change": 0.07459, "event": 0.05921, "call_error": 0.04390, "rate": 0.01932, "recurrence": 0.08726},
    "Paired":     {"inheritance": 0.10194, "change": 0.06882, "event": 0.04581, "call_error": 0.03397, "rate": 0.01685, "recurrence": 0.07180},
    "Dropout":    {"inheritance": 0.11214, "change": 0.07501, "event": 0.06654, "call_error": 0.04853, "rate": 0.02073, "recurrence": 0.08662},
    "Slow relay": {"inheritance": 0.10844, "change": 0.07287, "event": 0.05829, "call_error": 0.04283, "rate": 0.01928, "recurrence": 0.08130},
    "Fast relay": {"inheritance": 0.10587, "change": 0.07108, "event": 0.05416, "call_error": 0.03973, "rate": 0.01851, "recurrence": 0.07782},
    "Pooled":     {"inheritance": 0.10719, "change": 0.07200, "event": 0.05621, "call_error": 0.04127, "rate": 0.01890, "recurrence": 0.07958},
}

FACTOR_TO_SCOPE = (
    ("Separated", "Dense"),
    ("Stable", "Unstable"),
    ("Low clone", "High clone"),
    ("Paired", "Dropout"),
    ("Slow relay", "Fast relay"),
)


def validate_outputs(
    origin: np.ndarray,
    interval: np.ndarray,
    event: np.ndarray,
    valid: np.ndarray,
    T: int,
    N: int,
) -> str | None:
    """Validate all hard output constraints from CONTRACT.md. Returns error or None."""
    for name, arr, shape in (
        ("origin", origin, (T, N, 2)),
        ("interval", interval, (T, N, 2)),
        ("event", event, (T, N, 13)),
    ):
        if not isinstance(arr, np.ndarray) or arr.dtype != np.float64:
            return f"{name} must be float64 ndarray"
        if arr.shape != shape:
            return f"{name} shape {arr.shape} != {shape}"
        if not np.isfinite(arr).all():
            return f"{name} contains non-finite values"
        if arr.min() < 0.0 or arr.max() > 1.0:
            return f"{name} outside [0, 1]: [{arr.min()}, {arr.max()}]"

    if np.any(interval[0] != 0.0):
        return "interval[0] must be identically zero"

    if T > 1:
        a = origin[:-1]
        b = origin[1:]
        d = interval[1:]
        lo = np.abs(a - b)
        hi = 1.0 - np.abs(a + b - 1.0)
        if np.any(d < lo - 1e-7) or np.any(d > hi + 1e-7):
            return "interval incompatible with consecutive origin probabilities"

    if np.max(np.abs(event.sum(axis=-1) - 1.0)) > 1e-7:
        return "event probabilities do not sum to 1 within 1e-7"

    inv = ~valid
    if np.any(inv):
        if np.any(event[inv, 0] != 1.0) or np.any(event[inv, 1:] != 0.0):
            return "invalid trios must return exact (1, 0, ..., 0)"

    return None


class ScopeAccumulator:
    """Exact numerator/denominator accumulator for one scope."""

    def __init__(self) -> None:
        self.inh_num = 0.0
        self.chg_num = 0.0
        self.w_den = 0.0

        self.ev_num = 0.0
        self.call_C = 0
        self.call_E = 0
        self.call_H = 0
        self.val_den = 0

        self.rate_num = 0.0
        self.rate_den = 0

        self.rec_num = 0.0
        self.rec_den = 0

        self.n_chrom = 0

    def add_panel_stats(self, stats: dict[str, float | int]) -> None:
        self.inh_num += stats["inh_num"]
        self.chg_num += stats["chg_num"]
        self.w_den += stats["w_den"]
        self.ev_num += stats["ev_num"]
        self.call_C += stats["call_C"]
        self.call_E += stats["call_E"]
        self.call_H += stats["call_H"]
        self.val_den += stats["val_den"]
        self.rate_num += stats["rate_num"]
        self.rate_den += stats["rate_den"]
        self.rec_num += stats["rec_num"]
        self.rec_den += stats["rec_den"]
        self.n_chrom += 1

    def finalize(self) -> dict[str, float]:
        if self.w_den <= 0 or self.val_den <= 0 or self.rate_den <= 0 or self.rec_den <= 0:
            return {m: float("nan") for m in METRIC_NAMES}
        return {
            "inheritance": math.sqrt(self.inh_num / self.w_den),
            "change": math.sqrt(self.chg_num / self.w_den),
            "event": self.ev_num / self.val_den,
            "call_error": (self.call_C + self.call_E - 2 * self.call_H) / self.val_den,
            "rate": math.sqrt(self.rate_num / self.rate_den),
            "recurrence": math.sqrt(self.rec_num / self.rec_den),
        }


def compute_panel_stats(
    origin: np.ndarray,
    interval: np.ndarray,
    event: np.ndarray,
    meta: dict,
) -> dict[str, float | int]:
    """Compute exact raw numerators and denominators for one chromosome."""
    D = meta["D"]  # (T, N, 2), canonical index: 0=A/C, 1=B/D
    E_true = meta["E"]  # (T, N), 0..12
    focus = meta["focus"]  # (T,)
    valid = meta["valid"]  # (T, N)
    unit = meta["unit"]  # (T,)
    candidate = meta["candidate"]  # (T,)
    T, N = E_true.shape

    # 1 & 2. Inheritance & Change over intervals t=1..T-1, all children and sides
    # Bit 1 denotes A or C (i.e., D == 0).
    ac = (D == 0).astype(np.int64)
    y0 = ac[:-1]  # (T-1, N, 2)
    y1 = ac[1:]   # (T-1, N, 2)
    chg_true = (y0 != y1).astype(np.float64)

    a = origin[:-1]
    b = origin[1:]
    d = interval[1:]

    # Interval weights: 8 if focus[t-1] == j or focus[t] == j, else 1 (both sides)
    j_idx = np.arange(N)[None, :]
    nom = (focus[:-1, None] == j_idx) | (focus[1:, None] == j_idx)
    w = np.where(nom, 8.0, 1.0)[:, :, None]  # (T-1, N, 1)

    q00 = 0.5 * (2.0 - a - b - d)
    q01 = 0.5 * (b - a + d)
    q10 = 0.5 * (a - b + d)
    q11 = 0.5 * (a + b - d)
    true_idx = 2 * y0 + y1

    sq_err_inh = (
        (q00 - (true_idx == 0)) ** 2
        + (q01 - (true_idx == 1)) ** 2
        + (q10 - (true_idx == 2)) ** 2
        + (q11 - (true_idx == 3)) ** 2
    )
    inh_num = float(np.sum(w * sq_err_inh))
    chg_num = float(np.sum(w * ((d - chg_true) ** 2)))
    w_den = float(np.sum(w) * 2.0)  # broadcast over 2 sides

    # 3 & 4. Event Brier and Call error over valid pairs
    val_mask = valid
    val_den = int(np.sum(val_mask))
    ev_num = 0.0
    call_C = 0
    call_E = 0
    call_H = 0
    if val_den > 0:
        ev_v = event[val_mask]  # (V, 13)
        et_v = E_true[val_mask].astype(np.int64)  # (V,)
        onehot = np.zeros_like(ev_v)
        onehot[np.arange(val_den), et_v] = 1.0
        ev_num = float(np.sum((ev_v - onehot) ** 2))

        nz = ev_v[:, 1:]  # classes 1..12
        best_rel = np.argmax(nz, axis=1)  # smallest maximizing index on ties
        best_prob = nz[np.arange(val_den), best_rel]
        pos_call = best_prob >= 0.5
        called_cls = best_rel + 1

        call_C = int(np.sum(pos_call))
        call_E = int(np.sum(et_v > 0))
        call_H = int(np.sum(pos_call & (called_cls == et_v)))

    # 5. Rate: grouped by (chromosome, child, motif band in {1-2, 3-6, 7-10})
    band = np.where(unit <= 2, 0, np.where(unit <= 6, 1, 2))
    rate_num = 0.0
    rate_den = 0
    for j in range(N):
        vj = val_mask[:, j]
        if not np.any(vj):
            continue
        for b_id in (0, 1, 2):
            m = vj & (band == b_id)
            V = int(np.sum(m))
            if V == 0:
                continue
            E_cnt = float(np.sum(E_true[m, j] > 0))
            P_sum = float(np.sum(1.0 - event[m, j, 0]))
            rate_num += ((P_sum - E_cnt) ** 2) / (4.0 * V)
            rate_den += V

    # 6. Recurrence: per row with V > 0 valid children
    rec_num = 0.0
    rec_den = 0
    row_V = np.sum(val_mask, axis=1)
    active_rows = np.flatnonzero(row_V > 0)
    for t in active_rows:
        V = int(row_V[t])
        cand = int(candidate[t])
        m = val_mask[t]
        P_sum = float(np.sum(event[t, m, cand]))
        E_cnt = float(np.sum(E_true[t, m] == cand))
        rec_num += ((P_sum - E_cnt) ** 2) / V
        rec_den += V

    return {
        "inh_num": inh_num,
        "chg_num": chg_num,
        "w_den": w_den,
        "ev_num": ev_num,
        "call_C": call_C,
        "call_E": call_E,
        "call_H": call_H,
        "val_den": val_den,
        "rate_num": rate_num,
        "rate_den": rate_den,
        "rec_num": rec_num,
        "rec_den": rec_den,
    }


def evaluate_all_scopes(
    panel_stats_list: list[tuple[tuple[int, int, int, int, int], dict[str, float | int]]],
) -> dict[str, dict[str, float]]:
    """Aggregate panel statistics into all 10 factor levels and Pooled."""
    accs = {name: ScopeAccumulator() for name in SCOPE_NAMES}
    for factors, stats in panel_stats_list:
        accs["Pooled"].add_panel_stats(stats)
        for f_idx, f_val in enumerate(factors):
            accs[FACTOR_TO_SCOPE[f_idx][f_val]].add_panel_stats(stats)
    return {name: accs[name].finalize() for name in SCOPE_NAMES}
