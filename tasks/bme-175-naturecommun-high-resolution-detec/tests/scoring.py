"""Exact CONTRACT.md structural validator and accuracy scorer."""
from collections import defaultdict
import numpy as np

STATES = np.array(
    [[1, 0], [1, 1], [2, 0], [2, 1], [3, 0], [2, 2], [3, 1]],
    dtype=np.int64,
)
PAIR_TO_IDX = {(int(r[0]), int(r[1])): i for i, r in enumerate(STATES)}
BG_IDX = 1

POOLED_LIMITS = {
    "private_miss": 0.1560,
    "shared_miss": 0.0294,
    "false_discovery": 0.0480,
    "altered_bin_error": 0.0265,
    "breakpoint_error": 0.1495,
}

REGIME_LIMITS = {
    "private_miss": 0.2380,
    "shared_miss": 0.0820,
    "false_discovery": 0.0775,
    "altered_bin_error": 0.0540,
    "breakpoint_error": 0.2010,
}


def validate_runs_and_decode(runs, n_cells: int, n_bins: int):
    """Validate maximal runs against CONTRACT.md and decode to (state_mat, pred_events).

    Raises ValueError on any structural violation.
    """
    if not isinstance(runs, np.ndarray):
        raise ValueError(f"expected numpy.ndarray, got {type(runs).__name__}")
    if runs.ndim != 2 or runs.shape[1] != 5:
        raise ValueError(f"invalid runs shape: {runs.shape}")
    if runs.dtype.kind not in ("i", "u"):
        raise ValueError(f"invalid runs dtype: {runs.dtype}")
    if len(runs) == 0:
        raise ValueError("empty runs array")

    state_mat = np.full((n_cells, n_bins), -1, dtype=np.int64)
    pred_events = []  # (cell, start, end, major, minor)

    expected_cell = 0
    expected_start = 0
    prev_idx = -1

    # Convert to Python ints via list for fast exact checking
    rows = runs.tolist()
    for row_i, (cell, start, end, maj, mn) in enumerate(rows):
        pair = (maj, mn)
        if pair not in PAIR_TO_IDX:
            raise ValueError(f"row {row_i}: illegal state pair {pair}")
        st_idx = PAIR_TO_IDX[pair]

        if cell != expected_cell:
            raise ValueError(
                f"row {row_i}: expected cell {expected_cell}, got {cell} "
                f"(expected_start={expected_start})"
            )
        if start != expected_start:
            raise ValueError(
                f"row {row_i}: cell {cell} gap/overlap: expected start {expected_start}, got {start}"
            )
        if end < start or end >= n_bins:
            raise ValueError(
                f"row {row_i}: cell {cell} invalid inclusive bounds [{start}, {end}] for M={n_bins}"
            )

        # Adjacent runs in same cell must have distinct states (maximal runs)
        if start > 0 and st_idx == prev_idx:
            raise ValueError(
                f"row {row_i}: cell {cell} non-maximal adjacent identical runs at bin {start}"
            )

        # Mandatory event restrictions:
        # 1) Every altered run has length >= 3 bins
        # 2) Distinct events in a cell have >= 1 background bin between them
        if st_idx != BG_IDX:
            length = end - start + 1
            if length < 3:
                raise ValueError(
                    f"row {row_i}: cell {cell} altered run [{start},{end}] pair={pair} "
                    f"has length {length} < 3"
                )
            if start > 0 and prev_idx != BG_IDX:
                raise ValueError(
                    f"row {row_i}: cell {cell} adjacent distinct altered runs without "
                    f"intervening background bin at {start}"
                )
            pred_events.append((cell, start, end, maj, mn))

        state_mat[cell, start : end + 1] = st_idx
        prev_idx = st_idx
        if end == n_bins - 1:
            expected_cell += 1
            expected_start = 0
            prev_idx = -1
        else:
            expected_start = end + 1

    if expected_cell != n_cells or expected_start != 0:
        raise ValueError(
            f"incomplete tiling: finished at cell={expected_cell}, start={expected_start} "
            f"(expected cell={n_cells}, start=0)"
        )
    return state_mat, pred_events


def score_panel(
    pred_state_mat: np.ndarray,
    pred_events: list,
    true_state_mat: np.ndarray,
    true_events: list,
) -> dict:
    """Compute exact CONTRACT.md numerator/denominator counts for one panel."""
    # Group predicted and true events by (cell, major, minor)
    pred_by_key = defaultdict(list)
    for idx_p, (c, s, e, maj, mn) in enumerate(pred_events):
        pred_by_key[(c, maj, mn)].append((idx_p, s, e))

    true_by_key = defaultdict(list)
    for idx_t, (c, s, e, maj, mn, is_shared) in enumerate(true_events):
        true_by_key[(c, maj, mn)].append((idx_t, s, e, is_shared))

    matched_true = np.zeros(len(true_events), dtype=bool)
    matched_pred = np.zeros(len(pred_events), dtype=bool)

    for key, t_list in true_by_key.items():
        p_list = pred_by_key.get(key)
        if not p_list:
            continue
        for idx_t, ts, te, _ in t_list:
            for idx_p, ps, pe in p_list:
                inter_s = ts if ts > ps else ps
                inter_e = te if te < pe else pe
                if inter_e < inter_s:
                    continue
                inter = inter_e - inter_s + 1
                union = (te - ts + 1) + (pe - ps + 1) - inter
                # Exact IoU >= 3/5 check without float rounding ambiguity
                if 5 * inter >= 3 * union:
                    assert not matched_true[idx_t], "Multiple pred matches for one truth event"
                    assert not matched_pred[idx_p], "Multiple truth matches for one pred event"
                    matched_true[idx_t] = True
                    matched_pred[idx_p] = True

    priv_den = 0
    priv_num = 0
    shar_den = 0
    shar_num = 0
    for idx_t, (_, _, _, _, _, is_shared) in enumerate(true_events):
        if is_shared:
            shar_den += 1
            if not matched_true[idx_t]:
                shar_num += 1
        else:
            priv_den += 1
            if not matched_true[idx_t]:
                priv_num += 1

    fdr_den = len(pred_events)
    fdr_num = int(np.sum(~matched_pred))

    true_alt_mask = true_state_mat != BG_IDX
    alt_bin_den = int(np.sum(true_alt_mask))
    alt_bin_num = int(np.sum(true_alt_mask & (pred_state_mat != true_state_mat)))

    pred_bp = pred_state_mat[:, 1:] != pred_state_mat[:, :-1]
    true_bp = true_state_mat[:, 1:] != true_state_mat[:, :-1]
    bp_num = int(np.sum(pred_bp ^ true_bp))
    bp_den = int(np.sum(pred_bp) + np.sum(true_bp))

    return {
        "private_miss": [priv_num, priv_den],
        "shared_miss": [shar_num, shar_den],
        "false_discovery": [fdr_num, fdr_den],
        "altered_bin_error": [alt_bin_num, alt_bin_den],
        "breakpoint_error": [bp_num, bp_den],
    }


def aggregate_metrics(panel_counts_list: list) -> dict:
    """Sum numerators and denominators separately and compute exact ratios (0/0 -> 0.0)."""
    keys = list(POOLED_LIMITS.keys())
    out = {}
    for k in keys:
        num = sum(int(pc[k][0]) for pc in panel_counts_list)
        den = sum(int(pc[k][1]) for pc in panel_counts_list)
        rate = (num / den) if den > 0 else 0.0
        out[k] = {"num": num, "den": den, "rate": rate}
    return out


def check_limits(metrics: dict, limits: dict) -> dict:
    """Check inclusive limits before rounding and report headroom."""
    res = {}
    for k, lim in limits.items():
        val = metrics[k]["rate"]
        passed = bool(val <= lim)
        headroom_pct = ((lim - val) / lim * 100.0) if lim > 0 else 0.0
        res[k] = {
            "rate": val,
            "limit": lim,
            "num": metrics[k]["num"],
            "den": metrics[k]["den"],
            "pass": passed,
            "headroom_pct": round(headroom_pct, 2),
        }
    return res
