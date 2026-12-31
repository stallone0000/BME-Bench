# Modified under Apache-2.0 for dense peak input and paired reconstruction.
from enum import IntEnum
from typing import Any, Literal
import networkx as nx
import numpy as np

class ArteryLevel(IntEnum):
    """Enum of hierarchical levels of arteries considered by pulmonary embolism obstruction scores."""

    ROOT = 1
    MEDIASTINAL = 2
    LOBAR = 3
    SEGMENTAL = 4


def networkx_find_root(graph: nx.DiGraph) -> Any:
    """Find the unique root node (in-degree == 0) in a directed tree.

    Args:
        graph: A directed acyclic graph representing an arborescence where each node has in-degree ≤ 1 and the
            underlying undirected graph is connected.

    Returns:
        Any: The root node of the tree (the only node with in-degree 0).

    Raises:
        ValueError: If no node with in-degree 0 is found.
        ValueError: If more than one node with in-degree 0 is found.
    """
    roots = [node for node, deg in graph.in_degree() if deg == 0]
    if not roots:
        raise ValueError("No root found: graph has no node with in-degree 0.")
    if len(roots) > 1:
        raise ValueError(f"Multiple roots found: {roots}")
    return roots[0]


def qanadli(
    graph: nx.DiGraph,
    partial_obstruction_thresh: float = 0.25,
    total_obstruction_thresh: float = 0.75,
    obstruction_attr: str = "transversal_obstruction_max",
    debug: bool = False,
) -> float | tuple[float, dict[tuple[int, int], str]]:
    """Compute the Qanadli score for a directed graph.

    Args:
        graph: Directed graph representing the arterial tree.
        partial_obstruction_thresh: Transversal obstruction threshold to consider a segment partially obstructed.
        total_obstruction_thresh: Transversal obstruction threshold to consider a segment totally obstructed.
        obstruction_attr: The name of the edge attribute to use for obstruction values.
        debug: If True, return debug information for visualization.

    Returns:
        float or tuple: If debug is False, returns the Qanadli score (float between 0 and 1).
            If debug is True, returns a tuple (score, debug_info).
    """
    # Data structures to save data for each selected edge,
    # mapped by edge (u, v) to facilitate debugging if needed
    descendant_segments_counts: dict[tuple[int, int], int] = {}
    obstructions: dict[tuple[int, int], float] = {}
    debug_info: dict[tuple[int, int], str] = {}

    def _store_edge_data(
        edge: tuple[int, int], obstruction: float, descendant_segments_count: int, level: ArteryLevel
    ) -> None:
        """Store data for a given edge to the data structures used to compute/debug the score."""
        obstructions[edge] = obstruction
        descendant_segments_counts[edge] = descendant_segments_count

        if debug:
            degree = np.digitize(obstruction, [partial_obstruction_thresh, total_obstruction_thresh])
            artery_type = ArteryLevel(level).name
            debug_info[edge] = f"{artery_type[0]}: {obstruction:.2f} (n_seg:{descendant_segments_count}, deg:{degree})"

    def _depth_first_search(node: Any) -> None:
        for child in graph.successors(node):
            edge_attrs = graph.edges[node, child]
            artery_obstruction = edge_attrs[obstruction_attr]
            artery_level = edge_attrs["level"]

            if artery_level <= ArteryLevel.SEGMENTAL:  # Only consider arteries of segmental level or above
                if artery_obstruction > partial_obstruction_thresh:
                    # If artery is obstructed enough:
                    # - Count the whole subtree (number of segmental descendants) as obstructed to the same degree
                    # - Stop recursion
                    descendant_segments_count = _count_terminal_descendants(graph, (node, child), ArteryLevel.SEGMENTAL)
                    _store_edge_data((node, child), artery_obstruction, descendant_segments_count, artery_level)

                elif _is_terminal(graph, (node, child), ArteryLevel.SEGMENTAL):
                    # If artery has no descendants of at least segmental level:
                    # - Count it as one non-obstructed artery
                    # - Stop recursion
                    _store_edge_data((node, child), artery_obstruction, 1, artery_level)

                else:
                    # Recursively visit children
                    _depth_first_search(child)

    _depth_first_search(networkx_find_root(graph))

    # From the lists of obstruction degrees and number of segmental descendants, compute the Qanadli score
    obstructions_vals = list(obstructions.values())
    descendant_segments_counts_vals = list(descendant_segments_counts.values())
    # Discretize obstruction values into degrees: 0 (no obstruction), 1 (partial), 2 (total)
    degrees = np.digitize(obstructions_vals, [partial_obstruction_thresh, total_obstruction_thresh])
    # Compute the Qanadli score as the obstruction degrees weighted by the number of segmental descendants
    weighted_degrees = descendant_segments_counts_vals * degrees
    # Original paper summed the weighted degrees across the landmark arteries, but here we normalize by the maximum
    # possible score (2 * total number of segmental arteries) to get a score between 0 and 1
    score = sum(weighted_degrees) / (2 * sum(descendant_segments_counts_vals))

    if debug:
        return score, debug_info
    return score


def _is_terminal(graph: nx.DiGraph, edge: tuple[int, int], terminal_level: int) -> bool:
    """Check if an edge is terminal, i.e. of defined level at most with no successors of that level at most.

    Args:
        graph: Directed graph representing the arterial tree.
        edge: IDs of the source and destination nodes of the edge to check.
        terminal_level: Level at the end of which descendants are considered terminal.

    Returns:
        True if the edge is terminal, i.e. of defined level at most with no successors of that level at most.
    """
    parent, node = edge
    if graph.edges[parent, node]["level"] > terminal_level:
        return False  # Edge above the terminal level cannot be terminal
    return all(graph.edges[node, child]["level"] > terminal_level for child in graph.successors(node))


def _count_terminal_descendants(graph: nx.DiGraph, edge: tuple[int, int], terminal_level: int) -> int:
    """Count the number of terminal descendants of an edge.

    Args:
        graph: Directed graph representing the arterial tree.
        edge: IDs of the source and destination nodes of the edge from which to start counting.
        terminal_level: Artery level at the end of which descendants are considered terminal.

    Returns:
        Number of terminal descendants of an edge.
    """

    def _depth_first_search(_edge: tuple[int, int]) -> int:
        if _is_terminal(graph, _edge, terminal_level):
            return 1
        _parent, node = _edge
        return sum(_depth_first_search((node, child)) for child in graph.successors(node))

    return _depth_first_search(edge)
# Thresholds to discretize obstruction values into 5 levels (1-5) + 0 (no obstruction)
# Left edges are included in intervals, but 0 should be excluded from bin 1, thus the use of 1e-6 for left-most edge
DEGREE_THRESHOLDS = [1e-6, 0.25, 0.5, 0.75, 1]


def mastora(
    graph: nx.DiGraph,
    mode: Literal["central", "peripheral", "global"],
    obstruction_attr: str = "transversal_obstruction_max",
    debug: bool = False,
) -> float | tuple[float, dict[tuple[int, int], str]]:
    """Compute the Mastora score for a directed graph.

    Args:
        graph: Directed graph representing the arterial tree.
        mode: Variant of the Mastora score to compute.
            - 'central': Considers obstructions in the mediastinal and lobar arteries
            - 'peripheral': Considers obstructions in the segmental arteries
            - 'global': Considers obstructions in all arteries (i.e. both central and peripheral)
        obstruction_attr: The name of the edge attribute to use for obstruction values.
        debug: If True, return debug information for visualization.

    Returns:
        float or tuple: If debug is False, returns the Mastora score (float between 0 and 1).
            If debug is True, returns a tuple (score, debug_info).
    """
    # Determine numerical levels for which to look for obstructions, based on mode
    match mode:
        case "global":
            levels_to_search = {ArteryLevel.ROOT, ArteryLevel.MEDIASTINAL, ArteryLevel.LOBAR, ArteryLevel.SEGMENTAL}
        case "central":
            levels_to_search = {ArteryLevel.ROOT, ArteryLevel.MEDIASTINAL, ArteryLevel.LOBAR}
        case "peripheral":
            levels_to_search = {ArteryLevel.SEGMENTAL}
        case _:
            raise ValueError(f"Invalid mode '{mode}'. Allowed values are 'central', 'peripheral' or 'global'.")

    # Data structures to save data for each selected edge,
    # mapped by edge (u, v) to facilitate debugging if needed
    obstructions: dict[tuple[int, int], float] = {}
    debug_info: dict[tuple[int, int], str] = {}

    def _depth_first_search(node: Any) -> None:
        for child in graph.successors(node):
            edge_attrs = graph.edges[node, child]
            artery_obstruction = edge_attrs[obstruction_attr]

            if (artery_level := edge_attrs["level"]) in levels_to_search:
                obstructions[(node, child)] = artery_obstruction

                if debug:
                    artery_type = ArteryLevel(artery_level).name
                    debug_info[(node, child)] = f"{artery_type[0]}: {artery_obstruction:.2f}"

            # Recursively visit children
            _depth_first_search(child)

    _depth_first_search(networkx_find_root(graph))

    # From the lists of obstruction degrees, compute the Mastora score
    obstructions_vals = list(obstructions.values())
    # Discretize obstruction values between {0...5}, so that normalization will be in [0, 1]
    degrees = np.digitize(obstructions_vals, DEGREE_THRESHOLDS)
    # Original paper summed the degrees across the landmark arteries, but here we normalize and average degrees
    # to get a score between 0 and 1, invariant to the exact number of arteries of the patient
    score = np.mean(degrees / len(DEGREE_THRESHOLDS)).item()

    if debug:
        return score, debug_info
    return score

# EXTEND BELOW
import math
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import nnls

def _psf_mat_32(sigma):
    half = int(math.floor(4.0 * sigma + 0.5))
    t = np.arange(-half, half + 1, dtype=np.float64)
    w = np.exp(-0.5 * (t / sigma) ** 2)
    w /= np.sum(w)
    # 32x32 nearest-end matrix (approx, ignores guard coupling at boundaries)
    mat = np.zeros((32, 32), dtype=np.float64)
    rows = np.arange(32, dtype=np.int64)
    for lag, weight in zip(range(-half, half + 1), w):
        cols = np.clip(rows - lag, 0, 31)
        mat[rows, cols] += weight
    return mat

def _fit_global_shadow_and_gain(hu_p, ray_p, blood_p):
    n = hu_p.shape[0]
    # Estimate per-vessel upper baseline (75th quantile)
    base = np.empty(n, dtype=np.float64)
    for i in range(n):
        v = hu_p[i]
        m = np.isfinite(v)
        base[i] = float(np.quantile(v[m], 0.78)) if np.sum(m) >= 6 else float(45.0 + blood_p[i])
    resid = hu_p - base[:, None]
    valid = np.isfinite(resid) & np.isfinite(ray_p)
    r_all = ray_p[valid]
    y_all = resid[valid]
    if len(r_all) < 20:
        return np.zeros_like(hu_p)

    r_min, r_max = float(np.min(r_all)), float(np.max(r_all))
    n_bins = max(32, int(np.ceil((r_max - r_min) / 0.55)))
    edges = np.linspace(r_min - 1e-6, r_max + 1e-6, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    idx = np.clip(np.searchsorted(edges, r_all, side="right") - 1, 0, n_bins - 1)
    prof = np.zeros(n_bins, dtype=np.float64)
    good = np.zeros(n_bins, dtype=bool)
    for b in range(n_bins):
        vals = y_all[idx == b]
        if len(vals) >= 3:
            # 60th percentile helps avoid downward bias from clots
            prof[b] = float(np.quantile(vals, 0.58))
            good[b] = True
    if np.sum(good) >= 2:
        prof = np.interp(centers, centers[good], prof[good])
        prof = gaussian_filter1d(prof, sigma=1.1, mode="nearest")
    # Center profile around its upper baseline (75th percentile ~ 0 outside dark bands)
    prof = prof - float(np.quantile(prof, 0.75))

    art0 = np.interp(ray_p, centers, prof)
    # Fit clipped per-vessel gain g in [0.75, 1.25]
    gains = np.ones(n, dtype=np.float64)
    for i in range(n):
        m = np.isfinite(resid[i])
        a = art0[i, m]
        y = resid[i, m]
        denom = float(np.dot(a, a))
        if denom > 200.0:
            # Robust clipped slope
            g = float(np.dot(a, y) / denom)
            gains[i] = float(np.clip(g, 0.75, 1.25))
    return gains[:, None] * art0

def recover(case, shifts):
    hu = case["hu"]
    ray = case["ray"]
    blood = case["blood"]
    psf = case["psf"]
    noise = case["noise"]
    n = len(shifts)

    # Remove shared scanner artifact per pass
    hu_corr = np.empty_like(hu)
    for p in range(2):
        art = _fit_global_shadow_and_gain(hu[:, p, :], ray[:, p, :], blood[:, p])
        hu_corr[:, p, :] = hu[:, p, :] - art

    # Fit per-vessel robust linear baseline B(k) from upper stations
    u = np.linspace(-1.0, 1.0, 32)
    X_lin = np.column_stack([np.ones(32), u])
    occ_app = np.full((n, 2, 32), np.nan, dtype=np.float64)
    w_pass = np.zeros((n, 2, 32), dtype=np.float64)

    for i in range(n):
        for p in range(2):
            y = hu_corr[i, p]
            m = np.isfinite(y)
            b_nom = float(blood[i, p])
            if np.sum(m) < 4:
                b_hat = np.full(32, b_nom, dtype=np.float64)
            else:
                # Use stations above 40th percentile to fit linear drift
                ym = y[m]
                thr = float(np.quantile(ym, 0.45))
                top = m & (y >= thr) & (y <= 45.0 + 1.30 * b_nom)
                if np.sum(top) >= 4:
                    coef, *_ = np.linalg.lstsq(X_lin[top], y[top] - 45.0, rcond=None)
                    b_hat = np.clip(X_lin @ coef, 0.85 * b_nom, 1.15 * b_nom)
                else:
                    b_hat = np.full(32, b_nom, dtype=np.float64)

            # Apparent blurred occupancy
            raw_occ = 1.0 - (y - 45.0) / np.maximum(b_hat, 20.0)
            # Reject extreme positive/negative streaks (> 4.5 sigma)
            sig_occ = float(noise[p]) / max(b_nom, 20.0)
            ok = m & (raw_occ > -4.5 * sig_occ) & (raw_occ < 1.0 + 4.5 * sig_occ)
            occ_app[i, p, ok] = np.clip(raw_occ[ok], 0.0, 1.0)
            w_pass[i, p, ok] = 1.0 / (sig_occ * sig_occ + 1e-6)

    # Precompute PSF matrices and finite-difference regularizer
    K0 = _psf_mat_32(float(psf[0]))
    K1 = _psf_mat_32(float(psf[1]))
    D1 = np.diff(np.eye(32), axis=0)
    lam_tv = 0.08
    lam_l2 = 0.04

    out = np.zeros((n, 32), dtype=np.float64)
    for i in range(n):
        y0 = occ_app[i, 0]
        y1 = occ_app[i, 1]
        m0 = np.isfinite(y0)
        m1 = np.isfinite(y1)
        if not np.any(m0) and not np.any(m1):
            continue

        # Reject transient mixing: when both passes exist and one is much larger, downweight the larger pass
        w0 = np.sqrt(w_pass[i, 0]).copy()
        w1 = np.sqrt(w_pass[i, 1]).copy()
        both = m0 & m1
        if np.any(both):
            diff = y0 - y1
            w0[both & (diff > 0.16)] *= 0.15
            w1[both & (-diff > 0.16)] *= 0.15

        rows_A = []
        rows_b = []
        if np.any(m0):
            rows_A.append(w0[m0, None] * K0[m0])
            rows_b.append(w0[m0] * y0[m0])
        if np.any(m1):
            rows_A.append(w1[m1, None] * K1[m1])
            rows_b.append(w1[m1] * y1[m1])
        scale = float(np.mean(np.concatenate([w0[m0], w1[m1]])))
        rows_A.append((lam_tv * scale) * D1)
        rows_b.append(np.zeros(31, dtype=np.float64))
        rows_A.append((lam_l2 * scale) * np.eye(32))
        rows_b.append(np.zeros(32, dtype=np.float64))

        A_mat = np.vstack(rows_A)
        b_vec = np.concatenate(rows_b)
        sol, _ = nnls(A_mat, b_vec)
        sol = np.clip(sol, 0.0, 1.0)
        # Hard-threshold small ripples to protect patent spill S
        sol[sol < 0.09] = 0.0
        out[i] = sol
    return out
