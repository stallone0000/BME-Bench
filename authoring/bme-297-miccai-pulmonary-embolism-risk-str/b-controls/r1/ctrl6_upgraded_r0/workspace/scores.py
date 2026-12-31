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
from functools import lru_cache

from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from _profiles import fill_missing, matched_attenuation


def _cast_library():
    """Sample compact casts with independent proximal and distal shoulders."""
    profiles = []
    knots = []
    widths = (*range(2, 18), 19, 22, 25, 28, 32)
    for width in widths:
        x = np.arange(1, width + 1)
        # Densely sample symmetric shapes, with additional asymmetric shoulders.
        pairs = {(a, a) for a in range(1, (width + 3) // 2)}
        for a, b in ((1, 2), (1, 3), (2, 3), (2, 4), (3, 5),
                     (round(width * 0.23) + 1, round(width * 0.46) + 1)):
            if a + b <= width + 1:
                pairs.update(((a, b), (b, a)))
        # Include a triangle with its tip between stations.
        pairs.add(((width + 1) / 2, (width + 1) / 2))
        if width > 17:
            pairs = {(1, 1), (width / 4, width / 4), ((width + 1) / 2, (width + 1) / 2)}
        for rise, fall in sorted(pairs):
            shape = np.minimum(1, np.minimum(x / rise, x[::-1] / fall))
            for start in range(33 - width):
                profile = np.zeros(32)
                profile[start:start + width] = shape / shape.max()
                profiles.append(profile)
                knots.append((start - 1, rise, fall, start + width))
    return np.asarray(profiles, dtype=np.float32), np.asarray(knots, dtype=np.float32)


_CASTS, _KNOTS = _cast_library()
_STATIONS = np.arange(32, dtype=np.float32)
_KNOT_STEPS = 0.48 * np.vstack((np.zeros((1, 4)), np.eye(4), -np.eye(4))).astype(np.float32)
_AXIAL = np.linspace(-1, 1, 32, dtype=np.float32)
_BASELINE = np.stack((np.ones_like(_AXIAL), _AXIAL), axis=-1)
_BASELINE_PRECISION = np.diag([1 / 0.075**2, 1 / 0.042**2]).astype(np.float32)


def _observations(case):
    blood = case["blood"][..., None]
    data = (45 + blood - case["hu"]) / blood
    sigma = np.maximum(case["noise"][None, :, None] / blood, 0.002)
    valid = np.isfinite(data)
    filled = fill_missing(data)

    padded = np.pad(filled, ((0, 0), (0, 0), (1, 1)), mode="edge")
    left, right = padded[..., :-2], padded[..., 2:]
    positive = filled - np.maximum(left, right)
    negative = np.minimum(left, right) - filled
    # A narrow cast can make one sharp positive peak when the PSF is small.
    # Retain it if the other pass also has a localized attenuation deficit.
    local = gaussian_filter1d(filled, 0.9, axis=-1, mode="nearest")
    background = gaussian_filter1d(local, 4.0, axis=-1, mode="nearest")
    corroboration = np.maximum(local[:, ::-1] - background[:, ::-1] - 0.065, 0)
    cutoff = 4.3 * sigma + 0.035
    valid &= (positive < cutoff + corroboration) & (negative < cutoff)
    filled = fill_missing(np.where(valid, filled, np.nan))

    matched, extra = matched_attenuation(filled, case["psf"])
    difference = matched[:, 0] - matched[:, 1]
    # Use relatively well-enhanced regions to estimate the baseline difference.
    clean = np.max(matched, axis=1)
    keep = clean <= np.quantile(clean, 0.58, axis=-1, keepdims=True)
    weights = keep.astype(float) + 0.025
    design = _BASELINE
    system = design.T @ (weights[..., None] * design) + np.diag([0.1, 1.0])
    coeff = np.linalg.solve(system, design.T @ (weights * difference)[..., None])
    difference -= (design @ coeff)[..., 0]

    # Mixing lowers attenuation in the affected pass. Compare the passes at a
    # common resolution so an ordinary blurred shoulder does not look like mixing.
    pulse = np.zeros(25)
    pulse[12] = 1
    kernel_norms = [np.linalg.norm(gaussian_filter1d(pulse, s, mode="constant")) for s in extra]
    diff_noise = np.linalg.norm(sigma * np.asarray(kernel_norms)[None, :, None], axis=1)
    excess = np.stack((difference, -difference), axis=1)
    excess = maximum_filter1d(excess, size=3, axis=-1, mode="nearest")
    cutoff = 2.0 * diff_noise[:, None] + 0.021
    mixing_weight = 1 / (1 + (np.maximum(excess, 0) / cutoff)**6)
    weight = valid * mixing_weight / sigma**2
    return filled.astype(np.float32), weight.astype(np.float32), (valid / sigma**2).astype(np.float32)


def _dot_templates(rows, templates):
    # These products reduce over 32 stations. A single-threaded contraction
    # avoids repeated BLAS thread dispatch on the short inner dimension.
    return np.einsum("ij,kj->ik", rows, templates)


def _profile_likelihood(y, w, signal, signal_squared):
    """Profile out affine enhancement for every candidate and shared amplitude."""
    design = _BASELINE
    system = design.T @ (w[..., None] * design) + _BASELINE_PRECISION
    inverse = np.linalg.inv(system)
    coeff = (inverse @ (design.T @ (w * y)[..., None]))[..., 0]
    baseline = coeff @ design.T
    scale = np.clip(1 - baseline, 0.78, 1.22)
    effective = w * scale
    cross = np.concatenate((effective * (y - baseline), effective, effective * _AXIAL))
    gain, moment, slope = np.split(_dot_templates(cross, signal), 3)
    norm = _dot_templates(effective * scale, signal_squared)
    precision = (norm - inverse[:, 0, 0, None] * moment**2
                 - 2 * inverse[:, 0, 1, None] * moment * slope
                 - inverse[:, 1, 1, None] * slope**2)
    return gain, np.maximum(precision, 1e-6), baseline


def _screen(gain, precision):
    amplitude = np.clip(gain / precision, 0, 1.08)
    return amplitude * (2 * gain - precision * amplitude), amplitude


def _top(score, count):
    return np.argpartition(score, -count, axis=-1)[:, -count:]


@lru_cache(maxsize=36)
def _screening_blur(blur_tick):
    # Quantize only the coarse search PSF. Candidate refits use the exact PSF.
    signal = gaussian_filter1d(_CASTS, blur_tick / 40, axis=-1, mode="constant")
    return signal, signal**2


def recover(case, shifts):
    """Estimate a shared pre-blur clot profile in reference station order."""
    data, weight, full_weight = _observations(case)
    psf = case["psf"]
    blurred = [_screening_blur(round(40 * s)) for s in psf]
    weighted = [_profile_likelihood(data[:, p], weight[:, p], *blurred[p]) for p in range(2)]
    gain, precision = [weighted[0][i] + weighted[1][i] for i in range(2)]
    improvement, amplitude = _screen(gain, precision)
    result = np.zeros((len(shifts), 32), dtype=np.float64)
    best = np.argmax(improvement, axis=1)
    rows = np.flatnonzero(
        (improvement[np.arange(len(best)), best] > 18)
        & (amplitude[np.arange(len(best)), best] > 0.095)
    )
    if not len(rows):
        return result

    y = data[rows]
    w = full_weight[rows]
    masked = weight[rows]
    full = [_profile_likelihood(y[:, p], w[:, p], *blurred[p]) for p in range(2)]
    single = [_screen(*fit[:2]) for fit in full]
    clean, clean_amp = _screen(full[0][0] + full[1][0], full[0][1] + full[1][1])
    candidates = np.concatenate([_top(improvement[rows], 18), _top(clean, 6),
                                 *(_top(score, 2) for score, _ in single)], axis=1)
    casts = _CASTS[candidates]
    estimates = np.maximum(amplitude[rows[:, None], candidates], 0.10)
    profiles, weighted_loss = _refit_casts(casts, estimates, y, masked, psf)
    # The null model gives each pass its own transient defect and allows a
    # pass to be clear. Its score is compared with a common cast plus mixing.
    null_loss = np.zeros(len(rows))
    for p, (score, amp) in enumerate(single):
        ids = _top(score, 4)
        profiles_null, losses = _refit_casts(_CASTS[ids], np.take_along_axis(amp, ids, axis=1),
                                              y[:, p:p+1], w[:, p:p+1], psf[p:p+1])
        depth = profiles_null.max(axis=-1)
        fit_loss = (losses + (np.maximum(depth - 0.85, 0) / 0.055)**2).min(axis=1)
        background = full[p][2]
        clear = _robust_penalty((y[:, p] - background)[:, None], w[:, p, None])

        # A transient can continue past the cropped row. Test that extra
        # geometry only when the independent fit reaches an axial edge.
        at_edge = np.any((profiles_null[..., 0] > 0.045)
                         | (profiles_null[..., -1] > 0.045), axis=1)
        if np.any(at_edge):
            edge_y = y[at_edge, p:p+1]
            edge_w = w[at_edge, p:p+1]
            edge_blur = gaussian_filter1d(_EDGE_MIXING, psf[p], axis=-1, mode="nearest")
            edge_gain, edge_precision, _ = _profile_likelihood(
                edge_y[:, 0], edge_w[:, 0], edge_blur, edge_blur**2)
            edge_score, edge_amp = _screen(edge_gain, edge_precision)
            edge_ids = _top(edge_score, 4)
            _, edge_loss = _refit_casts(_EDGE_MIXING[edge_ids],
                                        np.take_along_axis(edge_amp, edge_ids, axis=1),
                                        edge_y, edge_w, psf[p:p+1], continuation="nearest",
                                        ceiling=0.85)
            fit_loss[at_edge] = np.minimum(fit_loss[at_edge], edge_loss.min(axis=1))
        null_loss += np.minimum(clear, fit_loss + 11)

    # Compare an unmixed shared fit and a shared fit with transient loss
    # against the two independent fits.
    direct_ids = _top(clean, 6)
    _, direct_loss = _refit_casts(_CASTS[direct_ids],
                                  np.take_along_axis(clean_amp, direct_ids, axis=1), y, w, psf)
    direct_best = direct_loss.min(axis=1)
    accepted = direct_best + 9 < null_loss
    # Use the full noise model when a common profile explains the observed
    # samples within their stated noise. This preserves weak shoulder data.
    observed = np.count_nonzero(w, axis=(1, 2))
    compatible = accepted & (direct_best < observed + 1.35 * np.sqrt(2 * observed))
    uncertain = np.flatnonzero(~accepted)
    if len(uncertain):
        shortlist = _top(-weighted_loss[uncertain], 3)
        selection = (uncertain[:, None], shortlist)
        mixed_loss = _fit_with_mixing(casts[selection], profiles[selection].max(axis=-1),
                                         y[uncertain], w[uncertain], masked[uncertain], psf)
        accepted[uncertain] = mixed_loss.min(axis=1) + 5 < null_loss[uncertain]

    rows = rows[accepted]
    if not len(rows):
        return result
    # Perturb the four knots locally at sub-station resolution. This lets
    # the data determine shoulder slopes and support near grid boundaries.
    shortlist = _top(-weighted_loss[accepted], 6)
    ids = np.take_along_axis(candidates[accepted], shortlist, axis=1)
    initial = np.take_along_axis(profiles[accepted].max(axis=-1), shortlist, axis=1)
    use_full = compatible[accepted]
    ids[use_full] = direct_ids[compatible]
    initial[use_full] = np.take_along_axis(clean_amp[compatible], ids[use_full], axis=1)
    refine_weights = np.where(use_full[:, None, None], w[accepted], masked[accepted])
    profiles, casts, loss = _fractional_casts(ids, initial, y[accepted], refine_weights, psf)
    probability = np.exp(-0.5 * (loss - loss.min(axis=1, keepdims=True)))
    probability /= probability.sum(axis=1, keepdims=True)
    fit = np.sum(probability[..., None] * profiles, axis=1)
    support = np.sum(probability[..., None] * (casts > 0), axis=1)
    fit[(support < 0.79) | (fit < 0.028)] = 0
    peak = fit.max(axis=1)
    near_complete = (probability * (profiles.max(axis=-1) >= 0.965)).sum(axis=1) >= 0.52
    typical_peak = np.sum(probability * profiles.max(axis=-1), axis=-1)
    target = np.where(near_complete, 1.0, 0.65 * peak + 0.35 * typical_peak)
    peak_station = fit.argmax(axis=1)
    fit *= (target / np.maximum(peak, 1e-6))[:, None]
    complete_rows = np.flatnonzero(near_complete & (peak > 0))
    fit[complete_rows, peak_station[complete_rows]] = 1.0
    result[rows] = np.clip(fit, 0, 1)
    return result


def _fractional_casts(ids, initial, y, w, psf):
    knots = (_KNOTS[ids][..., None, :] + _KNOT_STEPS).reshape(len(ids), -1, 4)
    start, rise, fall, stop = np.moveaxis(knots[..., None, :], -1, 0)
    casts = np.clip(np.minimum((_STATIONS - start) / rise, (stop - _STATIONS) / fall), 0, 1)
    casts /= np.maximum(casts.max(axis=-1, keepdims=True), 1e-6)
    amplitudes = np.repeat(initial, len(_KNOT_STEPS), axis=1)
    profiles, loss = _refit_casts(casts, amplitudes, y, w, psf)
    return profiles, casts, loss


def _mixing_library():
    x = np.arange(32)[None, :]
    offsets = np.arange(-5, 32)[:, None]
    grid = x - offsets
    shapes = []
    for width in (4, 6, 8, 10, 12, 15, 18):
        for rise, fall in ((0.23, 0.23), (0.42, 0.42)):
            shapes.append(np.clip(np.minimum(grid / (rise * width),
                              (width - grid) / (fall * width)), 0, 1))
    return np.asarray(np.concatenate(shapes), dtype=np.float32)


_MIXING = _mixing_library()
_EDGE_MIXING = _MIXING[(_MIXING[:, 0] > 0) | (_MIXING[:, -1] > 0)]


def _fit_with_mixing(casts, amplitudes, data, weight, masked, psf):
    """Fit positive single-interval mixing in each pass of a shared cast."""
    y = data[:, None]
    w = weight[:, None]
    shared = np.stack([gaussian_filter1d(casts, s, axis=-1, mode="constant")
                       for s in psf], axis=2)
    # Start from a baseline estimated in regions where both passes agree.
    baseline_design = _BASELINE * (1 - amplitudes[..., None, None, None] * shared[..., None])
    design_t = np.swapaxes(baseline_design * masked[:, None, ..., None], -1, -2)
    coeff = np.linalg.solve(design_t @ baseline_design + _BASELINE_PRECISION,
                           design_t @ (y - amplitudes[..., None, None] * shared)[..., None])
    mixing_shape = np.zeros_like(shared)
    mixing_amp = np.zeros(shared.shape[:-1], dtype=shared.dtype)
    for p, s in enumerate(psf):
        baseline = (_BASELINE @ coeff[:, :, p])[..., 0]
        patent = (1 - baseline) * (1 - amplitudes[..., None] * shared[:, :, p])
        residual = y[:, :, p] - (1 - patent)
        # Screen for a contiguous component, then use the exact multiplicative
        # and pre-blur model for its shortlisted locations.
        blurred = gaussian_filter1d(_MIXING, s, axis=-1, mode="nearest")
        blur_weight = w[:, :, p] * patent**2
        flat_shape = (-1, 32)
        corr = _dot_templates((w[:, :, p] * patent * residual).reshape(flat_shape), blurred)
        norm = _dot_templates(blur_weight.reshape(flat_shape), blurred**2)
        improvement, _ = _screen(corr, norm + 1e-6)
        ids = _top(improvement, 4).reshape(*casts.shape[:2], 4)
        trial = _MIXING[ids]
        k = gaussian_filter1d(trial * (1 - casts[..., None, :] * amplitudes[..., None, None]),
                              s, axis=-1, mode="nearest") * (1 - baseline[..., None, :])
        trial_weight = w[:, :, p, None, :]
        gain = np.sum(trial_weight * k * residual[..., None, :], axis=-1)
        prec = np.sum(trial_weight * k**2, axis=-1) + 1e-6
        amp = np.clip(gain / prec, 0, 0.9)
        score = amp * (2 * gain - amp * prec)
        index = score.argmax(axis=-1)[..., None]
        mix_amp = np.take_along_axis(amp, index, axis=-1)[..., 0]
        mix_amp[score.max(axis=-1) < 11] = 0
        best = np.take_along_axis(trial, index[..., None], axis=-2)[..., 0, :]
        mixing_shape[:, :, p] = best * (mix_amp[..., None] > 0)
        mixing_amp[:, :, p] = mix_amp

    artifact = np.stack([gaussian_filter1d(mixing_shape[:, :, p], s, axis=-1, mode="nearest")
                         for p, s in enumerate(psf)], axis=2)
    overlap = np.stack([gaussian_filter1d(casts * mixing_shape[:, :, p], s,
                                         axis=-1, mode="constant")
                        for p, s in enumerate(psf)], axis=2)
    persistent = amplitudes[..., None, None] * shared
    transient = artifact - amplitudes[..., None, None] * overlap
    modeled = persistent + mixing_amp[..., None] * transient
    robust_weight = w
    for _ in range(4):
        design = (1 - modeled)[..., None] * _BASELINE
        weighted_design = np.swapaxes(design * robust_weight[..., None], -1, -2)
        coeff = np.linalg.solve(weighted_design @ design + _BASELINE_PRECISION,
                                weighted_design @ (y - modeled)[..., None])
        baseline = (_BASELINE @ coeff)[..., 0]
        bright = 1 - baseline
        signal = (shared - mixing_amp[..., None] * overlap) * bright
        corrected = y - baseline - mixing_amp[..., None] * artifact * bright
        variance = np.sum(robust_weight * signal**2, axis=(-2, -1))
        amp = np.sum(robust_weight * signal * corrected, axis=(-2, -1)) / np.maximum(variance, 1e-6)
        amplitudes = np.clip(amp, 0, 1.06)

        persistent = amplitudes[..., None, None] * shared
        transient = artifact - amplitudes[..., None, None] * overlap
        signal = transient * bright
        corrected = y - baseline - persistent * bright
        variance = np.sum(robust_weight * signal**2, axis=-1)
        amp = np.sum(robust_weight * signal * corrected, axis=-1) / np.maximum(variance, 1e-6)
        mixing_amp = np.clip(amp, 0, 0.85)
        modeled = persistent + mixing_amp[..., None] * transient
        residual = y - baseline - modeled * bright
        robust_weight = w * (2.8 / np.maximum(2.8, np.abs(residual) * np.sqrt(w)))
    loss = _robust_penalty(residual, w)
    loss += np.sum(coeff[..., 0]**2 * _BASELINE_PRECISION.diagonal(), axis=(-2, -1))
    loss += 11 * (mixing_amp > 0).sum(axis=-1)
    return loss


def _robust_penalty(residual, weight):
    standardized = np.abs(residual) * np.sqrt(weight)
    return np.sum(standardized**2 - np.maximum(standardized - 2.8, 0)**2, axis=(-2, -1))


def _refit_casts(casts, amplitudes, data, weight, psf, continuation="constant", ceiling=1.08):
    response = np.stack([
        gaussian_filter1d(casts, blur, axis=-1, mode=continuation)
        for blur in psf
    ], axis=2)
    y = data[:, None]
    w = weight[:, None]
    robust_weight = w
    for _ in range(3):
        modeled = amplitudes[..., None, None] * response
        design = (1 - modeled)[..., None] * _BASELINE
        weighted_design = np.swapaxes(design * robust_weight[..., None], -1, -2)
        normal = weighted_design @ design + _BASELINE_PRECISION
        coeff = np.linalg.solve(normal, weighted_design @ (y - modeled)[..., None])
        baseline = (_BASELINE @ coeff)[..., 0]
        slope = response * (1 - baseline)
        variance = np.sum(robust_weight * slope**2, axis=(-2, -1))
        amplitudes = np.clip(np.sum(robust_weight * slope * (y - baseline), axis=(-2, -1))
                             / np.maximum(variance, 1e-6), 0, ceiling)
        error = y - baseline - amplitudes[..., None, None] * slope
        robust_weight = w * (2.8 / np.maximum(2.8, np.abs(error) * np.sqrt(w)))
    loss = _robust_penalty(error, w)
    loss += np.sum((coeff[..., 0]**2 * _BASELINE_PRECISION.diagonal()), axis=(-2, -1))
    loss += (np.maximum(amplitudes - 1, 0) / 0.045)**2
    return casts * np.minimum(amplitudes[..., None], 1), loss

from _bands import clean
_one = recover

def recover(case, shifts):
    c = clean(case)
    first = _one(c,shifts)
    rows = np.flatnonzero(first.max(1)>0)
    if rows.size:
        # Restore the contrast removed by the fitted dominant component.
        pred = np.stack([gaussian_filter1d(first[rows],s,axis=1,mode='constant')
                         for s in c['psf']],axis=1)
        residual = dict(c, blood=c['blood'][rows],
                        hu=c['hu'][rows]+c['blood'][rows,:,None]*pred)
        second = _one(residual, shifts[rows])
        separate = (maximum_filter1d(first[rows],3,axis=1)*second).max(1)==0
        first[rows[separate]] += second[separate]
    return first
