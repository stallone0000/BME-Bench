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
from scipy.ndimage import gaussian_filter1d, median_filter, maximum_filter1d
from shadow import correct

_T = np.arange(32)
_C, _R, _S = [v.ravel()[:,None] for v in np.meshgrid(
    np.arange(.5,31,.5), np.arange(1.5,8.1,.5), [.32,.58,.82,1.])]
_B = np.clip((1-abs(_T-_C)/_R)/_S,0.,1.)
_B /= _B.max(1,keepdims=True)


@lru_cache(maxsize=24)
def blurred(s):
    phi = gaussian_filter1d(_B,s,axis=1,mode='constant')
    return phi / np.linalg.norm(phi,axis=1,keepdims=True)


def recover(case, shifts):
    blood = case['blood']
    y = (correct(case)-45)/blood[...,None]
    sig = np.sqrt(case['noise']**2+6**2)/blood
    ok = np.isfinite(y)
    y = np.where(ok,y,1.)
    x = (_T-15.5)/16
    m = np.ones_like(y)
    for _ in range(5):
        z = (m-y)/sig[...,None]
        w = ok/(1+(z/2.15)**2)*np.where(z>2,.13,1.)
        a = w.sum(2)+2
        b = w@x
        c = w@(x*x)+6
        rhs = (y-1)*w
        r0 = rhs.sum(2)
        r1 = rhs@x
        det = a*c-b*b
        m = 1+((r0*c-r1*b)/det)[...,None]+((r1*a-b*r0)/det)[...,None]*x
    v = (1-y/m).clip(-.32,1.2)
    typical = median_filter(v,size=(1,1,3))
    good = ok & (abs(v-typical) < np.maximum(.32,4*sig[...,None]))
    filt = lambda a: gaussian_filter1d(a,.9,axis=2)
    smooth = filt(v*good)/np.maximum(filt(good.astype(float)),.01)
    v = np.where(good,v,smooth)
    spread = case['psf']
    common = np.stack([gaussian_filter1d(v[:,p],np.sqrt(.5+spread.max()**2-spread[p]**2),axis=1)
                       for p in range(2)],axis=1)
    sd = np.linalg.norm(sig,axis=1)[:,None]
    excess = np.maximum(common-common[:,::-1],0)
    suspect = maximum_filter1d(excess,3,axis=2)/(1.22*sd[:,None])
    w = (sig[...,None]**-2)/(1+suspect**5)
    phi = blurred(round(float(spread.mean()),1))
    out = np.zeros_like(v[:,0])
    active = np.arange(len(out))
    for step in range(2):
        # Search for a bilateral residual defect outside the existing cast.
        h,s,ww = v[active],sd[active],w[active]
        obs = (ww*h).sum(1)/ww.sum(1)+.05*s
        obs = np.where(maximum_filter1d(out[active],3,axis=1)>.04,0.,obs)
        response = np.einsum('ij,kj->ik',obs,phi)
        idx = np.argpartition(-response,16,axis=1)[:,:16]
        shapes = _B[idx]
        kernels = np.stack([gaussian_filter1d(shapes,p,axis=-1,mode='constant') for p in spread],axis=2)
        k2 = kernels**2
        precision = ww[:,None]*(.24+.76*good[active,None])
        height = np.ones(idx.shape)*.5
        for t in range(3):
            diff = (h[:,None]-height[...,None,None]*kernels)/sig[active,None,:,None]
            weights = precision if t==0 else precision/(1+(diff/3.5)**2)
            height = (weights*kernels*(h[:,None]+.035*s[:,None,None])).sum((2,3))/np.maximum(
                (weights*k2).sum((2,3)),1e-8)
        fit = kernels*height.clip(0,1)[...,None,None]
        gain = (weights*fit*(2*h[:,None]-fit)).sum((2,3))
        bilateral = ((kernels*h[:,None]).sum(3)/np.sqrt(k2.sum(3))/sig[active,None]).min(2)
        rank = gain - 4*np.maximum(3.-bilateral,0)**2
        best = rank.argmax(1)
        pick = np.arange(len(best)),best
        keep = (height[pick]>.13)&(bilateral[pick]>2.65)&(gain[pick] > 24.+step*4)
        if not keep.any():
            break
        vote = np.exp(.24*(rank-rank.max(1,keepdims=True)))
        vote /= vote.sum(1,keepdims=True)
        mix = vote*height.clip(0,1)
        est = (mix[...,None]*shapes).sum(1)
        est[est<.031] = 0.
        est[est>.966] = 1.
        active = active[keep]
        out[active] = np.maximum(out[active],est[keep])
        v[active] -= (kernels*mix[...,None,None]).sum(1)[keep]
    return out.clip(0,1)
