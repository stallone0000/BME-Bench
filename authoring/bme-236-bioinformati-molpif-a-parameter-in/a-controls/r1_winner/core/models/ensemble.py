# SPDX-License-Identifier: GPL-3.0-only
"""Conditional inference and finite ensemble compression."""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import digamma, gammaln


@lru_cache(maxsize=1)
def _library():
    source = Path(__file__).with_suffix(".cpp")
    # Build in a private temporary directory so separate workers can import concurrently.
    with tempfile.TemporaryDirectory() as directory:
        library = Path(directory) / "ensemble.so"
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-march=native", "-shared", "-fPIC", "-pthread",
             str(source), "-o", str(library)],
            check=True,
        )
        dll = ctypes.CDLL(str(library))
    integer = ctypes.c_int
    real = ctypes.c_double
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    integers = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    dll.infer.argtypes = [integer, integer, doubles, doubles, doubles, integers,
                          doubles, doubles, integer, integers]
    dll.infer.restype = integer
    dll.compress.argtypes = [integer, integer, integer, integer, integers, integers,
                             integers, doubles, real, doubles, doubles, integers, integers]
    dll.compress.restype = None
    return dll


def _rate(x, pocket):
    dist = cdist(x.reshape(-1, 3), pocket).reshape(*x.shape[:-1], len(pocket))
    return np.exp(-0.5 * (dist - 3.5)**2)


def _first_contact(rate, dwell):
    total = rate.sum(axis=-1)
    exposure = total * dwell[None, :, None]
    cumulative = np.cumsum(exposure, axis=1)
    survival = np.exp(-np.concatenate(
        (np.zeros_like(cumulative[:, :1]), cumulative[:, :-1]), axis=1
    ))
    event = survival * -np.expm1(-exposure)
    factor = np.divide(event, total, out=np.zeros_like(event), where=total > 0)
    return rate * factor[..., None], np.exp(-cumulative[:, -1])


def infer(case):
    n = len(case["obs"])
    x = np.concatenate((case["history"][:, :, :n], case["xyz"][:, None, :n]), axis=1)
    h = len(x)
    kinds = case["kinds"][:n]
    graph = case["graph"][:n, :n]
    rate = _rate(x, case["pocket"])
    first, remaining = _first_contact(rate, case["dwell"])
    codes = np.concatenate((first.sum(axis=-1), remaining[:, None]), axis=1)

    v = 0.009 ** float(case["time"])
    expected = ((1 - v) / case["scale"]) * x[:, -1]
    delta = case["obs"][None, :, None, :] - expected[:, None, :, :]
    node = -np.sum(delta**2, axis=-1) / (2*v)
    # The Dirichlet normalizer is common to all possible dominant channels.
    node += (1-v)*np.log(case["simplex"][:, kinds])[None, :, :]
    node += np.log(0.06 + 0.7*codes[:, case["readout"], :])
    # Row constants cancel and keep well-determined log probabilities near zero.
    node -= node.max(axis=(0, 2), keepdims=True)

    distances = np.empty((h, 4, n, n))
    for trajectory in range(h):
        for epoch in range(4):
            positions = x[trajectory, epoch]
            distances[trajectory, epoch] = cdist(positions, positions)
    diagonal = np.arange(n)
    distances[:, :, diagonal, diagonal] = 1
    zero_h, zero_e, zero_a, zero_b = np.nonzero(distances == 0)
    if len(zero_a):
        # Recover distances whose squares underflowed in the Euclidean kernel.
        diff = x[zero_h,zero_e,zero_a] - x[zero_h,zero_e,zero_b]
        distances[zero_h,zero_e,zero_a,zero_b] = np.hypot(
            np.hypot(diff[:,0], diff[:,1]), diff[:,2]
        )
    dwell = case["dwell"][None, :, None, None]
    with np.errstate(over="ignore", divide="ignore"):
        effective = np.sum(dwell * distances**(-6), axis=1)**(-1/6)
        if np.any(effective == 0):
            minimum = distances.min(axis=1)
            scaled = minimum * np.sum(dwell * (minimum[:, None] / distances)**6,
                                      axis=1)**(-1/6)
            effective = np.where(effective == 0, scaled, effective)
        residual = (case["restraint"][None, :, None, None] - effective[:, None])
        residual /= case["sd"][None, :, None, None]
        link = np.where(np.abs(residual) <= 2.5, -0.5*residual**2, -np.inf)
    link[:, :, diagonal, diagonal] = -np.inf

    complement = np.count_nonzero(graph) > n*(n-1)/2
    if complement:
        graph = 1 - graph - np.eye(n, dtype=graph.dtype)
    neighbors = np.asarray(graph @ (1 << np.arange(n)), dtype=np.int32)
    mass = np.zeros((h,n,n))
    bonds = np.zeros((n,n))
    candidates = np.empty((384, n+1), dtype=np.int32)
    count = _library().infer(
        h, n, np.ascontiguousarray(node), np.ascontiguousarray(link),
        np.log(case["prior"]), neighbors, mass, bonds, len(candidates), candidates
    )
    if count == 0:
        raise ValueError("No jointly supported trajectory and assignment")
    if complement:
        bonds = 1 - bonds
        np.fill_diagonal(bonds, 0)
    return mass, bonds, candidates[:count], first, np.isfinite(link)


def _distance_term(features, occupations, ceiling, types=None):
    distance = cdist(features, features, metric="sqeuclidean")
    if types is not None:
        norms = np.sum(features**2, axis=1)
        distance = np.where(types[:, None] == types, distance, norms[:, None] + norms)
    # For squared Euclidean distances, half the expected distance between two
    # independent draws is the posterior variance. This also avoids subtracting
    # large squared coordinate means when a case has little uncertainty.
    expected = np.einsum("ij,jk->ik", occupations, distance)
    variance = 0.5 * np.sum(occupations*expected)
    weight = 1 / (ceiling*max(1e-8, variance))
    return distance*weight, expected*weight


def _neighbors(ensemble, support):
    """Try changes to a complete assignment and check all link restraints."""
    n = ensemble.shape[1]-1
    rows = np.arange(n)
    moves = []
    for i in range(n):
        for j in range(i+1, n):
            swap = rows.copy()
            swap[[i,j]] = swap[[j,i]]
            moves.append(swap)
            if j-i >= 3:
                reverse = rows.copy()
                reverse[i:j+1] = reverse[i:j+1][::-1]
                moves.append(reverse)
    proposals = []
    for row in np.unique(ensemble, axis=0):
        transitions = np.column_stack((np.full(len(moves), row[0]), row[1:][moves]))
        trajectories = np.column_stack((np.arange(len(support)),
                                        np.broadcast_to(row[1:], (len(support), n))))
        proposals.extend((transitions, trajectories))
    proposals = np.unique(np.concatenate(proposals), axis=0)
    valid = support[proposals[:, :1], rows[:-1], proposals[:, 1:-1],
                    proposals[:, 2:]].all(axis=1)
    return proposals[valid].astype(np.int32, copy=False)


def select(case, contacts, mass, bonds, candidates, first, support):
    h, n, _ = mass.shape
    if len(candidates) == 1:
        result = np.repeat(candidates, 8, axis=0)
        return result[:, 0].copy(), result[:, 1:].copy()

    graph = case["graph"][:n, :n]
    kinds, local_kind = np.unique(case["kinds"][:n], return_inverse=True)
    local_kind = local_kind.astype(np.int32)
    occupations = mass.transpose(1,0,2).reshape(n,h*n)
    types = np.tile(local_kind,h)
    distance = np.zeros((h*n,h*n))
    expected_distance = np.zeros((n,h*n))
    rows = np.arange(n)
    for values, ceiling, resolve_types in (
        (case["xyz"][:, :n], 0.01005, False),
        (contacts[:, :n], 0.01432, False),
        (first.transpose(0,2,1,3), 0.01940, True),
    ):
        delta, expected = _distance_term(
            values.reshape(h*n,-1), occupations, ceiling, types if resolve_types else None
        )
        distance += delta
        expected_distance += expected

    bond_variance = np.sum(bonds*(1-bonds))
    bond_weight = 1/(0.03435*max(1e-8, bond_variance))

    # The Dirichlet total concentration is fixed, so KL is a sum of
    # independent channel costs indexed by each channel's particle count.
    probabilities = np.zeros((n,len(kinds)))
    for k in range(len(kinds)):
        probabilities[:, k] = occupations[:, types == k].sum(axis=1)
    probabilities = np.clip(probabilities, 0, 1)
    base = 0.36/13
    target = base + 0.64*probabilities[..., None]
    shape = base + 0.64*np.arange(9)/8
    table = gammaln(target)-gammaln(shape)+(shape-target)*digamma(shape)
    denominator = np.sum(probabilities*table[...,8]+(1-probabilities)*table[...,0])
    table *= 64/(0.05380*max(1e-8,denominator))

    def terms(options):
        labels = options[:, 1:]
        atoms = np.ascontiguousarray(options[:, :1]*n+labels)
        row_types = np.ascontiguousarray(local_kind[labels])
        adjacency = graph[labels[:, :, None], labels[:, None, :]]
        unary = expected_distance[rows,atoms].sum(axis=1)
        unary += bond_weight*np.sum((adjacency-bonds)**2, axis=(1,2))
        return atoms, row_types, adjacency, unary

    def optimize(options, inputs, incumbent):
        atoms, row_types, adjacency, unary = inputs
        graph_masks = np.ascontiguousarray(adjacency @ (1 << rows), dtype=np.int32)
        cost = table.copy()
        cost[np.all(row_types == row_types[0], axis=0)] = 0
        chosen = np.empty(8, dtype=np.int32)
        _library().compress(
            len(options), n, len(kinds), h*n, atoms, row_types, graph_masks,
            distance, bond_weight, cost, unary-unary.min(), incumbent, chosen
        )
        return options[chosen]

    ensemble = optimize(candidates, terms(candidates), np.full(8,-1,dtype=np.int32))
    if len(candidates) > 12:
        proposals = _neighbors(ensemble, support)
        options, inverse = np.unique(
            np.concatenate((candidates, proposals, ensemble)), axis=0, return_inverse=True
        )
        if len(options) > len(candidates):
            incumbent = inverse[-8:]
            atoms, row_types, adjacency, unary = inputs = terms(options)
            # Rank new paths by their cost as a replacement for each particle.
            # Keep alternatives from all eight slots for a second joint search.
            pair = distance[atoms[:, None, :],atoms[incumbent]].sum(axis=2)
            pair += bond_weight*np.count_nonzero(
                adjacency[:, None] != adjacency[incumbent], axis=(2,3)
            )
            selected_types = row_types[incumbent]
            counts = (selected_types[..., None] == np.arange(len(kinds))).sum(axis=0)
            partial = counts[rows,row_types]
            costs = np.empty((8, len(options)))
            for slot in range(8):
                remaining = partial - (row_types == selected_types[slot])
                incremental = table[rows,row_types,remaining+1]-table[rows,row_types,remaining]
                costs[slot] = 8*unary-pair.sum(axis=1)+pair[:,slot]+incremental.sum(axis=1)
            top = np.argsort(costs, axis=1, kind="stable")[:, :12]
            keep = np.unique(np.concatenate((incumbent, top.ravel())))
            ensemble = optimize(options[keep], tuple(array[keep] for array in inputs),
                                np.searchsorted(keep,incumbent).astype(np.int32))
    return ensemble[:, 0].copy(), ensemble[:, 1:].copy()
