"""Conditional assignment inference and equal-weight ensemble selection."""
from ctypes import CDLL, c_double, c_int, c_void_p
from pathlib import Path

import numpy as np
from scipy.special import digamma, gammaln


_native = CDLL(str(Path(__file__).with_name("_ensemble.so")))
_native.infer.argtypes = [c_int] * 2 + [c_void_p] * 7
_native.select_particles.argtypes = [c_int] * 4 + [c_double] + [c_void_p] * 9
_native.infer.restype = None
_native.select_particles.restype = None


def _ptrs(*arrays):
    return tuple(array.ctypes.data for array in arrays)


def infer(case):
    observations = case["obs"]
    n = len(observations)
    h = len(case["prior"])
    v = 0.009 ** float(case["time"])
    kinds = case["kinds"][:n]
    coords = case["xyz"][:, :n] * ((1 - v) / float(case["scale"]))
    displacement = observations[None, :, None, :] - coords[:, None, :, :]
    log_weight = -(displacement ** 2).sum(axis=-1) / (2 * v)
    log_weight += (1 - v) * np.log(case["simplex"][:, kinds])[None, :, :]
    log_weight = np.ascontiguousarray(log_weight)
    log_prior = np.log(case["prior"])
    graph = np.ascontiguousarray(case["graph"][:n, :n], dtype=np.int32)

    mass = np.zeros((h, n, n))
    bonds = np.zeros((n, n))
    # Proposal pool also includes the maximum-likelihood assignment of each pose.
    proposals = np.empty((272, n + 1), dtype=np.int32)
    neighbors = np.empty(n, dtype=np.int32)
    _native.infer(n, h, *_ptrs(log_weight, log_prior, graph, mass, bonds, proposals, neighbors))
    return mass, bonds, proposals, neighbors


def select(case, contacts, mass, bonds, proposals, neighbors):
    h, n, _ = mass.shape
    kinds = np.ascontiguousarray(case["kinds"][:n], dtype=np.int32)
    probability = mass.sum(axis=0) @ np.eye(13)[kinds]

    base = 0.36 / 13
    alpha = base + 0.64 * (np.arange(9) / 8)
    beta = base + 0.64 * probability[..., None]
    kl = gammaln(beta) - gammaln(alpha) + (alpha - beta) * digamma(alpha)
    normalizer = (kl[..., 0] * (1 - probability) + kl[..., 8] * probability).sum()
    type_cost = np.ascontiguousarray(64 * kl / (0.0485 * max(1e-8, normalizer)))

    feature_parts = []
    for values, limit in [(case["xyz"], 0.00621), (contacts, 0.01515)]:
        values = values[:, :n] - values[0, 0]
        mean = np.einsum("hia,had->id", mass, values)
        variance = np.einsum("hia,hiad->", mass, (values[:, None] - mean[None, :, None]) ** 2)
        scale = 1 / np.sqrt(limit * max(variance, 1e-8))
        feature_parts.append((values * scale, mean * (8 * scale)))

    features = np.ascontiguousarray(np.concatenate([part[0] for part in feature_parts], axis=-1))
    target = np.ascontiguousarray(np.concatenate([part[1] for part in feature_parts], axis=-1))
    row, col = np.triu_indices(n, 1)
    edge_mean = np.ascontiguousarray(bonds[row, col])
    edge_weight = 2 / (0.0382 * max(1e-8, 2 * np.dot(edge_mean, 1 - edge_mean)))
    edge_mean *= 8

    result = np.empty((8, n + 1), dtype=np.int32)
    _native.select_particles(n, h, features.shape[-1], len(proposals), edge_weight,
                             *_ptrs(features, target, type_cost, edge_mean, kinds, neighbors,
                                    proposals, result, np.ascontiguousarray(mass.sum(axis=(1, 2)) / n)))
    return result[:, 0].copy(), result[:, 1:].copy()
