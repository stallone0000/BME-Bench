"""Continuous migration on one connected block."""

import numpy as np
import scipy.sparse as sps


def terms(aux):
    """One-dimensional drift, two directed exchanges and mutation factors."""
    pops = list(aux["drift"])
    drift = [{pop: aux["drift"][pop]} for pop in pops]
    migration = []
    for (p1, p2), (u1, u2) in aux["mig"].items():
        migration.append(({p1: u1[0], p2: u1[1]}, {p2: u2[1]}))
    mutation = [{k: v} for k, v in aux["mut"].items()]
    return drift, migration, mutation


def lift_cm(aux, epochs):
    """Return the five transfer matrices and five branch-length rows."""
    raise NotImplementedError
