"""Cohort calibration and the CPU history kernel."""

import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


@lru_cache(maxsize=1)
def _kernel():
    source = Path(__file__).with_name("dissemination_kernel.cpp")
    with tempfile.TemporaryDirectory(prefix="dissemination-") as directory:
        library = Path(directory) / "kernel.so"
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-shared", "-fPIC", str(source), "-o", str(library)],
            check=True,
        )
        kernel = ctypes.CDLL(str(library))
    handle = ctypes.c_void_p
    integers = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    kernel.patient_create.argtypes = [ctypes.c_int, ctypes.c_int, integers, integers, doubles, doubles]
    kernel.patient_create.restype = handle
    kernel.patient_free.argtypes = [handle]
    kernel.patient_free.restype = None
    kernel.patient_groups.argtypes = [handle]
    kernel.patient_groups.restype = ctypes.c_int
    kernel.patient_calibrate.argtypes = [handle, doubles]
    kernel.patient_calibrate.restype = None
    kernel.patient_panel.argtypes = [handle, doubles, integers, doubles]
    kernel.patient_panel.restype = ctypes.c_int
    return kernel


def _make_patient(kernel, tree, organs):
    adjacency, distance, leaves = tree
    k, w = leaves.shape
    n = adjacency.shape[0] - w
    parents = np.empty(n, dtype=np.int32)
    parents[0] = -1
    adjacency = adjacency.detach().numpy()
    parents[1:] = adjacency[:, 1:n].argmax(axis=0)
    edges = np.zeros(n, dtype=np.float64)
    edges[1:] = -np.log(0.01 + distance.detach().numpy()[parents[1:], np.arange(1, n)])
    attachments = adjacency[:, n:].argmax(axis=0)
    sites = leaves.detach().numpy().argmax(axis=0)
    witness_mask = np.zeros(n, dtype=np.int32)
    np.bitwise_or.at(witness_mask, attachments, 1 << sites)
    organ_costs = np.ascontiguousarray(-np.log(0.01 + organs.detach().numpy()))
    return kernel.patient_create(n, k, parents, witness_mask, edges, organ_costs), n


def _calibrate(tables):
    design = []
    target = np.zeros(3)
    for table in tables:
        scores = table[:, :3] - table[:, :3].min(axis=0)
        multiplicity, genetic, organ = table[:, 3:].T
        probability = 0.5 * (genetic / genetic.sum() + organ / organ.sum())
        target += probability @ scores
        design.append((scores, np.log(multiplicity / multiplicity.sum())))
    patient_weight = 1 / len(tables)
    target *= patient_weight

    def objective(theta):
        value = 0.04 * (theta @ theta) + target @ theta
        gradient = 0.08 * theta + target
        for scores, log_count in design:
            log_mass = log_count - scores @ theta
            normalizer = logsumexp(log_mass)
            value += patient_weight * normalizer
            gradient -= patient_weight * (np.exp(log_mass - normalizer) @ scores)
        return value, gradient

    fit = minimize(
        objective, np.full(3, 1 / 3), jac=True, method="SLSQP",
        bounds=[(0, 1)] * 3,
        constraints={"type": "eq", "fun": lambda theta: theta.sum() - 1, "jac": lambda theta: np.ones(3)},
        options={"ftol": 1e-13, "maxiter": 100},
    )
    theta = np.maximum(fit.x, 0)
    return theta / theta.sum()


def infer_cohort(trees, organs):
    kernel = _kernel()
    patients = []
    tables = []
    try:
        for tree, frequencies in zip(trees, organs, strict=True):
            handle, n = _make_patient(kernel, tree, frequencies)
            patients.append((handle, n))
            table = np.empty((kernel.patient_groups(handle), 6), dtype=np.float64)
            kernel.patient_calibrate(handle, table)
            tables.append(table)
        theta = _calibrate(tables)
        panels = []
        for handle, n in patients:
            labels = np.empty((6, n), dtype=np.int32)
            weights = np.empty(6, dtype=np.float64)
            size = kernel.patient_panel(handle, theta, labels, weights)
            panel_weights = weights[:size] / weights[:size].sum()
            panels.append(list(zip(labels[:size].tolist(), panel_weights.tolist(), strict=True)))
        return theta.tolist(), panels
    finally:
        for handle, _ in patients:
            kernel.patient_free(handle)
