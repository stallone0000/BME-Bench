import ctypes, os, subprocess
import numpy as np
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

from explore_quant import (
    SMILES, make_mol_case, compute_contacts, exact_dp, case_targets, eval_ensemble
)
from explore_diag import solve_pool_herding

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.join(HERE, "libtest_opt.so")
subprocess.check_call(["g++", "-O3", "-march=native", "-shared", "-fPIC",
                       os.path.join(HERE, "test_opt.cpp"), "-o", SO])
opt_lib = ctypes.CDLL(SO)
opt_lib.refine_ensemble.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_double), ctypes.c_double,
    ctypes.POINTER(ctypes.c_double), ctypes.c_double,
    ctypes.POINTER(ctypes.c_double), ctypes.c_double,
    ctypes.POINTER(ctypes.c_double), ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
]

def run_opt(case, contacts, mass, bonds, rng, weights=(1/0.00621, 1/0.0485, 1/0.0382, 1/0.01515), M=256):
    poses, labels, e_pool, e_iid = solve_pool_herding(case, contacts, mass, bonds, rng, M=M, weights=weights)
    tgt = case_targets(case, contacts, mass, bonds)
    H, N, _ = mass.shape
    P = case["pocket"].shape[0]
    p_c = np.ascontiguousarray(poses, dtype=np.int32)
    l_c = np.ascontiguousarray(labels, dtype=np.int32)
    xyz_f = np.ascontiguousarray(tgt["xyz_f"], dtype=np.float64)
    con_f = np.ascontiguousarray(tgt["con_f"], dtype=np.float64)
    kinds_f = np.ascontiguousarray(case["kinds"][:N], dtype=np.int32)
    adj = np.ascontiguousarray(case["graph"][:N, :N], dtype=np.int32)
    muX = np.ascontiguousarray(tgt["muX"], dtype=np.float64)
    muY = np.ascontiguousarray(tgt["muY"], dtype=np.float64)
    muB = np.ascontiguousarray(tgt["muB"], dtype=np.float64)
    muR = np.ascontiguousarray(tgt["muR"], dtype=np.float64)
    opt_lib.refine_ensemble(
        H, N, P,
        xyz_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        con_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        kinds_f.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        adj.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        muX.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tgt["varX"],
        muY.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tgt["varY"],
        muB.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tgt["varB"],
        muR.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tgt["varR"],
        weights[0], weights[1], weights[2], weights[3],
        30,
        p_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        l_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    return e_pool, eval_ensemble(p_c, l_c, tgt)

rng = np.random.default_rng(123)
for name, cfg in [
    ("N=6, H=3, t=0.12, s=2.5", (6, 3, 12, 0.12, 2.5, 50.0)),
    ("N=10, H=4, t=0.10, s=2.5", (10, 4, 16, 0.10, 2.5, 60.0)),
    ("N=12, H=4, t=0.08, s=2.5", (12, 4, 18, 0.08, 2.5, 70.0)),
    ("N=14, H=5, t=0.06, s=3.0", (14, 5, 20, 0.06, 3.0, 80.0)),
    ("N=10, H=3, t=0.22, s=2.5", (10, 3, 14, 0.22, 2.5, 45.0)),
    ("N=10, H=3, t=0.30, s=2.0", (10, 3, 14, 0.30, 2.0, 40.0)),
    ("N=8, H=1, t=0.15, s=2.0",  (8, 1, 10, 0.15, 2.0, 0.0)),
    ("N=10, H=4, t=0.15, s=1.8", (10, 4, 12, 0.15, 1.8, 40.0)),
    ("N=8, H=3, t=0.18, s=2.2",  (8, 3, 10, 0.18, 2.2, 35.0)),
    ("N=12, H=3, t=0.18, s=2.0", (12, 3, 12, 0.18, 2.0, 45.0)),
]:
    N_t, H_t, P_t, tv, sv, deg = cfg
    ep, eo = [], []
    for k in range(30):
        case = make_mol_case(rng, SMILES[k % len(SMILES)], N_t, H_t, P_t, tv, sv, deg)
        contacts = compute_contacts(case["xyz"], case["pocket"])
        mass, bonds, _ = exact_dp(case)
        e1, e2 = run_opt(case, contacts, mass, bonds, rng, M=256)
        ep.append(e1); eo.append(e2)
    mp, mo = np.mean(ep, 0), np.mean(eo, 0)
    print(f"{name:26s} | Pool+2opt: X={mo[0]:.5f} Y={mo[1]:.5f} B={mo[2]:.5f} R={mo[3]:.5f}")
