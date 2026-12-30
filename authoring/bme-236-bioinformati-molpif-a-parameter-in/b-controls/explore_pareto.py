import ctypes, os
import numpy as np
from scipy.special import gammaln, digamma
from scipy.optimize import linear_sum_assignment
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(HERE, "libexact_ref.so"))
lib.exact_posterior.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
]
opt_lib = ctypes.CDLL(os.path.join(HERE, "libtest_opt.so"))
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

MAP_ATOM = {
    (1, False): 0, (6, False): 1, (6, True): 2,
    (7, False): 3, (7, True): 4, (8, False): 5, (8, True): 6,
    (9, False): 7, (15, False): 8, (15, True): 9,
    (16, False): 10, (16, True): 11, (17, False): 12,
}
SMILES = [
    "CC(=O)Nc1ccc(OCC(=O)N2CCOCC2)cc1",
    "COc1ccc(cc1)C(=O)Nc2nccs2",
    "Cc1ccc(S(=O)(=O)Nc2cccc(F)c2)cc1",
    "O=C(NCCc1c[nH]c2ccccc12)c3ccncc3",
    "Fc1ccc(Cn2cnc3ccccc23)cc1Cl",
    "CC(C)Cc1ccc(C(C)C(=O)NCCO)cc1",
    "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OC",
    "O=C(O)c1ccccc1NC(=O)c2ccc(S(N)(=O)=O)cc2",
]

def dirichlet_kl(q, r):
    a1 = 0.64 * q + 0.36 / 13.0
    a2 = 0.64 * r + 0.36 / 13.0
    return np.sum(gammaln(a2) - gammaln(a1) + (a1 - a2) * digamma(a1), axis=-1)

def compute_contacts(xyz, pocket):
    diff = xyz[:, :, None, :] - pocket[None, None, :, :]
    d = np.sqrt(np.sum(diff * diff, axis=-1))
    return np.exp(-0.5 * (d - 3.5) ** 2)

def exact_dp(case):
    xyz = case["xyz"]; kinds = case["kinds"]
    t = float(case["time"]); scale = float(case["scale"])
    obs = case["obs"]; simplex = case["simplex"]
    H, L, _ = xyz.shape; N = obs.shape[0]
    v = 0.009 ** t
    mean_pos = ((1.0 - v) / scale) * xyz[:, :N, :]
    diff = obs[None, :, None, :] - mean_pos[:, None, :, :]
    logL = -0.5 / v * np.sum(diff * diff, axis=-1) + ((1.0 - v) * np.log(simplex[:, kinds[:N]]))[None, :, :]
    logL = np.ascontiguousarray(logL, dtype=np.float64)
    prior = np.ascontiguousarray(case["prior"], dtype=np.float64)
    adj = np.ascontiguousarray(case["graph"][:N, :N], dtype=np.int32)
    mass = np.empty((H, N, N), dtype=np.float64)
    bonds = np.empty((N, N), dtype=np.float64)
    pprob = np.empty((H,), dtype=np.float64)
    lib.exact_posterior(
        H, N,
        logL.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        prior.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        adj.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        mass.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bonds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pprob.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return mass, bonds, pprob

def case_targets(case, contacts, mass, bonds):
    H, L, _ = case["xyz"].shape; N = case["obs"].shape[0]
    xyz_f = case["xyz"][:, :N, :]
    con_f = contacts[:, :N, :]
    kinds_f = case["kinds"][:N]
    onehot = np.eye(13, dtype=np.float64)[kinds_f]
    muX = np.einsum("hia,had->id", mass, xyz_f)
    varX = max(1e-8, float(np.einsum("hia,hiad->", mass, (xyz_f[:, None, :, :] - muX[None, :, None, :]) ** 2)))
    muY = mass.sum(axis=0) @ onehot
    eye13 = np.eye(13, dtype=np.float64)
    varY = max(1e-8, float(np.sum(muY * dirichlet_kl(eye13[None, :, :], muY[:, None, :]))))
    muB = bonds
    varB = max(1e-8, float(np.sum(muB * (1.0 - muB))))
    muR = np.einsum("hia,hap->ip", mass, con_f)
    varR = max(1e-8, float(np.einsum("hia,hiap->", mass, (con_f[:, None, :, :] - muR[None, :, None, :]) ** 2)))
    return dict(muX=muX, varX=varX, muY=muY, varY=varY, muB=muB, varB=varB, muR=muR, varR=varR,
                xyz_f=xyz_f, con_f=con_f, onehot=onehot, adj=case["graph"][:N, :N].astype(np.float64))

def eval_ensemble(poses, labels, tgt):
    X = np.array([tgt["xyz_f"][poses[s], labels[s]] for s in range(8)])
    Y = np.array([tgt["onehot"][labels[s]] for s in range(8)])
    B = np.array([tgt["adj"][np.ix_(labels[s], labels[s])] for s in range(8)])
    R = np.array([tgt["con_f"][poses[s], labels[s]] for s in range(8)])
    eX = float(np.sum((X.mean(0) - tgt["muX"]) ** 2)) / tgt["varX"]
    eY = float(np.sum(dirichlet_kl(Y.mean(0), tgt["muY"]))) / tgt["varY"]
    eB = float(np.sum((B.mean(0) - tgt["muB"]) ** 2)) / tgt["varB"]
    eR = float(np.sum((R.mean(0) - tgt["muR"]) ** 2)) / tgt["varR"]
    return eX, eY, eB, eR

def make_mol_case(rng, smi, N_target, H_target, P_target, t_val, scale_val, torsion_deg=60.0):
    mol = Chem.MolFromSmiles(smi)
    if mol.GetNumAtoms() < N_target + 4:
        mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(rng.integers(1, 100000))
    AllChem.EmbedMolecule(mol, params)
    AllChem.MMFFOptimizeMolecule(mol)
    conf0 = mol.GetConformer()
    L = mol.GetNumAtoms()
    adj = np.zeros((L, L), dtype=int)
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u, v] = adj[v, u] = 1
    deg = adj.sum(axis=1)
    start = int(rng.choice(np.where(deg <= 2)[0]))
    free_set = []; q = [start]; seen = {start}
    while q and len(free_set) < N_target:
        u = q.pop(0); free_set.append(u)
        nbrs = list(np.where(adj[u] == 1)[0]); rng.shuffle(nbrs)
        for v in nbrs:
            if v not in seen: seen.add(v); q.append(v)
    N = len(free_set); free_s = set(free_set)
    fixed_set = [i for i in range(L) if i not in free_s]
    order = free_set + fixed_set
    kinds = np.array([MAP_ATOM[(mol.GetAtomWithIdx(int(idx)).GetAtomicNum(),
                                bool(mol.GetAtomWithIdx(int(idx)).GetIsAromatic()))]
                      for idx in order], dtype=int)
    graph = adj[np.ix_(order, order)]
    base_xyz = np.array([[conf0.GetAtomPosition(int(idx)).x,
                          conf0.GetAtomPosition(int(idx)).y,
                          conf0.GetAtomPosition(int(idx)).z] for idx in order], dtype=np.float64)
    base_xyz -= base_xyz.mean(axis=0, keepdims=True)
    attach = None
    for f_i in range(N):
        for fx_i in range(N, L):
            if graph[f_i, fx_i]: attach = (fx_i, f_i); break
        if attach: break
    xyz = np.repeat(base_xyz[None, :, :], H_target, axis=0)
    if H_target > 1 and attach is not None:
        origin = base_xyz[attach[0]]
        axis = base_xyz[attach[1]] - origin
        axis /= np.linalg.norm(axis) + 1e-12
        angles = np.linspace(-torsion_deg, torsion_deg, H_target) * np.pi / 180.0
        for h, ang in enumerate(angles):
            c, s = np.cos(ang), np.sin(ang)
            v = base_xyz[:N] - origin
            kxv = np.cross(axis, v)
            kdv = np.sum(v * axis, axis=-1, keepdims=True)
            xyz[h, :N] = origin + v * c + kxv * s + axis * kdv * (1.0 - c)
    center = xyz[:, :N, :].mean(axis=(0, 1))
    dirs = rng.standard_normal((P_target, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-12
    pocket = center + dirs * rng.uniform(3.0, 5.5, size=(P_target, 1))
    prior = rng.dirichlet(np.full(H_target, 2.0))
    v = 0.009 ** t_val
    h_star = int(rng.choice(H_target, p=prior))
    A_star = rng.permutation(N)
    obs = ((1.0 - v) / scale_val) * xyz[h_star, A_star] + np.sqrt(v) * rng.standard_normal((N, 3))
    simplex = np.empty((N, 13))
    for i in range(N):
        alpha = np.full(13, v / 13.0)
        alpha[kinds[A_star[i]]] += 1.0 - v
        s = np.maximum(rng.dirichlet(alpha), 1e-300)
        simplex[i] = s / s.sum()
    return dict(xyz=xyz, kinds=kinds, graph=graph, pocket=pocket,
                prior=prior, time=np.array(t_val), scale=np.array(scale_val),
                obs=obs, simplex=simplex)

def solve_with_weights(case, contacts, mass, bonds, weights):
    tgt = case_targets(case, contacts, mass, bonds)
    H, N, _ = mass.shape; P = case["pocket"].shape[0]
    wX, wY, wB, wR = weights
    xyz_f = np.ascontiguousarray(tgt["xyz_f"], dtype=np.float64)
    con_f = np.ascontiguousarray(tgt["con_f"], dtype=np.float64)
    kinds_f = np.ascontiguousarray(case["kinds"][:N], dtype=np.int32)
    adj_i = np.ascontiguousarray(case["graph"][:N, :N], dtype=np.int32)
    muX, varX = np.ascontiguousarray(tgt["muX"]), tgt["varX"]
    muY, varY = np.ascontiguousarray(tgt["muY"]), tgt["varY"]
    muB, varB = np.ascontiguousarray(tgt["muB"]), tgt["varB"]
    muR, varR = np.ascontiguousarray(tgt["muR"]), tgt["varR"]
    # Start from greedy marginal matching
    pose_p = mass.sum(axis=(1, 2)) / N
    raw = pose_p * 8.0; counts = np.floor(raw).astype(int)
    rem = 8 - counts.sum()
    if rem > 0: counts[np.argsort(-(raw - counts))[:rem]] += 1
    poses = np.ascontiguousarray(np.repeat(np.arange(H), counts), dtype=np.int32)
    rem_m = mass.copy() * 8.0
    labels = np.zeros((8, N), dtype=np.int32)
    for s in range(8):
        _, col = linear_sum_assignment(-rem_m[poses[s]] - 0.1 * rem_m.sum(0))
        labels[s] = col
        for i in range(N): rem_m[poses[s], i, col[i]] -= 1.0
    opt_lib.refine_ensemble(
        H, N, P,
        xyz_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        con_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        kinds_f.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        adj_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        muX.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), varX,
        muY.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), varY,
        muB.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), varB,
        muR.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), varR,
        wX, wY, wB, wR, 50,
        poses.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    return eval_ensemble(poses, labels, tgt)

if __name__ == "__main__":
    rng = np.random.default_rng(7)
    cases = [make_mol_case(rng, SMILES[k % len(SMILES)], 10, 3, 14, 0.16, 2.5, 45.0) for k in range(40)]
    pre = []
    for c in cases:
        con = compute_contacts(c["xyz"], c["pocket"])
        m, b, _ = exact_dp(c)
        pre.append((c, con, m, b))
    for label, w in [
        ("X-only",       (1.0, 0.0, 0.0, 0.0)),
        ("Y-only",       (0.0, 1.0, 0.0, 0.0)),
        ("B-only",       (0.0, 0.0, 1.0, 0.0)),
        ("R-only",       (0.0, 0.0, 0.0, 1.0)),
        ("Balanced-inv", (1/0.00621, 1/0.0485, 1/0.0382, 1/0.01515)),
        ("Heavy-XR",     (4/0.00621, 1/0.0485, 1/0.0382, 2/0.01515)),
        ("Heavy-X",      (10/0.00621, 1/0.0485, 1/0.0382, 1/0.01515)),
        ("Heavy-R",      (1/0.00621, 1/0.0485, 1/0.0382, 6/0.01515)),
    ]:
        es = np.array([solve_with_weights(c, con, m, b, w) for c, con, m, b in pre])
        mn = es.mean(0)
        print(f"{label:14s} | X={mn[0]:.5f} (<=.00621)  Y={mn[1]:.5f} (<=.0485)  B={mn[2]:.5f} (<=.0382)  R={mn[3]:.5f} (<=.01515)")
