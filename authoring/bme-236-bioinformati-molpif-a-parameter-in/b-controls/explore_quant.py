import ctypes, os, time
import numpy as np
from scipy.special import gammaln, digamma
from scipy.optimize import linear_sum_assignment
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(HERE, "libexact_ref.so"))
lib.exact_posterior.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
]
lib.exact_posterior.restype = ctypes.c_int

MAP_ATOM = {
    (1, False): 0, (6, False): 1, (6, True): 2,
    (7, False): 3, (7, True): 4, (8, False): 5, (8, True): 6,
    (9, False): 7, (15, False): 8, (15, True): 9,
    (16, False): 10, (16, True): 11, (17, False): 12,
}

def dirichlet_kl(q, r):
    # q, r: (..., 13)
    a1 = 0.64 * q + 0.36 / 13.0
    a2 = 0.64 * r + 0.36 / 13.0
    # sum(a1) == sum(a2) == 1.0, so lgamma(sum1)-lgamma(sum2)=0, digamma(sum1) cancels
    return np.sum(gammaln(a2) - gammaln(a1) + (a1 - a2) * digamma(a1), axis=-1)

def compute_contacts(xyz, pocket):
    # xyz: (H, L, 3), pocket: (P, 3)
    diff = xyz[:, :, None, :] - pocket[None, None, :, :]
    d = np.sqrt(np.sum(diff * diff, axis=-1))
    return np.exp(-0.5 * (d - 3.5) ** 2)

def compute_logL(case):
    xyz = case["xyz"]
    kinds = case["kinds"]
    t = float(case["time"])
    scale = float(case["scale"])
    obs = case["obs"]
    simplex = case["simplex"]
    N = obs.shape[0]
    v = 0.009 ** t
    mean_pos = ((1.0 - v) / scale) * xyz[:, :N, :]
    diff = obs[None, :, None, :] - mean_pos[:, None, :, :]
    log_pos = -0.5 / v * np.sum(diff * diff, axis=-1)
    log_type = (1.0 - v) * np.log(simplex[:, kinds[:N]])
    return log_pos + log_type[None, :, :]

def exact_dp(case):
    logL = np.ascontiguousarray(compute_logL(case), dtype=np.float64)
    prior = np.ascontiguousarray(case["prior"], dtype=np.float64)
    H, N, _ = logL.shape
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
    H, L, _ = case["xyz"].shape
    N = case["obs"].shape[0]
    P = case["pocket"].shape[0]
    xyz_f = case["xyz"][:, :N, :]       # (H, N, 3)
    con_f = contacts[:, :N, :]          # (H, N, P)
    kinds_f = case["kinds"][:N]         # (N,)
    onehot = np.eye(13, dtype=np.float64)[kinds_f]  # (N, 13)

    muX = np.einsum("hia,had->id", mass, xyz_f)
    varX = np.einsum("hia,hiad->", mass, (xyz_f[:, None, :, :] - muX[None, :, None, :]) ** 2)
    varX = max(1e-8, float(varX))

    m_ia = mass.sum(axis=0)  # (N, N)
    muY = m_ia @ onehot      # (N, 13)
    # E[K(Y[i], muY[i])] = sum_c muY[i,c] K(e_c, muY[i])
    eye13 = np.eye(13, dtype=np.float64)
    kl_mat = dirichlet_kl(eye13[None, :, :], muY[:, None, :])  # (N, 13)
    varY = max(1e-8, float(np.sum(muY * kl_mat)))

    muB = bonds
    varB = max(1e-8, float(np.sum(muB * (1.0 - muB))))

    muR = np.einsum("hia,hap->ip", mass, con_f)
    varR = np.einsum("hia,hiap->", mass, (con_f[:, None, :, :] - muR[None, :, None, :]) ** 2)
    varR = max(1e-8, float(varR))

    return dict(muX=muX, varX=varX, muY=muY, varY=varY, muB=muB, varB=varB, muR=muR, varR=varR,
                xyz_f=xyz_f, con_f=con_f, onehot=onehot, adj=case["graph"][:N, :N].astype(np.float64))

def eval_ensemble(poses, labels, tgt):
    # poses: (8,), labels: (8, N)
    N = labels.shape[1]
    X = np.array([tgt["xyz_f"][poses[s], labels[s]] for s in range(8)])
    Y = np.array([tgt["onehot"][labels[s]] for s in range(8)])
    B = np.array([tgt["adj"][np.ix_(labels[s], labels[s])] for s in range(8)])
    R = np.array([tgt["con_f"][poses[s], labels[s]] for s in range(8)])
    avgX, avgY, avgB, avgR = X.mean(0), Y.mean(0), B.mean(0), R.mean(0)
    eX = float(np.sum((avgX - tgt["muX"]) ** 2)) / tgt["varX"]
    eY = float(np.sum(dirichlet_kl(avgY, tgt["muY"]))) / tgt["varY"]
    eB = float(np.sum((avgB - tgt["muB"]) ** 2)) / tgt["varB"]
    eR = float(np.sum((avgR - tgt["muR"]) ** 2)) / tgt["varR"]
    return eX, eY, eB, eR

def solve_greedy_and_2opt(case, contacts, mass, bonds, weights=(1/0.00621, 1/0.0485, 1/0.0382, 1/0.01515), do_2opt=True):
    tgt = case_targets(case, contacts, mass, bonds)
    H, N, _ = mass.shape
    wX, wY, wB, wR = weights
    # Initialize 8 particles greedily using linear sum assignment on marginal residual
    # First pick pose counts matching pose marginal mass.sum((1,2))/N
    pose_p = mass.sum(axis=(1, 2)) / N
    # Largest remainder apportionment for 8 poses
    raw = pose_p * 8.0
    counts = np.floor(raw).astype(int)
    rem = 8 - counts.sum()
    if rem > 0:
        idx = np.argsort(-(raw - counts))[:rem]
        counts[idx] += 1
    poses = np.repeat(np.arange(H), counts)

    # Greedy assignment per particle s=0..7 matching residual mass
    rem_mass = mass.copy() * 8.0  # target counts per (h, i, a)
    labels = np.zeros((8, N), dtype=int)
    for s in range(8):
        h = poses[s]
        # Prefer high remaining conditional mass given h
        cost = -rem_mass[h] - 0.15 * rem_mass.sum(axis=0)
        _, col = linear_sum_assignment(cost)
        labels[s] = col
        for i in range(N):
            rem_mass[h, i, col[i]] -= 1.0

    if not do_2opt:
        return poses, labels, eval_ensemble(poses, labels, tgt)

    # Coordinate descent: pose switches + 2-opt swaps
    def obj(p, l):
        eX, eY, eB, eR = eval_ensemble(p, l, tgt)
        return wX * eX + wY * eY + wB * eB + wR * eR

    cur_obj = obj(poses, labels)
    for it in range(15):
        improved = False
        # Pose switches
        if H > 1:
            for s in range(8):
                orig_h = poses[s]
                best_h = orig_h
                for h2 in range(H):
                    if h2 == orig_h: continue
                    poses[s] = h2
                    val = obj(poses, labels)
                    if val < cur_obj - 1e-12:
                        cur_obj = val
                        best_h = h2
                        improved = True
                poses[s] = best_h
        # 2-opt swaps
        for s in range(8):
            for i in range(N):
                for j in range(i + 1, N):
                    labels[s, i], labels[s, j] = labels[s, j], labels[s, i]
                    val = obj(poses, labels)
                    if val < cur_obj - 1e-12:
                        cur_obj = val
                        improved = True
                    else:
                        labels[s, i], labels[s, j] = labels[s, j], labels[s, i]
        if not improved:
            break
    return poses, labels, eval_ensemble(poses, labels, tgt)

# Build a small pool of real RDKit drug-like ligands with rotatable bonds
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

def make_mol_case(rng, smi, N_target, H_target, P_target, t_val, scale_val, torsion_deg=60.0):
    mol = Chem.MolFromSmiles(smi)
    # Keep heavy atoms (or add a few explicit H if needed)
    if mol.GetNumAtoms() < N_target + 4:
        mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(rng.integers(1, 100000))
    AllChem.EmbedMolecule(mol, params)
    AllChem.MMFFOptimizeMolecule(mol)
    conf0 = mol.GetConformer()
    L = mol.GetNumAtoms()
    # Find a connected free subset of size N_target via BFS from a peripheral atom
    adj = np.zeros((L, L), dtype=int)
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u, v] = adj[v, u] = 1
    deg = adj.sum(axis=1)
    start = int(rng.choice(np.where(deg <= 2)[0]))
    free_set = []
    q = [start]
    seen = {start}
    while q and len(free_set) < N_target:
        u = q.pop(0)
        free_set.append(u)
        nbrs = list(np.where(adj[u] == 1)[0])
        rng.shuffle(nbrs)
        for v in nbrs:
            if v not in seen:
                seen.add(v)
                q.append(v)
    N = len(free_set)
    free_s = set(free_set)
    fixed_set = [i for i in range(L) if i not in free_s]
    order = free_set + fixed_set
    # Reindex
    kinds = np.array([MAP_ATOM[(mol.GetAtomWithIdx(int(idx)).GetAtomicNum(),
                                bool(mol.GetAtomWithIdx(int(idx)).GetIsAromatic()))]
                      for idx in order], dtype=int)
    graph = adj[np.ix_(order, order)]
    base_xyz = np.array([[conf0.GetAtomPosition(int(idx)).x,
                          conf0.GetAtomPosition(int(idx)).y,
                          conf0.GetAtomPosition(int(idx)).z] for idx in order], dtype=np.float64)
    base_xyz -= base_xyz.mean(axis=0, keepdims=True)
    # Generate H poses by rotating free atoms around the attachment bond (keeping fixed_set rigid!)
    # Find boundary bond between free and fixed
    attach = None
    for f_i in range(N):
        for fx_i in range(N, L):
            if graph[f_i, fx_i]:
                attach = (fx_i, f_i)
                break
        if attach: break
    xyz = np.repeat(base_xyz[None, :, :], H_target, axis=0)
    if H_target > 1 and attach is not None:
        origin = base_xyz[attach[0]]
        axis = base_xyz[attach[1]] - origin
        axis /= np.linalg.norm(axis) + 1e-12
        angles = np.linspace(-torsion_deg, torsion_deg, H_target) * np.pi / 180.0
        for h, ang in enumerate(angles):
            # Rodrigues rotation of free atoms around axis through origin
            c, s = np.cos(ang), np.sin(ang)
            v = base_xyz[:N] - origin
            kxv = np.cross(axis, v)
            kdv = np.sum(v * axis, axis=-1, keepdims=True)
            xyz[h, :N] = origin + v * c + kxv * s + axis * kdv * (1.0 - c)
    # Pocket atoms placed around free atoms at 3.0-5.0 A
    center = xyz[:, :N, :].mean(axis=(0, 1))
    dirs = rng.standard_normal((P_target, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-12
    radii = rng.uniform(3.0, 5.5, size=(P_target, 1))
    pocket = center + dirs * radii

    prior = rng.dirichlet(np.full(H_target, 2.0))
    v = 0.009 ** t_val
    h_star = int(rng.choice(H_target, p=prior))
    A_star = rng.permutation(N)
    obs = ((1.0 - v) / scale_val) * xyz[h_star, A_star] + np.sqrt(v) * rng.standard_normal((N, 3))
    simplex = np.empty((N, 13))
    for i in range(N):
        alpha = np.full(13, v / 13.0)
        alpha[kinds[A_star[i]]] += 1.0 - v
        s = rng.dirichlet(alpha)
        s = np.maximum(s, 1e-300)
        s /= s.sum()
        simplex[i] = s
    return dict(xyz=xyz, kinds=kinds, graph=graph, pocket=pocket,
                prior=prior, time=np.array(t_val), scale=np.array(scale_val),
                obs=obs, simplex=simplex)

rng = np.random.default_rng(123)
for name, cfg in [
    ("N=6, H=3, t=0.12, s=2.5", (6, 3, 12, 0.12, 2.5, 50.0)),
    ("N=10, H=4, t=0.10, s=2.5", (10, 4, 16, 0.10, 2.5, 60.0)),
    ("N=12, H=4, t=0.08, s=2.5", (12, 4, 18, 0.08, 2.5, 70.0)),
    ("N=14, H=5, t=0.06, s=3.0", (14, 5, 20, 0.06, 3.0, 80.0)),
    ("N=10, H=3, t=0.22, s=2.5", (10, 3, 14, 0.22, 2.5, 45.0)),
    ("N=10, H=3, t=0.30, s=2.0", (10, 3, 14, 0.30, 2.0, 40.0)),
]:
    N_t, H_t, P_t, tv, sv, deg = cfg
    errs_g = []
    errs_2 = []
    for k in range(30):
        case = make_mol_case(rng, SMILES[k % len(SMILES)], N_t, H_t, P_t, tv, sv, deg)
        contacts = compute_contacts(case["xyz"], case["pocket"])
        mass, bonds, _ = exact_dp(case)
        _, _, eg = solve_greedy_and_2opt(case, contacts, mass, bonds, do_2opt=False)
        _, _, e2 = solve_greedy_and_2opt(case, contacts, mass, bonds, do_2opt=True)
        errs_g.append(eg)
        errs_2.append(e2)
    mg = np.mean(errs_g, axis=0)
    m2 = np.mean(errs_2, axis=0)
    print(f"{name:28s} | Greedy: X={mg[0]:.5f} Y={mg[1]:.5f} B={mg[2]:.5f} R={mg[3]:.5f} | 2-opt: X={m2[0]:.5f} Y={m2[1]:.5f} B={m2[2]:.5f} R={m2[3]:.5f}")
