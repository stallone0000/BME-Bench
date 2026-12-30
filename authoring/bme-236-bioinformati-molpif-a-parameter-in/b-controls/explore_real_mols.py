import ctypes, os, time
import numpy as np
from scipy.optimize import linear_sum_assignment
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign, rdMolTransforms
RDLogger.DisableLog("rdApp.*")

from explore_pareto import MAP_ATOM, compute_contacts, exact_dp, case_targets, eval_ensemble

HERE = os.path.dirname(os.path.abspath(__file__))
sa = ctypes.CDLL(os.path.join(HERE, "libsa_opt.so"))
sa.sa_refine_ensemble.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_double), ctypes.c_double,
    ctypes.POINTER(ctypes.c_double), ctypes.c_double,
    ctypes.POINTER(ctypes.c_double), ctypes.c_double,
    ctypes.POINTER(ctypes.c_double), ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_int, ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
]

# Diverse real drug-like molecules covering all elements in typeset.py (H, C, c, N, n, O, o, F, P, S, s, Cl)
DRUG_SMILES = [
    "CC(=O)Nc1ccc(OCC(=O)N2CCOCC2)cc1",                 # acetaminophen-morpholine analog
    "COc1ccc(cc1)C(=O)Nc2nccs2",                        # thiazole amide (s, n, c, O)
    "Cc1ccc(S(=O)(=O)Nc2cccc(F)c2)cc1",                 # fluorophenyl sulfonamide (S, F, O, N)
    "O=C(NCCc1c[nH]c2ccccc12)c3ccncc3",                 # tryptamine nicotinamide (n, c, N, O)
    "Fc1ccc(Cn2cnc3ccccc23)cc1Cl",                      # benzimidazole (F, Cl, n, c)
    "CC(C)Cc1ccc(C(C)C(=O)NCCO)cc1",                    # ibuprofen ethanolamide
    "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OC",             # quinazoline kinase inhibitor scaffold
    "O=C(O)c1ccccc1NC(=O)c2ccc(S(N)(=O)=O)cc2",         # sulfonamide benzoic acid
    "CCOc1ccc(NC(=O)CCc2ccoc2)cc1",                     # furan (o!) propionamide
    "COP(=O)(OC)CC(=O)Nc1ccc(Cl)cc1",                   # phosphonate (P!) amide
    "Cc1nc(NC(=O)c2ccc(F)cc2)sc1C",                     # aminothiazole (s, n, F)
    "CCN(CC)CCNC(=O)c1ccc(N)cc1",                       # procainamide
]

def run_sa(c, con, m, b, w, steps=40000, restarts=2):
    tgt = case_targets(c, con, m, b)
    H, N, _ = m.shape; P = c["pocket"].shape[0]
    xyz_f = np.ascontiguousarray(tgt["xyz_f"], dtype=np.float64)
    con_f = np.ascontiguousarray(tgt["con_f"], dtype=np.float64)
    kinds_f = np.ascontiguousarray(c["kinds"][:N], dtype=np.int32)
    adj_i = np.ascontiguousarray(c["graph"][:N, :N], dtype=np.int32)
    muX = np.ascontiguousarray(tgt["muX"]); muY = np.ascontiguousarray(tgt["muY"])
    muB = np.ascontiguousarray(tgt["muB"]); muR = np.ascontiguousarray(tgt["muR"])

    pose_p = m.sum((1, 2)) / N
    raw = pose_p * 8.0; counts = np.floor(raw).astype(int)
    rem = 8 - counts.sum()
    if rem > 0: counts[np.argsort(-(raw - counts))[:rem]] += 1
    init_poses = np.ascontiguousarray(np.repeat(np.arange(H), counts), dtype=np.int32)
    rem_m = m.copy() * 8.0; init_labels = np.zeros((8, N), dtype=np.int32)
    for s in range(8):
        _, col = linear_sum_assignment(-rem_m[init_poses[s]] - 0.1 * rem_m.sum(0))
        init_labels[s] = col
        for i in range(N): rem_m[init_poses[s], i, col[i]] -= 1.0

    best_e = None
    best_obj = 1e30
    for r in range(restarts):
        poses = init_poses.copy()
        labels = init_labels.copy()
        sa.sa_refine_ensemble(
            H, N, P,
            xyz_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            con_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            kinds_f.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            adj_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            muX.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tgt["varX"],
            muY.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tgt["varY"],
            muB.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tgt["varB"],
            muR.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tgt["varR"],
            w[0], w[1], w[2], w[3], steps, 10007 + 7919 * r,
            poses.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        e = eval_ensemble(poses, labels, tgt)
        obj = w[0]*e[0] + w[1]*e[1] + w[2]*e[2] + w[3]*e[3]
        if obj < best_obj:
            best_obj = obj
            best_e = e
    return best_e

def make_realistic_case(rng, smi, N_target, H_target, P_target, t_range, scale_range,
                        add_h=False, disconnected=False, torsion_deg=30.0, prior_alpha=2.0):
    mol = Chem.MolFromSmiles(smi)
    if add_h:
        mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(rng.integers(1, 100000))
    if AllChem.EmbedMolecule(mol, params) < 0:
        params.useRandomCoords = True
        AllChem.EmbedMolecule(mol, params)
    try:
        AllChem.MMFFOptimizeMolecule(mol)
    except Exception:
        pass
    conf0 = mol.GetConformer()
    L = mol.GetNumAtoms()
    N_target = min(N_target, L - 2)
    adj = np.zeros((L, L), dtype=int)
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u, v] = adj[v, u] = 1
    deg = adj.sum(axis=1)

    if disconnected and N_target >= 4:
        # Pick 2 separate pockets/components of free atoms (e.g., two terminal substituents)
        leaves = list(np.where(deg <= 2)[0])
        rng.shuffle(leaves)
        s1 = int(leaves[0])
        # Pick s2 far from s1 in graph
        dist = {s1: 0}; q = [s1]
        while q:
            u = q.pop(0)
            for v in np.where(adj[u] == 1)[0]:
                if v not in dist: dist[v] = dist[u] + 1; q.append(v)
        s2 = max(dist.keys(), key=lambda u: dist[u])
        n1 = N_target // 2
        n2 = N_target - n1
        def bfs_k(start, k, forbid):
            res = []; q = [start]; seen = {start}
            while q and len(res) < k:
                u = q.pop(0)
                if u in forbid: continue
                res.append(u)
                nbrs = list(np.where(adj[u] == 1)[0]); rng.shuffle(nbrs)
                for v in nbrs:
                    if v not in seen and v not in forbid:
                        seen.add(v); q.append(v)
            return res
        f1 = bfs_k(s1, n1, {s2})
        # Forbid f1 and neighbors of f1 so the two free components are truly disconnected
        forbid = set(f1)
        for u in f1:
            for v in np.where(adj[u] == 1)[0]: forbid.add(int(v))
        f2 = bfs_k(s2, n2, forbid)
        free_set = f1 + f2
        if len(free_set) < 2:
            free_set = bfs_k(s1, N_target, set())
    else:
        start = int(rng.choice(np.where(deg <= 2)[0]))
        free_set = []; q = [start]; seen = {start}
        while q and len(free_set) < N_target:
            u = q.pop(0); free_set.append(u)
            nbrs = list(np.where(adj[u] == 1)[0]); rng.shuffle(nbrs)
            for v in nbrs:
                if v not in seen: seen.add(v); q.append(v)

    N = len(free_set); free_s = set(free_set)
    fixed_set = [i for i in range(L) if i not in free_s]
    # Randomize order of free atoms and fixed atoms (CONTRACT: "Inputs may vary in atom order, rigid frame")
    rng.shuffle(free_set)
    rng.shuffle(fixed_set)
    order = free_set + fixed_set
    kinds = np.array([MAP_ATOM[(mol.GetAtomWithIdx(int(idx)).GetAtomicNum(),
                                bool(mol.GetAtomWithIdx(int(idx)).GetIsAromatic()))]
                      for idx in order], dtype=int)
    graph = adj[np.ix_(order, order)]
    base_xyz = np.array([[conf0.GetAtomPosition(int(idx)).x,
                          conf0.GetAtomPosition(int(idx)).y,
                          conf0.GetAtomPosition(int(idx)).z] for idx in order], dtype=np.float64)
    base_xyz -= base_xyz.mean(axis=0, keepdims=True)

    # Generate H poses by rotating rotatable sub-branches inside free atoms (keeping fixed atoms IDENTICAL!)
    xyz = np.repeat(base_xyz[None, :, :], H_target, axis=0)
    if H_target > 1:
        # Find rotatable single bonds either at free-fixed boundary or internal to free set
        # Pick up to 2 boundary/internal bonds and rotate only their distal free subtrees!
        rot_axes = []
        # Boundary bonds
        for f_i in range(N):
            for fx_i in range(N, L):
                if graph[f_i, fx_i]:
                    # Connected component of f_i inside free atoms
                    comp = []; q = [f_i]; vis = {f_i}
                    while q:
                        u = q.pop(0); comp.append(u)
                        for v in range(N):
                            if graph[u, v] and v not in vis:
                                vis.add(v); q.append(v)
                    rot_axes.append((fx_i, f_i, comp))
        # Also internal non-ring edges inside free set
        if rot_axes:
            # Deduplicate by component
            used_comps = set()
            unique_axes = []
            for fx_i, f_i, comp in rot_axes:
                key = tuple(sorted(comp))
                if key not in used_comps:
                    used_comps.add(key)
                    unique_axes.append((fx_i, f_i, comp))
            for h in range(H_target):
                if h == 0: continue
                for fx_i, f_i, comp in unique_axes:
                    origin = base_xyz[fx_i]
                    axis = base_xyz[f_i] - origin
                    nrm = np.linalg.norm(axis)
                    if nrm < 1e-6: continue
                    axis /= nrm
                    ang = rng.uniform(-torsion_deg, torsion_deg) * np.pi / 180.0
                    c, s = np.cos(ang), np.sin(ang)
                    pts = xyz[h, comp] - origin
                    kxv = np.cross(axis, pts)
                    kdv = np.sum(pts * axis, axis=-1, keepdims=True)
                    xyz[h, comp] = origin + pts * c + kxv * s + axis * kdv * (1.0 - c)

    # Random rigid frame (rotation + translation within |coord| < 30 A)
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(Q) < 0: Q[:, 0] *= -1
    shift = rng.uniform(-15.0, 15.0, size=(1, 1, 3))
    xyz = xyz @ Q.T + shift

    # Pocket heavy atoms placed at realistic receptor-ligand van der Waals / H-bond distances (3.0 - 5.8 A)
    center = xyz[:, :N, :].mean(axis=(0, 1))
    dirs = rng.standard_normal((P_target, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-12
    pocket = center + dirs * rng.uniform(3.0, 5.8, size=(P_target, 1))

    prior = rng.dirichlet(np.full(H_target, prior_alpha))
    t_val = float(rng.uniform(*t_range))
    scale_val = float(rng.uniform(*scale_range))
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

w = (1/0.00621, 1/0.0485, 1/0.0382, 1/0.01515)
rng = np.random.default_rng(2026)
for name, kw in [
    ("Heavy N=6  H=2 t=.10-.20", dict(N_target=6, H_target=2, P_target=10, t_range=(0.10, 0.20), scale_range=(1.8, 3.0), add_h=False, torsion_deg=25)),
    ("Heavy N=8  H=3 t=.08-.22", dict(N_target=8, H_target=3, P_target=12, t_range=(0.08, 0.22), scale_range=(1.8, 3.2), add_h=False, torsion_deg=25)),
    ("Heavy N=10 H=3 t=.08-.22", dict(N_target=10, H_target=3, P_target=14, t_range=(0.08, 0.22), scale_range=(1.8, 3.2), add_h=False, torsion_deg=20)),
    ("AddH  N=10 H=3 t=.08-.22", dict(N_target=10, H_target=3, P_target=14, t_range=(0.08, 0.22), scale_range=(1.8, 3.2), add_h=True,  torsion_deg=25)),
    ("AddH  N=12 H=4 t=.06-.20", dict(N_target=12, H_target=4, P_target=16, t_range=(0.06, 0.20), scale_range=(2.0, 3.5), add_h=True,  torsion_deg=20)),
    ("AddH  N=14 H=5 t=.05-.18", dict(N_target=14, H_target=5, P_target=20, t_range=(0.05, 0.18), scale_range=(2.0, 3.5), add_h=True,  torsion_deg=20)),
    ("Disc  N=8  H=3 t=.10-.25", dict(N_target=8, H_target=3, P_target=12, t_range=(0.10, 0.25), scale_range=(1.8, 3.0), add_h=False, disconnected=True, torsion_deg=25)),
    ("HiSNR N=8  H=2 t=.24-.32", dict(N_target=8, H_target=2, P_target=10, t_range=(0.24, 0.32), scale_range=(1.5, 2.2), add_h=True,  torsion_deg=20)),
]:
    es = []
    for k in range(40):
        c = make_realistic_case(rng, DRUG_SMILES[k % len(DRUG_SMILES)], **kw)
        con = compute_contacts(c["xyz"], c["pocket"])
        m, b, _ = exact_dp(c)
        es.append(run_sa(c, con, m, b, w, steps=40000, restarts=2))
    mn = np.mean(es, 0)
    tag = "PASS" if (mn[0]<=0.00621 and mn[1]<=0.0485 and mn[2]<=0.0382 and mn[3]<=0.01515) else "fail"
    print(f"{name:26s} | X={mn[0]:.5f} Y={mn[1]:.5f} B={mn[2]:.5f} R={mn[3]:.5f} | {tag}")
