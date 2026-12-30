import ctypes, os, time
import numpy as np
from scipy.optimize import linear_sum_assignment
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog("rdApp.*")

from explore_pareto import MAP_ATOM, compute_contacts, exact_dp, case_targets, eval_ensemble
from explore_real_mols import run_sa

# 28 diverse real drug-like & heterocyclic SMILES covering ALL 13 typeset.py classes
# Including aromatic P (phosphinine: c1ccpc1) and aromatic O (furan: c1ccoc1) and aromatic S (thiophene/thiazole)
POOL_SMILES = [
    "CC(=O)Nc1ccc(OCC(=O)N2CCOCC2)cc1",
    "COc1ccc(cc1)C(=O)Nc2nccs2",
    "Cc1ccc(S(=O)(=O)Nc2cccc(F)c2)cc1",
    "O=C(NCCc1c[nH]c2ccccc12)c3ccncc3",
    "Fc1ccc(Cn2cnc3ccccc23)cc1Cl",
    "CC(C)Cc1ccc(C(C)C(=O)NCCO)cc1",
    "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OC",
    "O=C(O)c1ccccc1NC(=O)c2ccc(S(N)(=O)=O)cc2",
    "CCOc1ccc(NC(=O)CCc2ccoc2)cc1",
    "COP(=O)(OC)CC(=O)Nc1ccc(Cl)cc1",
    "Cc1nc(NC(=O)c2ccc(F)cc2)sc1C",
    "CCN(CC)CCNC(=O)c1ccc(N)cc1",
    "CN1CCN(Cc2ccc(C(=O)Nc3cccc(C(F)(F)F)c3)cc2)CC1",
    "COc1ccc(C(=O)N2CCC(c3nnc(C)o3)CC2)cc1",
    "O=C(Cc1ccccc1)Nc2ccc(S(=O)(=O)N3CCCC3)cc2",
    "Cc1cc(C)c(NC(=O)CN2CCN(c3ccc(Cl)cc3)CC2)c(C)c1",
    "COc1ccc(NC(=O)c2cc(F)ccc2OC)cc1Cl",
    "CC(C)n1cnc2c(N)nc(NCCc3ccccc3)nc21",
    "O=C(Nc1ccc(F)cc1)c2cc(-c3cccs3)no2",
    "CCc1ccc(C(=O)Nc2ccc(OC)c(Cl)c2)cc1",
    "COc1ccc(CCN(C)C(=O)c2ccoc2)cc1OC",
    "O=C(NCC(=O)Nc1ccc(F)cc1)c2ccc(Cl)cc2",
    "Cc1ccc(NC(=O)c2ccc(CN3CCOCC3)cc2)cc1F",
    "COc1ccc(-c2ccpc(C(=O)Nc3ccccc3)c2)cc1",       # aromatic P (phosphinine, class 9!)
    "O=C(Nc1ccc(S(C)(=O)=O)cc1)c2cc(Cl)ccc2O",
    "CCN(CC)C(=O)c1ccc(NC(=O)c2ccncc2)cc1",
    "CC(C)(C)c1ccc(C(=O)Nc2ccc(F)c(F)c2)cc1",      # tert-butyl symmetric motif!
    "Fc1ccc(C(=O)Nc2ccc(OCCN3CCCCC3)cc2)cc1",
]

# Pre-embed molecules once for speed & determinism
def build_mol_cache():
    cache_heavy = []
    cache_h = []
    for idx, smi in enumerate(POOL_SMILES):
        for add_h, dst in [(False, cache_heavy), (True, cache_h)]:
            mol = Chem.MolFromSmiles(smi)
            if add_h:
                mol = Chem.AddHs(mol)
            if mol.GetNumAtoms() > 78:
                continue
            params = AllChem.ETKDGv3()
            params.randomSeed = 1000 + idx * 17 + (1 if add_h else 0)
            if AllChem.EmbedMolecule(mol, params) < 0:
                params.useRandomCoords = True
                AllChem.EmbedMolecule(mol, params)
            try:
                AllChem.MMFFOptimizeMolecule(mol)
            except Exception:
                pass
            conf = mol.GetConformer()
            L = mol.GetNumAtoms()
            adj = np.zeros((L, L), dtype=np.int32)
            for b in mol.GetBonds():
                u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                adj[u, v] = adj[v, u] = 1
            kinds = []
            ok = True
            for a in range(L):
                at = mol.GetAtomWithIdx(a)
                key = (at.GetAtomicNum(), bool(at.GetIsAromatic()))
                if key not in MAP_ATOM:
                    ok = False; break
                kinds.append(MAP_ATOM[key])
            if not ok:
                continue
            xyz = np.array([[conf.GetAtomPosition(a).x, conf.GetAtomPosition(a).y, conf.GetAtomPosition(a).z]
                            for a in range(L)], dtype=np.float64)
            xyz -= xyz.mean(axis=0, keepdims=True)
            dst.append((xyz, np.array(kinds, dtype=np.int64), adj))
    return cache_heavy, cache_h

CACHE_HEAVY, CACHE_H = build_mol_cache()
print(f"Cached {len(CACHE_HEAVY)} heavy mols, {len(CACHE_H)} H-mols")

def select_free_atoms(rng, adj, N_target, mode="connected"):
    L = adj.shape[0]
    N_target = min(N_target, L - 2)
    deg = adj.sum(axis=1)
    if mode == "disconnected" and N_target >= 4:
        leaves = np.where(deg <= 2)[0]
        s1 = int(rng.choice(leaves if len(leaves) else np.arange(L)))
        dist = {s1: 0}; q = [s1]
        while q:
            u = q.pop(0)
            for v in np.where(adj[u] == 1)[0]:
                if v not in dist: dist[int(v)] = dist[u] + 1; q.append(int(v))
        s2 = max(dist.keys(), key=lambda u: dist[u])
        n1 = N_target // 2; n2 = N_target - n1
        def bfs_k(start, k, forbid):
            res = []; q = [start]; seen = {start}
            while q and len(res) < k:
                u = q.pop(0)
                if u in forbid: continue
                res.append(u)
                nbrs = list(np.where(adj[u] == 1)[0]); rng.shuffle(nbrs)
                for v in nbrs:
                    v = int(v)
                    if v not in seen and v not in forbid: seen.add(v); q.append(v)
            return res
        f1 = bfs_k(s1, n1, {s2})
        forbid = set(f1)
        for u in f1:
            for v in np.where(adj[u] == 1)[0]: forbid.add(int(v))
        f2 = bfs_k(s2, n2, forbid)
        free_set = f1 + f2
        if len(free_set) >= 4:
            return free_set
    if mode == "internal":
        # Start from a central high-degree / ring atom
        center_nodes = np.where(deg >= 2)[0]
        start = int(rng.choice(center_nodes if len(center_nodes) else np.arange(L)))
    else:
        leaves = np.where(deg <= 2)[0]
        start = int(rng.choice(leaves if len(leaves) else np.arange(L)))
    free_set = []; q = [start]; seen = {start}
    while q and len(free_set) < N_target:
        u = q.pop(0); free_set.append(u)
        nbrs = list(np.where(adj[u] == 1)[0]); rng.shuffle(nbrs)
        for v in nbrs:
            v = int(v)
            if v not in seen: seen.add(v); q.append(v)
    return free_set

def gen_case(rng, pool, N_range, H_range, P_range, t_range, scale_range,
             mask_mode="connected", torsion_deg=22.0, prior_alpha=2.0,
             frame_shift=15.0, pocket_radii=(3.0, 5.5), min_L=0):
    cands = [m for m in pool if m[0].shape[0] >= max(min_L, N_range[1] + 2)]
    if not cands: cands = pool
    base_xyz0, base_kinds, base_adj = cands[int(rng.integers(0, len(cands)))]
    L = base_xyz0.shape[0]
    N_t = int(rng.integers(N_range[0], N_range[1] + 1))
    H_t = int(rng.integers(H_range[0], H_range[1] + 1))
    P_t = int(rng.integers(P_range[0], P_range[1] + 1))

    free_set = select_free_atoms(rng, base_adj, N_t, mode=mask_mode)
    N = len(free_set); free_s = set(free_set)
    fixed_set = [i for i in range(L) if i not in free_s]
    rng.shuffle(free_set); rng.shuffle(fixed_set)
    order = free_set + fixed_set

    kinds = base_kinds[order].copy()
    graph = base_adj[np.ix_(order, order)].astype(np.int64)
    base_xyz = base_xyz0[order].copy()

    xyz = np.repeat(base_xyz[None, :, :], H_t, axis=0)
    if H_t > 1:
        # Rotate free components around boundary attachment bonds
        rot_axes = []
        used_comps = set()
        for f_i in range(N):
            for fx_i in range(N, L):
                if graph[f_i, fx_i]:
                    comp = []; q = [f_i]; vis = {f_i}
                    while q:
                        u = q.pop(0); comp.append(u)
                        for v in range(N):
                            if graph[u, v] and v not in vis: vis.add(v); q.append(v)
                    key = tuple(sorted(comp))
                    if key not in used_comps:
                        used_comps.add(key)
                        rot_axes.append((fx_i, f_i, comp))
        for h in range(1, H_t):
            for fx_i, f_i, comp in rot_axes:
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

    # Random rigid frame (SO(3) + translation)
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(Q) < 0: Q[:, 0] *= -1
    shift = rng.uniform(-frame_shift, frame_shift, size=(1, 1, 3))
    xyz = xyz @ Q.T + shift

    center = xyz[:, :N, :].mean(axis=(0, 1))
    dirs = rng.standard_normal((P_t, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-12
    pocket = center + dirs * rng.uniform(pocket_radii[0], pocket_radii[1], size=(P_t, 1))

    prior = rng.dirichlet(np.full(H_t, prior_alpha))
    prior = np.maximum(prior, 1e-3)
    prior /= prior.sum()
    t_val = float(rng.uniform(*t_range))
    scale_val = float(rng.uniform(*scale_range))
    v = 0.009 ** t_val
    h_star = int(rng.choice(H_t, p=prior))
    A_star = rng.permutation(N)
    obs = ((1.0 - v) / scale_val) * xyz[h_star, A_star] + np.sqrt(v) * rng.standard_normal((N, 3))
    simplex = np.empty((N, 13), dtype=np.float64)
    for i in range(N):
        alpha = np.full(13, v / 13.0)
        alpha[kinds[A_star[i]]] += 1.0 - v
        s = np.maximum(rng.dirichlet(alpha), 1e-300)
        simplex[i] = s / s.sum()
    return dict(xyz=xyz, kinds=kinds, graph=graph, pocket=pocket,
                prior=prior, time=np.array(t_val, dtype=np.float64),
                scale=np.array(scale_val, dtype=np.float64),
                obs=obs, simplex=simplex)

GROUPS = [
    ("G01_core_balanced",        CACHE_HEAVY, dict(N_range=(6, 10), H_range=(2, 3), P_range=(8, 16), t_range=(0.10, 0.22), scale_range=(1.8, 3.0), torsion_deg=20)),
    ("G02_large_n_stress",       CACHE_HEAVY, dict(N_range=(11, 14), H_range=(2, 4), P_range=(10, 18), t_range=(0.08, 0.20), scale_range=(2.0, 3.2), torsion_deg=18)),
    ("G03_multipose_torsion",    CACHE_HEAVY, dict(N_range=(6, 10), H_range=(4, 5), P_range=(10, 18), t_range=(0.09, 0.21), scale_range=(1.8, 3.0), torsion_deg=20, prior_alpha=1.2)),
    ("G04_single_pose_graph",    CACHE_HEAVY, dict(N_range=(6, 12), H_range=(1, 1), P_range=(6, 16), t_range=(0.08, 0.22), scale_range=(1.8, 3.2), torsion_deg=0)),
    ("G05_disconnected_sites",   CACHE_HEAVY, dict(N_range=(6, 11), H_range=(2, 3), P_range=(8, 16), t_range=(0.10, 0.22), scale_range=(2.0, 3.2), mask_mode="disconnected", torsion_deg=18)),
    ("G06_high_noise_early_t",   CACHE_HEAVY, dict(N_range=(6, 10), H_range=(2, 4), P_range=(8, 16), t_range=(0.04, 0.09), scale_range=(1.5, 2.2), torsion_deg=18)),
    ("G07_late_t_tiny_simplex",  CACHE_HEAVY, dict(N_range=(6, 11), H_range=(2, 3), P_range=(8, 16), t_range=(0.22, 0.32), scale_range=(2.6, 4.0), torsion_deg=18)),
    ("G08_dense_pocket",         CACHE_HEAVY, dict(N_range=(6, 10), H_range=(2, 4), P_range=(18, 24), t_range=(0.10, 0.22), scale_range=(1.8, 3.0), torsion_deg=18, pocket_radii=(2.6, 4.8))),
    ("G09_sparse_pocket",        CACHE_HEAVY, dict(N_range=(6, 10), H_range=(2, 4), P_range=(1, 4), t_range=(0.10, 0.22), scale_range=(1.8, 3.0), torsion_deg=18, pocket_radii=(2.8, 4.5))),
    ("G10_explicit_h_large_L",   CACHE_H,     dict(N_range=(6, 10), H_range=(2, 3), P_range=(8, 16), t_range=(0.10, 0.22), scale_range=(2.0, 3.2), torsion_deg=18, min_L=35)),
    ("G11_internal_ring_core",   CACHE_HEAVY, dict(N_range=(6, 10), H_range=(2, 3), P_range=(8, 16), t_range=(0.10, 0.22), scale_range=(1.8, 3.0), mask_mode="internal", torsion_deg=16)),
    ("G12_extreme_frames_skew",  CACHE_HEAVY, dict(N_range=(5, 11), H_range=(2, 5), P_range=(4, 24), t_range=(0.07, 0.26), scale_range=(1.6, 3.8), torsion_deg=18, prior_alpha=0.6, frame_shift=70.0)),
]

w = (1/0.00621, 1/0.0485, 1/0.0382, 1/0.01515)
rng = np.random.default_rng(20261230)
all_means = []
t0 = time.perf_counter()
for gname, pool, kw in GROUPS:
    es = []
    for k in range(42):
        c = gen_case(rng, pool, **kw)
        con = compute_contacts(c["xyz"], c["pocket"])
        m, b, _ = exact_dp(c)
        es.append(run_sa(c, con, m, b, w, steps=35000, restarts=2))
    mn = np.mean(es, 0)
    all_means.append(mn)
    ok_g = (mn[0]<=0.00875 and mn[1]<=0.0625 and mn[2]<=0.0458 and mn[3]<=0.01875)
    print(f"{gname:24s} | X={mn[0]:.5f}(/.00875) Y={mn[1]:.5f}(/.0625) B={mn[2]:.5f}(/.0458) R={mn[3]:.5f}(/.01875) | {'OK' if ok_g else 'FAIL'}")

pooled = np.mean(all_means, 0)
print("-" * 105)
print(f"{'POOLED':24s} | X={pooled[0]:.5f}(/.00621) Y={pooled[1]:.5f}(/.0485) B={pooled[2]:.5f}(/.0382) R={pooled[3]:.5f}(/.01515)")
print(f"Headroom vs pooled: X={(1-pooled[0]/0.00621)*100:.1f}% Y={(1-pooled[1]/0.0485)*100:.1f}% B={(1-pooled[2]/0.0382)*100:.1f}% R={(1-pooled[3]/0.01515)*100:.1f}% ({time.perf_counter()-t0:.1f}s)")
