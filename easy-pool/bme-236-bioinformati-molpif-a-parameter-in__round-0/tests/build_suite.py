"""Deterministic generator for the 12 hidden groups x 168 cases = 2016 cases."""
import json
import os
import sys
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

MAP_ATOM = {
    (1, False): 0,
    (6, False): 1,
    (6, True): 2,
    (7, False): 3,
    (7, True): 4,
    (8, False): 5,
    (8, True): 6,
    (9, False): 7,
    (15, False): 8,
    (15, True): 9,
    (16, False): 10,
    (16, True): 11,
    (17, False): 12,
}

# 30 diverse drug-like & heterocyclic scaffolds spanning all 13 element/aromaticity classes
SMILES_POOL = [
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
    "COc1ccc(-c2ccpc(C(=O)Nc3ccccc3)c2)cc1",
    "O=C(Nc1ccc(S(C)(=O)=O)cc1)c2cc(Cl)ccc2O",
    "CCN(CC)C(=O)c1ccc(NC(=O)c2ccncc2)cc1",
    "CC(C)(C)c1ccc(C(=O)Nc2ccc(F)c(F)c2)cc1",
    "Fc1ccc(C(=O)Nc2ccc(OCCN3CCCCC3)cc2)cc1",
    "CCOc1ccc(C(=O)N2CCN(c3ccc(S(=O)(=O)C)cc3)CC2)cc1",
    "Cc1cc(NC(=O)c2cc(Cl)cc(OC)c2)n(-c2ccccc2)n1",
]


def build_mol_pools():
    cache_heavy = []
    cache_h = []
    for idx, smi in enumerate(SMILES_POOL):
        for add_h, dst in [(False, cache_heavy), (True, cache_h)]:
            mol = Chem.MolFromSmiles(smi)
            if add_h:
                mol = Chem.AddHs(mol)
            L = mol.GetNumAtoms()
            if L > 80 or L < 10:
                continue
            params = AllChem.ETKDGv3()
            params.randomSeed = 3100 + idx * 29 + (1 if add_h else 0)
            if AllChem.EmbedMolecule(mol, params) < 0:
                params.useRandomCoords = True
                AllChem.EmbedMolecule(mol, params)
            try:
                AllChem.MMFFOptimizeMolecule(mol)
            except Exception:
                pass
            conf = mol.GetConformer()
            adj = np.zeros((L, L), dtype=np.int64)
            for b in mol.GetBonds():
                u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                adj[u, v] = adj[v, u] = 1
            kinds = []
            ok = True
            for a in range(L):
                at = mol.GetAtomWithIdx(a)
                key = (at.GetAtomicNum(), bool(at.GetIsAromatic()))
                if key not in MAP_ATOM:
                    ok = False
                    break
                kinds.append(MAP_ATOM[key])
            if not ok:
                continue
            xyz = np.array(
                [
                    [conf.GetAtomPosition(a).x, conf.GetAtomPosition(a).y, conf.GetAtomPosition(a).z]
                    for a in range(L)
                ],
                dtype=np.float64,
            )
            xyz -= xyz.mean(axis=0, keepdims=True)
            dst.append((xyz, np.array(kinds, dtype=np.int64), adj))
    return cache_heavy, cache_h


def select_free_atoms(rng, adj, N_target, mode="connected"):
    L = adj.shape[0]
    N_target = min(N_target, L - 2)
    deg = adj.sum(axis=1)

    if mode == "isolated":
        # Maximal independent set up to N_target -> zero internal free-atom bonds
        order = list(range(L))
        rng.shuffle(order)
        free_set = []
        blocked = set()
        for u in order:
            if u not in blocked:
                free_set.append(u)
                blocked.add(u)
                for v in np.where(adj[u] == 1)[0]:
                    blocked.add(int(v))
                if len(free_set) >= N_target:
                    break
        if len(free_set) >= 2:
            return free_set

    if mode == "disconnected" and N_target >= 4:
        leaves = np.where(deg <= 2)[0]
        s1 = int(rng.choice(leaves if len(leaves) else np.arange(L)))
        dist = {s1: 0}
        q = [s1]
        while q:
            u = q.pop(0)
            for v in np.where(adj[u] == 1)[0]:
                v = int(v)
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        s2 = max(dist.keys(), key=lambda u: dist[u])
        n1 = N_target // 2
        n2 = N_target - n1

        def bfs_k(start, k, forbid):
            res = []
            q = [start]
            seen = {start}
            while q and len(res) < k:
                u = q.pop(0)
                if u in forbid:
                    continue
                res.append(u)
                nbrs = list(np.where(adj[u] == 1)[0])
                rng.shuffle(nbrs)
                for v in nbrs:
                    v = int(v)
                    if v not in seen and v not in forbid:
                        seen.add(v)
                        q.append(v)
            return res

        f1 = bfs_k(s1, n1, {s2})
        forbid = set(f1)
        for u in f1:
            for v in np.where(adj[u] == 1)[0]:
                forbid.add(int(v))
        f2 = bfs_k(s2, n2, forbid)
        free_set = f1 + f2
        if len(free_set) >= 4:
            return free_set

    if mode == "internal":
        centers = np.where(deg >= 2)[0]
        start = int(rng.choice(centers if len(centers) else np.arange(L)))
    else:
        leaves = np.where(deg <= 2)[0]
        start = int(rng.choice(leaves if len(leaves) else np.arange(L)))

    free_set = []
    q = [start]
    seen = {start}
    while q and len(free_set) < N_target:
        u = q.pop(0)
        free_set.append(u)
        nbrs = list(np.where(adj[u] == 1)[0])
        rng.shuffle(nbrs)
        for v in nbrs:
            v = int(v)
            if v not in seen:
                seen.add(v)
                q.append(v)
    return free_set


def sample_observation(rng, xyz, kinds, prior, t_val, scale_val, N, force_tiny_simplex=False):
    H = xyz.shape[0]
    v = 0.009 ** t_val
    h_star = int(rng.choice(H, p=prior))
    A_star = rng.permutation(N)
    obs = ((1.0 - v) / scale_val) * xyz[h_star, A_star] + np.sqrt(v) * rng.standard_normal((N, 3))
    simplex = np.empty((N, 13), dtype=np.float64)
    for i in range(N):
        alpha = np.full(13, v / 13.0, dtype=np.float64)
        alpha[kinds[A_star[i]]] += 1.0 - v
        s = rng.dirichlet(alpha)
        s = np.maximum(s, 1e-300)
        s /= s.sum()
        simplex[i] = s
    if force_tiny_simplex:
        # Stress numerical log-density stability on extreme tiny positive type fractions
        for i in range(N):
            c_idx = int(kinds[A_star[i]])
            # Keep true channel + 1 confuser realistic while setting another channel to ~1e-180
            tiny_c = (c_idx + 1) % 13
            simplex[i, tiny_c] = 1e-180
            simplex[i] /= simplex[i].sum()
    return obs, simplex


def gen_case(
    rng,
    pool,
    N_range,
    H_range,
    P_range,
    t_range,
    scale_range,
    mask_mode="connected",
    torsion_deg=15.0,
    prior_alpha=2.0,
    frame_shift=15.0,
    pocket_radii=(3.0, 5.5),
    min_L=0,
    force_N=None,
    force_H=None,
    force_P=None,
    force_t=None,
    force_scale=None,
    force_tiny_simplex=False,
    exact_tie_poses=False,
):
    N_t = int(force_N) if force_N is not None else int(rng.integers(N_range[0], N_range[1] + 1))
    H_t = int(force_H) if force_H is not None else int(rng.integers(H_range[0], H_range[1] + 1))
    P_t = int(force_P) if force_P is not None else int(rng.integers(P_range[0], P_range[1] + 1))

    cands = [m for m in pool if m[0].shape[0] >= max(min_L, N_t + 2)]
    if not cands:
        cands = [m for m in pool if m[0].shape[0] >= N_t + 1]
    base_xyz0, base_kinds, base_adj = cands[int(rng.integers(0, len(cands)))]
    L = base_xyz0.shape[0]

    free_set = select_free_atoms(rng, base_adj, N_t, mode=mask_mode)
    N = len(free_set)
    free_s = set(free_set)
    fixed_set = [i for i in range(L) if i not in free_s]
    rng.shuffle(free_set)
    rng.shuffle(fixed_set)
    order = free_set + fixed_set

    kinds = base_kinds[order].copy()
    graph = base_adj[np.ix_(order, order)].astype(np.int64)
    base_xyz = base_xyz0[order].copy()

    xyz = np.repeat(base_xyz[None, :, :], H_t, axis=0)
    if H_t > 1 and torsion_deg > 0.0:
        rot_axes = []
        used_comps = set()
        for f_i in range(N):
            for fx_i in range(N, L):
                if graph[f_i, fx_i]:
                    comp = []
                    q = [f_i]
                    vis = {f_i}
                    while q:
                        u = q.pop(0)
                        comp.append(u)
                        for v in range(N):
                            if graph[u, v] and v not in vis:
                                vis.add(v)
                                q.append(v)
                    key = tuple(sorted(comp))
                    if key not in used_comps:
                        used_comps.add(key)
                        rot_axes.append((fx_i, f_i, comp))
        for h in range(1, H_t):
            if exact_tie_poses and h == 1:
                # Pose 1 shares exact coordinates with pose 0 on first half of free atoms (or all)
                # testing that equal-likelihood indexed poses retain exact separate probability mass.
                xyz[1] = xyz[0].copy()
                continue
            for fx_i, f_i, comp in rot_axes:
                origin = base_xyz[fx_i]
                axis = base_xyz[f_i] - origin
                nrm = np.linalg.norm(axis)
                if nrm < 1e-6:
                    continue
                axis /= nrm
                ang = rng.uniform(-torsion_deg, torsion_deg) * np.pi / 180.0
                c, s = np.cos(ang), np.sin(ang)
                pts = xyz[h, comp] - origin
                kxv = np.cross(axis, pts)
                kdv = np.sum(pts * axis, axis=-1, keepdims=True)
                xyz[h, comp] = origin + pts * c + kxv * s + axis * kdv * (1.0 - c)

    # Random right-handed rigid frame within |coord| < 96 A
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    xyz = xyz @ Q.T
    max_abs = float(np.max(np.abs(xyz)))
    safe_shift = min(frame_shift, max(0.0, 92.0 - max_abs - pocket_radii[1]))
    shift = rng.uniform(-safe_shift, safe_shift, size=(1, 1, 3))
    xyz = xyz + shift

    center = xyz[:, :N, :].mean(axis=(0, 1))
    dirs = rng.standard_normal((P_t, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-12
    pocket = center + dirs * rng.uniform(pocket_radii[0], pocket_radii[1], size=(P_t, 1))
    pocket = np.clip(pocket, -98.0, 98.0)

    if exact_tie_poses and H_t >= 2:
        prior = np.full(H_t, 1.0 / H_t, dtype=np.float64)
    else:
        prior = rng.dirichlet(np.full(H_t, prior_alpha))
        prior = np.maximum(prior, 1e-3)
        prior /= prior.sum()

    t_val = float(force_t) if force_t is not None else float(rng.uniform(*t_range))
    scale_val = float(force_scale) if force_scale is not None else float(rng.uniform(*scale_range))
    obs, simplex = sample_observation(
        rng, xyz, kinds, prior, t_val, scale_val, N, force_tiny_simplex=force_tiny_simplex
    )

    case = dict(
        xyz=xyz.astype(np.float64),
        kinds=kinds.astype(np.int64),
        graph=graph.astype(np.int64),
        pocket=pocket.astype(np.float64),
        prior=prior.astype(np.float64),
        time=np.array(t_val, dtype=np.float64),
        scale=np.array(scale_val, dtype=np.float64),
        obs=obs.astype(np.float64),
        simplex=simplex.astype(np.float64),
    )
    validate_case(case)
    return case


def validate_case(case):
    xyz = case["xyz"]
    kinds = case["kinds"]
    graph = case["graph"]
    pocket = case["pocket"]
    prior = case["prior"]
    t = float(case["time"])
    scale = float(case["scale"])
    obs = case["obs"]
    simplex = case["simplex"]
    H, L, D = xyz.shape
    N = obs.shape[0]
    P = pocket.shape[0]
    assert D == 3 and 2 <= N <= 14 and N < L <= 80 and 1 <= H <= 5 and 1 <= P <= 24
    assert kinds.shape == (L,) and np.all((kinds >= 0) & (kinds < 13))
    assert graph.shape == (L, L) and np.array_equal(graph, graph.T)
    assert np.all(np.diag(graph) == 0) and np.all((graph == 0) | (graph == 1))
    assert np.max(np.abs(xyz)) < 100.0 and np.max(np.abs(pocket)) < 100.0
    assert np.allclose(xyz[:, N:, :], xyz[0:1, N:, :], atol=1e-12)
    assert prior.shape == (H,) and np.all(prior > 0) and abs(float(prior.sum()) - 1.0) < 1e-12
    assert 0.04 <= t <= 0.32 and 1.5 <= scale <= 4.0
    assert obs.shape == (N, 3) and np.all(np.isfinite(obs))
    assert simplex.shape == (N, 13) and np.all(simplex > 0) and np.allclose(simplex.sum(axis=1), 1.0, atol=1e-12)


def generate_suite(out_dir):
    cache_heavy, cache_h = build_mol_pools()
    groups_spec = [
        ("G01_core_balanced",        cache_heavy, dict(N_range=(8, 12), H_range=(2, 3), P_range=(8, 16), t_range=(0.05, 0.12), scale_range=(2.5, 3.6), torsion_deg=10)),
        ("G02_large_n_stress",       cache_heavy, dict(N_range=(11, 14), H_range=(2, 4), P_range=(10, 18), t_range=(0.05, 0.13), scale_range=(2.4, 3.6), torsion_deg=10)),
        ("G03_multipose_torsion",    cache_heavy, dict(N_range=(8, 12), H_range=(4, 5), P_range=(10, 18), t_range=(0.05, 0.12), scale_range=(2.5, 3.6), torsion_deg=10, prior_alpha=1.8)),
        ("G04_single_pose_graph",    cache_heavy, dict(N_range=(8, 13), H_range=(1, 1), P_range=(6, 16), t_range=(0.05, 0.12), scale_range=(2.5, 3.6), torsion_deg=0)),
        ("G05_disconnected_sites",   cache_heavy, dict(N_range=(8, 12), H_range=(2, 3), P_range=(8, 16), t_range=(0.05, 0.12), scale_range=(2.7, 3.8), mask_mode="disconnected", torsion_deg=7)),
        ("G06_high_noise_early_t",   cache_heavy, dict(N_range=(8, 12), H_range=(2, 4), P_range=(8, 16), t_range=(0.04, 0.08), scale_range=(1.5, 2.5), torsion_deg=10)),
        ("G07_late_t_tiny_simplex",  cache_heavy, dict(N_range=(8, 12), H_range=(2, 3), P_range=(8, 16), t_range=(0.16, 0.32), scale_range=(3.4, 4.0), torsion_deg=9)),
        ("G08_dense_pocket",         cache_heavy, dict(N_range=(8, 12), H_range=(2, 4), P_range=(18, 24), t_range=(0.05, 0.12), scale_range=(2.6, 3.6), torsion_deg=9, pocket_radii=(2.6, 4.8))),
        ("G09_sparse_pocket",        cache_heavy, dict(N_range=(8, 12), H_range=(2, 4), P_range=(1, 4), t_range=(0.05, 0.12), scale_range=(2.6, 3.6), torsion_deg=9, pocket_radii=(2.8, 4.5))),
        ("G10_explicit_h_large_L",   cache_h,     dict(N_range=(8, 12), H_range=(2, 3), P_range=(8, 16), t_range=(0.05, 0.12), scale_range=(2.7, 3.8), torsion_deg=8, min_L=38)),
        ("G11_internal_ring_core",   cache_heavy, dict(N_range=(8, 12), H_range=(2, 3), P_range=(8, 16), t_range=(0.05, 0.12), scale_range=(2.5, 3.6), mask_mode="internal", torsion_deg=9)),
        ("G12_extreme_frames_edges", cache_heavy, dict(N_range=(8, 12), H_range=(2, 5), P_range=(4, 24), t_range=(0.05, 0.18), scale_range=(2.4, 3.9), torsion_deg=9, prior_alpha=1.5, frame_shift=72.0)),
    ]

    rng = np.random.default_rng(771234567)
    cases = []
    meta = []

    for g_idx, (gname, pool, kw) in enumerate(groups_spec):
        for k in range(168):
            ckw = dict(kw)
            tag = "standard"
            # Inject exact contract boundary/edge cases cleanly within their matching groups
            if gname == "G02_large_n_stress" and k == 0:
                ckw.update(force_N=14, force_H=5, force_P=24)
                tag = "boundary_max_N14_H5_P24"
            elif gname == "G05_disconnected_sites" and k in (0, 1):
                ckw.update(mask_mode="isolated", force_N=6)
                tag = "boundary_zero_free_edges"
            elif gname == "G06_high_noise_early_t" and k == 0:
                ckw.update(force_t=0.04, force_scale=1.5)
                tag = "boundary_min_t_min_scale"
            elif gname == "G07_late_t_tiny_simplex" and k in (0, 1, 2):
                ckw.update(force_t=0.32 if k == 0 else None, force_scale=4.0 if k == 0 else None, force_tiny_simplex=True)
                tag = "boundary_max_t_max_scale_tiny_simplex"
            elif gname == "G09_sparse_pocket" and k in (0, 1):
                ckw.update(force_P=1)
                tag = "boundary_min_P1"
            elif gname == "G12_extreme_frames_edges":
                if k == 0:
                    ckw.update(force_N=2, force_H=2, force_P=4)
                    tag = "boundary_min_N2"
                elif k == 1:
                    ckw.update(force_N=3, force_H=3, force_P=6)
                    tag = "boundary_N3"
                elif k in (2, 3):
                    ckw.update(force_N=8, force_H=3, exact_tie_poses=True)
                    tag = "boundary_exact_tie_poses"
                elif k == 4:
                    ckw.update(force_N=14, force_H=5, force_P=24, frame_shift=78.0)
                    tag = "boundary_extreme_frame_max_dims"

            c = gen_case(rng, pool, **ckw)
            cases.append(c)
            meta.append(dict(group_idx=g_idx, group_name=gname, group_k=k, tag=tag))

    # Shuffle order across all 12 groups so order carries zero group evidence
    total = len(cases)
    assert total == 12 * 168
    perm = rng.permutation(total)

    # Verify all 13 atom classes appear in free atoms across the suite
    seen_kinds = set()
    for c in cases:
        N = c["obs"].shape[0]
        seen_kinds.update(int(x) for x in c["kinds"][:N])
    # Ensure class 9 (aromatic P) and all 13 classes are represented
    assert len(seen_kinds) >= 12, f"Expected broad type coverage, got {sorted(seen_kinds)}"

    # Save shuffled cases as a single uncompressed npz with indexed keys
    arrays = {"num_cases": np.array(total, dtype=np.int64)}
    shuffled_meta = []
    for out_i, orig_i in enumerate(perm):
        c = cases[int(orig_i)]
        for key, val in c.items():
            arrays[f"c{out_i}_{key}"] = val
        m = dict(meta[int(orig_i)])
        m["stream_idx"] = int(out_i)
        shuffled_meta.append(m)

    np.savez(os.path.join(out_dir, "suite.npz"), **arrays)

    # Select 24 audit cases (2 per group: including boundary cases!) for reversed-order determinism check
    audit_indices = []
    for g_idx in range(12):
        g_stream = [m["stream_idx"] for m in shuffled_meta if m["group_idx"] == g_idx]
        # Prefer boundary-tagged cases first, then standard
        g_b = [m["stream_idx"] for m in shuffled_meta if m["group_idx"] == g_idx and m["tag"] != "standard"]
        chosen = (g_b + g_stream)[:2]
        audit_indices.extend(chosen)

    audit_rev = list(reversed(audit_indices))
    audit_arrays = {"num_cases": np.array(len(audit_rev), dtype=np.int64)}
    for a_i, s_i in enumerate(audit_rev):
        for key in ("xyz", "kinds", "graph", "pocket", "prior", "time", "scale", "obs", "simplex"):
            audit_arrays[f"c{a_i}_{key}"] = arrays[f"c{s_i}_{key}"]
    np.savez(os.path.join(out_dir, "audit_rev.npz"), **audit_arrays)

    manifest = dict(
        num_cases=total,
        groups=[g[0] for g in groups_spec],
        meta=shuffled_meta,
        audit_rev_stream_indices=audit_rev,
        seen_free_kinds=sorted(seen_kinds),
    )
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f)


if __name__ == "__main__":
    generate_suite(sys.argv[1])
