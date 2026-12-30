#!/usr/bin/env python3
"""Private Role-A Round-0 verification harness (14 hidden scDNA-seq regimes + 6 direct C++ engine matrices).
Checks all Hard Invariants (I1-I5) and all 5 Dual-Lock Competing Quantitative BME Axes,
plus determinism (2x consecutive runs) and unseen-seed generalization.
"""
import os
import sys
import json
import time
import math
import shutil
import tempfile
import subprocess
import numpy as np


# ============================================================
# Deterministic Generative Models (14 Biological Regimes + 6 Engine Matrices)
# ============================================================

def build_tree(n, rng, mode="balanced"):
    children = {}
    parent = {}
    next_id = n

    def build_bal(cells):
        nonlocal next_id
        act = list(cells)
        while len(act) > 1:
            rng.shuffle(act)
            nxt = []
            i = 0
            while i < len(act):
                if i + 1 < len(act):
                    u, v = act[i], act[i + 1]
                    p = next_id
                    next_id += 1
                    children[p] = (u, v)
                    parent[u] = p
                    parent[v] = p
                    nxt.append(p)
                    i += 2
                else:
                    nxt.append(act[i])
                    i += 1
            act = nxt
        return act[0]

    if mode == "balanced":
        root = build_bal(list(range(n)))
    elif mode == "caterpillar":
        order = list(range(n))
        rng.shuffle(order)
        groups = []
        idx = 0
        while idx < n:
            gsz = int(rng.integers(2, 6))
            gsz = min(gsz, n - idx)
            groups.append(build_bal(order[idx:idx + gsz]))
            idx += gsz
        cur = groups[0]
        for g in groups[1:]:
            p = next_id
            next_id += 1
            children[p] = (cur, g)
            parent[cur] = p
            parent[g] = p
            cur = p
        root = cur
    elif mode == "rare_subclone":
        order = list(range(n))
        rng.shuffle(order)
        t1 = build_bal(order[:6])
        t2 = build_bal(order[6:12])
        tm = build_bal(order[12:])
        p1 = next_id; next_id += 1
        children[p1] = (tm, t1); parent[tm] = p1; parent[t1] = p1
        root = next_id; next_id += 1
        children[root] = (p1, t2); parent[p1] = root; parent[t2] = root
    elif mode == "two_clades":
        order = list(range(n))
        rng.shuffle(order)
        k = int(n * 0.45)
        t1 = build_bal(order[:k])
        t2 = build_bal(order[k:])
        root = next_id; next_id += 1
        children[root] = (t1, t2); parent[t1] = root; parent[t2] = root
    else:
        active = list(range(n))
        while len(active) > 1:
            i, j = rng.choice(len(active), size=2, replace=False)
            u, v = active[i], active[j]
            p = next_id; next_id += 1
            children[p] = (u, v)
            parent[u] = p
            parent[v] = p
            for idx in sorted([i, j], reverse=True):
                active.pop(idx)
            active.append(p)
        root = active[0]

    parent[root] = -1
    clades = {}

    def dfs(u):
        if u < n:
            clades[u] = frozenset([u])
            return clades[u]
        l, r = children[u]
        c = dfs(l) | dfs(r)
        clades[u] = c
        return c

    dfs(root)
    return next_id, parent, children, root, clades


def tree_to_newick(root, children, n, names):
    def rec(u):
        if u < n:
            return names[u]
        l, r = children[u]
        s1, s2 = rec(l), rec(r)
        if s1 > s2:
            s1, s2 = s2, s1
        return f"({s1},{s2})"
    return rec(root) + ";"


def sample_bb(rng, depth, mu, rho):
    mu = np.clip(mu, 1e-6, 1.0 - 1e-6)
    if rho >= 1e4:
        return rng.binomial(depth, mu)
    q = rng.beta(rho * mu, rho * (1.0 - mu))
    return rng.binomial(depth, q)


def simulate_regime(cfg, seed):
    rng = np.random.default_rng(seed)
    n_sing = cfg["n_sing"]
    n_dbl = cfg["n_dbl"]
    n_tot = n_sing + n_dbl
    m = cfg["m"]
    tree_mode = cfg.get("tree_mode", "coalescent")

    num_nodes, parent, children, root, clades = build_tree(n_sing, rng, mode=tree_mode)
    internal_nonroot = [u for u in range(n_sing, num_nodes) if u != root]
    leaves = list(range(n_sing))

    n_art = int(round(m * cfg.get("frac_artifact", 0.0)))
    n_true_mut = m - n_art

    mut_nodes = []
    if n_true_mut >= len(internal_nonroot):
        mut_nodes.extend(internal_nonroot)
        rem = n_true_mut - len(internal_nonroot)
        if tree_mode == "rare_subclone":
            rare_roots = [u for u in internal_nonroot if len(clades[u]) == 6]
            for rr in rare_roots:
                add_k = min(10, rem // 2)
                mut_nodes.extend([rr] * add_k)
                rem -= add_k
        if tree_mode == "two_clades":
            c1, c2 = children[root]
            add_k = min(12, rem // 4)
            mut_nodes.extend([c1] * add_k)
            mut_nodes.extend([c2] * add_k)
            rem -= 2 * add_k
        if rem > 0:
            cand = internal_nonroot + leaves
            wts = np.array(
                [1.8 + 0.8 * math.log2(max(2, len(clades[u]))) for u in internal_nonroot]
                + [0.20 for _ in leaves],
                dtype=float,
            )
            wts /= wts.sum()
            mut_nodes.extend(rng.choice(cand, size=rem, p=wts).tolist())
    else:
        cand = internal_nonroot + leaves
        wts = np.array([2.0 for _ in internal_nonroot] + [0.25 for _ in leaves], dtype=float)
        wts /= wts.sum()
        mut_nodes = rng.choice(cand, size=n_true_mut, p=wts).tolist()

    site_nodes = mut_nodes + [-1] * n_art
    rng.shuffle(site_nodes)

    G_sing = np.zeros((m, n_sing), dtype=np.int8)
    for s, u in enumerate(site_nodes):
        if u >= 0:
            for c in clades[u]:
                G_sing[s, c] = 1

    dbl_parents = []
    min_diff = max(14, int(0.08 * n_true_mut))
    for _ in range(n_dbl):
        best_pair = None
        for _try in range(250):
            a, b = rng.choice(n_sing, size=2, replace=False)
            diff_a = int(np.sum((G_sing[:, a] == 1) & (G_sing[:, b] == 0)))
            diff_b = int(np.sum((G_sing[:, b] == 1) & (G_sing[:, a] == 0)))
            if diff_a >= min_diff // 2 and diff_b >= min_diff // 2 and (diff_a + diff_b) >= min_diff:
                best_pair = (int(a), int(b))
                break
        if best_pair is None:
            a = int(rng.integers(0, n_sing))
            b = int(np.argmax(np.sum(G_sing != G_sing[:, a:a + 1], axis=0)))
            best_pair = (a, b)
        dbl_parents.append(best_pair)

    G_dbl = np.zeros((m, n_dbl), dtype=np.int8)
    for d, (a, b) in enumerate(dbl_parents):
        G_dbl[:, d] = np.maximum(G_sing[:, a], G_sing[:, b])

    G_all = np.concatenate([G_sing, G_dbl], axis=1)
    is_dbl_unshuf = np.array([0] * n_sing + [1] * n_dbl, dtype=np.int8)

    ado_mode = cfg.get("ado_mode", "uniform")
    ado_cell = np.zeros(n_tot, dtype=float)
    if ado_mode == "uniform":
        ado_cell[:] = cfg.get("ado", 0.20)
    elif ado_mode == "bimodal":
        half = n_tot // 2
        perm_a = rng.permutation(n_tot)
        ado_cell[perm_a[:half]] = rng.uniform(0.04, 0.10, size=half)
        ado_cell[perm_a[half:]] = rng.uniform(0.65, 0.80, size=n_tot - half)
    elif ado_mode == "hetero":
        ado_cell[:] = rng.uniform(0.06, 0.72, size=n_tot)
    elif ado_mode == "root_clade_bias":
        left_clade = clades[children[root][0]]
        for c in range(n_sing):
            ado_cell[c] = rng.uniform(0.66, 0.78) if c in left_clade else rng.uniform(0.04, 0.10)
        for d in range(n_dbl):
            ado_cell[n_sing + d] = rng.uniform(0.15, 0.45)

    rho_cell = np.full(n_tot, cfg.get("rho", 1e5), dtype=float)
    if cfg.get("rho_range") is not None:
        lo, hi = cfg["rho_range"]
        rho_cell[:] = rng.uniform(lo, hi, size=n_tot)

    eps_site = np.full(m, cfg.get("seqerr", 0.006), dtype=float)
    hotspot_frac = cfg.get("frac_hotspot_true", 0.0)
    for s, u in enumerate(site_nodes):
        if u == -1:
            eps_site[s] = rng.uniform(0.16, 0.26)
        elif hotspot_frac > 0.0 and rng.random() < hotspot_frac:
            eps_site[s] = rng.uniform(0.08, 0.16)

    alt_frac = np.full((m, n_tot), 0.5, dtype=float)
    if cfg.get("cnv_skew", False):
        cnv_clade = clades[children[root][0]]
        for c in cnv_clade:
            alt_frac[:, c] = 0.22
        for d, (a, b) in enumerate(dbl_parents):
            if a in cnv_clade and b in cnv_clade:
                alt_frac[:, n_sing + d] = 0.22

    mean_depth = cfg.get("mean_depth", 18.0)
    miss_rate = cfg.get("miss_rate", 0.15)
    depth_cell = rng.uniform(0.80 * mean_depth, 1.20 * mean_depth, size=n_tot)
    if ado_mode == "root_clade_bias":
        left_clade = clades[children[root][0]]
        for c in left_clade:
            depth_cell[c] = rng.uniform(0.55 * mean_depth, 0.75 * mean_depth)

    ref_counts = np.zeros((m, n_tot), dtype=np.int32)
    alt_counts = np.zeros((m, n_tot), dtype=np.int32)

    for c in range(n_sing):
        dc, rc, dmean = ado_cell[c], rho_cell[c], depth_cell[c]
        miss_mask = rng.random(m) < miss_rate
        depths = np.where(miss_mask, 0, rng.poisson(dmean, size=m))
        depths = np.where((~miss_mask) & (depths == 0), 1, depths)
        for s in range(m):
            N = int(depths[s])
            if N == 0:
                continue
            eps = eps_site[s]
            if G_sing[s, c] == 0:
                a_cnt = int(rng.binomial(N, eps))
            else:
                u_do = rng.random()
                if u_do < 0.5 * dc:
                    a_cnt = int(rng.binomial(N, eps))
                elif u_do < dc:
                    a_cnt = int(rng.binomial(N, 1.0 - eps))
                else:
                    f = alt_frac[s, c]
                    mu = f * (1.0 - eps) + (1.0 - f) * eps
                    a_cnt = int(sample_bb(rng, N, mu, rc))
            alt_counts[s, c] = a_cnt
            ref_counts[s, c] = N - a_cnt

    for d, (pa, pb) in enumerate(dbl_parents):
        col = n_sing + d
        dc, rc, dmean = ado_cell[col], rho_cell[col], depth_cell[col]
        miss_mask = rng.random(m) < miss_rate
        depths = np.where(miss_mask, 0, rng.poisson(dmean, size=m))
        depths = np.where((~miss_mask) & (depths == 0), 1, depths)
        q_chr = dc / max(2.0 - dc, 1e-6)
        for s in range(m):
            N = int(depths[s])
            if N == 0:
                continue
            eps = eps_site[s]
            n_alt_chr = int(G_sing[s, pa]) + int(G_sing[s, pb])
            if n_alt_chr == 0:
                a_cnt = int(rng.binomial(N, eps))
            else:
                n_ref_chr = 4 - n_alt_chr
                for _ in range(10):
                    surv_alt = int(rng.binomial(n_alt_chr, 1.0 - q_chr))
                    surv_ref = int(rng.binomial(n_ref_chr, 1.0 - q_chr))
                    if surv_alt + surv_ref > 0:
                        break
                else:
                    surv_alt, surv_ref = n_alt_chr, n_ref_chr
                if surv_alt == 0:
                    a_cnt = int(rng.binomial(N, eps))
                elif surv_ref == 0:
                    a_cnt = int(rng.binomial(N, 1.0 - eps))
                else:
                    f = surv_alt / float(surv_alt + surv_ref)
                    mu = f * (1.0 - eps) + (1.0 - f) * eps
                    a_cnt = int(sample_bb(rng, N, mu, rc))
            alt_counts[s, col] = a_cnt
            ref_counts[s, col] = N - a_cnt

    perm = rng.permutation(n_tot)
    inv_perm = np.argsort(perm)
    ref_shuf = ref_counts[:, perm]
    alt_shuf = alt_counts[:, perm]
    G_shuf = G_all[:, perm]
    is_dbl = is_dbl_unshuf[perm]

    cell_names = [f"c{i + 1}" for i in range(n_tot)]
    site_names = [f"s{i + 1}" for i in range(m)]
    sing_names = [cell_names[int(inv_perm[i])] for i in range(n_sing)]
    true_clades = {
        frozenset(sing_names[c] for c in clades[u])
        for u in internal_nonroot
        if 2 <= len(clades[u]) <= n_sing - 1
    }
    return {
        "ref_counts": ref_shuf,
        "alt_counts": alt_shuf,
        "cell_names": cell_names,
        "site_names": site_names,
        "G_true": G_shuf,
        "is_doublet_true": is_dbl,
        "true_clades": true_clades,
        "site_nodes": site_nodes,
    }


def make_engine_case(cfg, seed):
    rng = np.random.default_rng(seed)
    n, m = cfg["n"], cfg["m"]
    num_nodes, parent, children, root, clades = build_tree(n, rng, mode=cfg["mode"])
    internal_nonroot = [u for u in range(n, num_nodes) if u != root]
    leaves = list(range(n))

    mut_nodes = list(internal_nonroot)
    rem = max(0, m - len(mut_nodes))
    if rem > 0:
        cand = internal_nonroot + leaves
        wts = np.array([1.8 + 0.6 * math.log2(max(2, len(clades[u]))) for u in internal_nonroot] + [0.25 for _ in leaves])
        wts /= wts.sum()
        mut_nodes.extend(rng.choice(cand, size=rem, p=wts).tolist())
    mut_nodes = mut_nodes[:m]
    rng.shuffle(mut_nodes)

    G = np.zeros((m, n), dtype=np.int8)
    for s, u in enumerate(mut_nodes):
        for c in clades[u]:
            G[s, c] = 1

    ado, fp, miss, depth_mean = cfg["ado"], cfg["fp"], cfg["miss"], cfg["depth"]
    probs0 = np.full((m, n), 0.5, dtype=np.float64)
    for c in range(n):
        dc = min(0.80, ado * (1.8 if (cfg.get("asym_root") and c in clades[children[root][0]]) else 1.0))
        for s in range(m):
            if rng.random() < miss:
                continue
            N = max(1, int(rng.poisson(depth_mean)))
            if G[s, c] == 0:
                a = int(rng.binomial(N, fp))
            else:
                u = rng.random()
                if u < 0.5 * dc:
                    a = int(rng.binomial(N, fp))
                elif u < dc:
                    a = int(rng.binomial(N, 1.0 - fp))
                else:
                    a = int(rng.binomial(N, 0.5))
            r = N - a
            l0 = r * math.log(1.0 - fp) + a * math.log(fp)
            l1_no = N * math.log(0.5) + math.log(1.0 - dc)
            l1_d0 = l0 + math.log(0.5 * dc)
            l1_d1 = a * math.log(1.0 - fp) + r * math.log(fp) + math.log(0.5 * dc)
            mx1 = max(l1_no, l1_d0, l1_d1)
            l1 = mx1 + math.log(math.exp(l1_no - mx1) + math.exp(l1_d0 - mx1) + math.exp(l1_d1 - mx1))
            mx = max(l0, l1)
            p0 = math.exp(l0 - mx) / (math.exp(l0 - mx) + math.exp(l1 - mx))
            probs0[s, c] = min(max(p0, 1e-5), 1.0 - 1e-5)

    names = [f"c{i+1}" for i in range(n)]
    true_nwk = tree_to_newick(root, children, n, names)
    true_clades = {frozenset(names[c] for c in clades[u]) for u in internal_nonroot if 2 <= len(clades[u]) <= n - 1}
    return probs0, names, true_nwk, true_clades


REGIMES = [
    {"id": "R01_baseline_clean", "n_sing": 80, "n_dbl": 0, "m": 220, "tree_mode": "balanced", "ado_mode": "uniform", "ado": 0.20, "rho": 1e5, "seqerr": 0.005, "mean_depth": 18.0, "miss_rate": 0.12},
    {"id": "R02_extreme_hetero_ado", "n_sing": 90, "n_dbl": 0, "m": 260, "tree_mode": "coalescent", "ado_mode": "bimodal", "rho": 1e5, "seqerr": 0.005, "mean_depth": 20.0, "miss_rate": 0.12},
    {"id": "R03_mda_overdispersion", "n_sing": 90, "n_dbl": 0, "m": 240, "tree_mode": "balanced", "ado_mode": "uniform", "ado": 0.25, "rho_range": (0.8, 1.8), "seqerr": 0.005, "mean_depth": 36.0, "miss_rate": 0.10},
    {"id": "R04_fp_hotspot_sites", "n_sing": 90, "n_dbl": 0, "m": 260, "tree_mode": "coalescent", "ado_mode": "uniform", "ado": 0.20, "rho": 1e5, "seqerr": 0.005, "frac_artifact": 0.12, "frac_hotspot_true": 0.12, "mean_depth": 26.0, "miss_rate": 0.10},
    {"id": "R05_high_doublet_burden", "n_sing": 100, "n_dbl": 18, "m": 280, "tree_mode": "balanced", "ado_mode": "uniform", "ado": 0.22, "rho": 1e5, "seqerr": 0.005, "mean_depth": 18.0, "miss_rate": 0.12},
    {"id": "R06_deep_caterpillar", "n_sing": 100, "n_dbl": 0, "m": 280, "tree_mode": "caterpillar", "ado_mode": "uniform", "ado": 0.35, "rho": 8.0, "seqerr": 0.006, "mean_depth": 16.0, "miss_rate": 0.18},
    {"id": "R07_sparse_lowcov", "n_sing": 100, "n_dbl": 0, "m": 320, "tree_mode": "coalescent", "ado_mode": "uniform", "ado": 0.25, "rho": 1e5, "seqerr": 0.005, "mean_depth": 7.5, "miss_rate": 0.36},
    {"id": "R08_coupled_ado_doublets", "n_sing": 100, "n_dbl": 15, "m": 280, "tree_mode": "coalescent", "ado_mode": "bimodal", "rho": 6.0, "seqerr": 0.005, "mean_depth": 20.0, "miss_rate": 0.12},
    {"id": "R09_coupled_overdisp_hotspots_dbl", "n_sing": 100, "n_dbl": 14, "m": 300, "tree_mode": "balanced", "ado_mode": "uniform", "ado": 0.25, "rho_range": (1.0, 2.2), "seqerr": 0.005, "frac_artifact": 0.10, "frac_hotspot_true": 0.10, "mean_depth": 32.0, "miss_rate": 0.10},
    {"id": "R10_rare_subclone_burst", "n_sing": 100, "n_dbl": 10, "m": 280, "tree_mode": "rare_subclone", "ado_mode": "uniform", "ado": 0.22, "rho": 5.0, "seqerr": 0.005, "mean_depth": 20.0, "miss_rate": 0.12},
    {"id": "R11_clonal_cnv_skew", "n_sing": 100, "n_dbl": 10, "m": 280, "tree_mode": "two_clades", "ado_mode": "uniform", "ado": 0.22, "rho_range": (1.8, 3.5), "seqerr": 0.005, "cnv_skew": True, "mean_depth": 32.0, "miss_rate": 0.10},
    {"id": "R12_large_scale_clean", "n_sing": 260, "n_dbl": 16, "m": 620, "tree_mode": "balanced", "ado_mode": "uniform", "ado": 0.24, "rho": 6.0, "seqerr": 0.005, "mean_depth": 18.0, "miss_rate": 0.15},
    {"id": "R13_large_scale_adversarial", "n_sing": 240, "n_dbl": 26, "m": 600, "tree_mode": "coalescent", "ado_mode": "hetero", "rho_range": (1.2, 3.0), "seqerr": 0.005, "frac_artifact": 0.10, "frac_hotspot_true": 0.10, "mean_depth": 28.0, "miss_rate": 0.15},
    {"id": "R14_misleading_root_outgroup", "n_sing": 100, "n_dbl": 0, "m": 280, "tree_mode": "two_clades", "ado_mode": "root_clade_bias", "rho": 4.0, "seqerr": 0.005, "mean_depth": 20.0, "miss_rate": 0.12},
]

ENGINE_CASES = [
    {"id": "E01_n120_cat", "n": 120, "m": 320, "mode": "caterpillar", "ado": 0.35, "fp": 0.008, "miss": 0.25, "depth": 10.0},
    {"id": "E02_n150_sparse", "n": 150, "m": 380, "mode": "coalescent", "ado": 0.35, "fp": 0.008, "miss": 0.40, "depth": 7.0},
    {"id": "E03_n180_asym_root", "n": 180, "m": 420, "mode": "two_clades", "ado": 0.35, "fp": 0.008, "miss": 0.25, "depth": 10.0, "asym_root": True},
    {"id": "E04_n260_bal", "n": 260, "m": 580, "mode": "balanced", "ado": 0.32, "fp": 0.008, "miss": 0.30, "depth": 10.0},
    {"id": "E05_n320_coal", "n": 320, "m": 700, "mode": "coalescent", "ado": 0.32, "fp": 0.008, "miss": 0.30, "depth": 10.0},
    {"id": "E06_n400_large", "n": 400, "m": 820, "mode": "balanced", "ado": 0.30, "fp": 0.008, "miss": 0.25, "depth": 10.0},
]


# ============================================================
# Independent Tree & Infinite-Sites Evaluators
# ============================================================

def parse_newick_binary(nwk):
    s = nwk.strip()
    if s.endswith(";"):
        s = s[:-1]
    all_clades = set()
    stack = [[]]
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "(":
            stack.append([])
            i += 1
        elif ch == ",":
            i += 1
        elif ch == ")":
            grp = stack.pop()
            if len(grp) != 2:
                raise ValueError(f"Non-binary node with {len(grp)} children")
            merged = grp[0] | grp[1]
            all_clades.add(merged)
            stack[-1].append(merged)
            i += 1
            while i < len(s) and s[i] not in ",);":
                i += 1
        elif ch.isspace():
            i += 1
        else:
            j = i
            while j < len(s) and s[j] not in ",);:":
                j += 1
            tok = s[i:j].strip()
            leaf = frozenset([tok])
            all_clades.add(leaf)
            stack[-1].append(leaf)
            i = j
            if i < len(s) and s[i] == ":":
                while i < len(s) and s[i] not in ",);":
                    i += 1
    if len(stack) != 1 or len(stack[0]) != 1:
        raise ValueError("Malformed Newick")
    leaves = stack[0][0]
    internal = {c for c in all_clades if 2 <= len(c) <= len(leaves) - 1}
    return leaves, internal, all_clades


def exact_is_eval(probs0, names, nwk):
    """Independent exact IS log-likelihood and optimal binary genotype matrix on rooted binary tree."""
    m, n = probs0.shape
    p = np.clip(probs0, 1e-5, 1.0 - 1e-5)
    w = np.log(1.0 - p) - np.log(p)
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    leaves, internal, all_clades = parse_newick_binary(nwk)
    if leaves != set(names):
        raise ValueError("Leaf set mismatch")
    clade_list = list(all_clades)
    # Build incidence matrix M: (num_nodes, n)
    M = np.zeros((len(clade_list), n), dtype=np.float64)
    for k, cl in enumerate(clade_list):
        for nm in cl:
            M[k, name_to_idx[nm]] = 1.0
    Q = w @ M.T  # (m, num_nodes)
    best_k = np.argmax(Q, axis=1)
    best_q = Q[np.arange(m), best_k]
    ll = float(np.sum(np.log(p)) + np.sum(np.maximum(0.0, best_q)))
    G = np.zeros((m, n), dtype=np.int8)
    for s in range(m):
        if best_q[s] > 0.0:
            G[s] = M[best_k[s]].astype(np.int8)
    return ll, G, internal


def compute_mut_ad_f1(G_true, G_pred):
    def ad_mat(G):
        G1 = G.astype(np.float32)
        G0 = (1 - G).astype(np.float32)
        c11 = G1 @ G1.T
        c10 = G1 @ G0.T
        c01 = c10.T
        anc = (c11 > 0) & (c10 > 0) & (c01 == 0)
        np.fill_diagonal(anc, False)
        return anc
    at = ad_mat(G_true)
    ap = ad_mat(G_pred)
    tp = int(np.sum(at & ap))
    fp = int(np.sum((~at) & ap))
    fn = int(np.sum(at & (~ap)))
    return (2.0 * tp) / max(1, 2 * tp + fp + fn)


def grade_all(seed_offset_reg=2000, seed_offset_eng=5000, check_determinism=True):
    report = {"invariants": {}, "axes": {}, "regimes": [], "engine_cases": [], "passed": False}

    # --- Invariant I1: Clean C++ rebuild ---
    try:
        subprocess.run(["make", "-C", "/workspace/src", "clean"], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        subprocess.run(["make", "-C", "/workspace/src", "-j2"], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        engine_bin = "/workspace/src/clt_engine"
        assert os.path.isfile(engine_bin) and os.access(engine_bin, os.X_OK)
        report["invariants"]["I1_cpp_build"] = True
    except Exception as e:
        report["invariants"]["I1_cpp_build"] = f"FAIL: {e}"
        return report

    # --- Axis 5 & Invariant I4: Direct C++ Engine Suite (E01..E06) ---
    eng_deltas = []
    eng_tree_errs = []
    eng_tot_time = 0.0
    i4_ok = True
    for idx, cfg in enumerate(ENGINE_CASES):
        probs0, names, true_nwk, true_clades = make_engine_case(cfg, seed_offset_eng + idx * 53)
        # Round to the exact 8-decimal precision written to disk so C++ and Python parse identical floats
        probs0 = np.clip(np.round(probs0, 8), 1e-5, 1.0 - 1e-5)
        ll_true, _, _ = exact_is_eval(probs0, names, true_nwk)
        with tempfile.TemporaryDirectory() as td:
            in_file = os.path.join(td, f"{cfg['id']}.gprob")
            with open(in_file, "w", encoding="utf-8") as f:
                f.write(f"HAPLOID {cfg['m']} {cfg['n']} " + " ".join(names) + "\n")
                for s in range(cfg["m"]):
                    f.write(" ".join(f"{probs0[s, c]:.8f}" for c in range(cfg["n"])) + "\n")
            t0 = time.time()
            try:
                proc = subprocess.run(
                    [engine_bin, "-v", "-r", "-T", "2", in_file],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=90,
                    check=True,
                )
            except Exception as e:
                i4_ok = False
                report["engine_cases"].append({"id": cfg["id"], "error": str(e)})
                break
            dt = time.time() - t0
            eng_tot_time += dt

            nwk = None
            rep_ll = None
            for line in proc.stdout.splitlines():
                if "Constructed single cell phylogeny:" in line:
                    nwk = line.split(":", 1)[1].strip()
                if "Maximum log-likelihood:" in line:
                    rep_ll = float(line.split("Maximum log-likelihood:")[1].split(",")[0].strip())
            if not nwk or rep_ll is None:
                i4_ok = False
                report["engine_cases"].append({"id": cfg["id"], "error": "missing stdout lines"})
                break
            if not nwk.endswith(";"):
                nwk += ";"
            ll_exact, G_exact, pred_clades = exact_is_eval(probs0, names, nwk)
            ll_tol = max(1e-2, 1e-5 * abs(ll_exact))
            if abs(ll_exact - rep_ll) > ll_tol:
                i4_ok = False
                report["engine_cases"].append({"id": cfg["id"], "error": f"ll_mismatch({rep_ll} vs {ll_exact})"})
                break
            # Check .genos.imp matches IS consistency
            imp_path = in_file + ".genos.imp"
            if not os.path.isfile(imp_path):
                i4_ok = False
                report["engine_cases"].append({"id": cfg["id"], "error": "missing .genos.imp"})
                break
            G_imp_rows = []
            with open(imp_path, "r", encoding="utf-8") as gf:
                for line in gf:
                    if line.startswith("Site"):
                        G_imp_rows.append([int(x) for x in line.strip().split("\t")[1].split()])
            G_imp = np.array(G_imp_rows, dtype=np.int8)
            if G_imp.shape != (cfg["m"], cfg["n"]):
                i4_ok = False
                report["engine_cases"].append({"id": cfg["id"], "error": f"imp_shape({G_imp.shape})"})
                break
            # Check imputed genotype log-likelihood equals exact tree LL
            p_cl = np.clip(probs0, 1e-5, 1.0 - 1e-5)
            ll_from_imp = float(np.sum(np.where(G_imp == 1, np.log(1.0 - p_cl), np.log(p_cl))))
            if abs(ll_from_imp - ll_exact) > ll_tol:
                i4_ok = False
                report["engine_cases"].append({"id": cfg["id"], "error": f"imp_ll_mismatch({ll_from_imp} vs {ll_exact})"})
                break

            delta_ll = (ll_exact - ll_true) / cfg["m"]
            tf1 = (2.0 * len(true_clades & pred_clades)) / max(1, len(true_clades) + len(pred_clades))
            terr = 1.0 - tf1
            eng_deltas.append(delta_ll)
            eng_tree_errs.append(terr)
            report["engine_cases"].append({
                "id": cfg["id"], "time": round(dt, 3), "delta_ll": round(delta_ll, 4), "tree_err": round(terr, 4)
            })

    report["invariants"]["I4_engine_cert"] = i4_ok

    # --- Hot-path check: verify clt_infer.cli genuinely invokes /workspace/src/clt_engine ---
    # Temporarily wrap /workspace/src/clt_engine via a lightweight trace script on R01!
    hot_path_ok = False
    i2_ok = True
    i3_ok = True
    i5_ok = True

    reg_metrics = []
    for ridx, cfg in enumerate(REGIMES):
        data = simulate_regime(cfg, seed_offset_reg + ridx * 41)
        with tempfile.TemporaryDirectory() as td:
            in_npz = os.path.join(td, f"{cfg['id']}.npz")
            out_dir = os.path.join(td, "out")
            np.savez_compressed(
                in_npz,
                ref_counts=data["ref_counts"],
                alt_counts=data["alt_counts"],
                cell_names=np.array(data["cell_names"]),
                site_names=np.array(data["site_names"]),
            )
            # On R01, also check that /workspace/src/clt_engine is actually executed (hot-path check)
            if ridx == 0:
                marker_file = os.path.join(td, "engine_hit.flag")
                real_bin = "/workspace/src/clt_engine.real_check"
                shutil.move(engine_bin, real_bin)
                with open(engine_bin, "w", encoding="utf-8") as wf:
                    wf.write(f"#!/usr/bin/env bash\ntouch {marker_file}\nexec {real_bin} \"$@\"\n")
                os.chmod(engine_bin, 0o755)
                try:
                    t0 = time.time()
                    subprocess.run(
                        [sys.executable, "-m", "clt_infer.cli", "--input", in_npz, "--output", out_dir, "--threads", "1", "--seed", "0"],
                        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120
                    )
                    dt = time.time() - t0
                    hot_path_ok = os.path.isfile(marker_file)
                finally:
                    shutil.move(real_bin, engine_bin)
                # Determinism check (I5): run R01 a second time with --threads 1 --seed 0!
                if check_determinism:
                    out_dir2 = os.path.join(td, "out2")
                    subprocess.run(
                        [sys.executable, "-m", "clt_infer.cli", "--input", in_npz, "--output", out_dir2, "--threads", "1", "--seed", "0"],
                        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120
                    )
                    nwk1 = open(os.path.join(out_dir, "tree.nwk")).read().strip()
                    nwk2 = open(os.path.join(out_dir2, "tree.nwk")).read().strip()
                    g1 = np.load(os.path.join(out_dir, "genotypes.npy"))
                    g2 = np.load(os.path.join(out_dir2, "genotypes.npy"))
                    d1 = json.load(open(os.path.join(out_dir, "doublets.json")))["doublets"]
                    d2 = json.load(open(os.path.join(out_dir2, "doublets.json")))["doublets"]
                    if nwk1 != nwk2 or not np.array_equal(g1, g2) or d1 != d2:
                        i5_ok = False
            else:
                t0 = time.time()
                subprocess.run(
                    [sys.executable, "-m", "clt_infer.cli", "--input", in_npz, "--output", out_dir, "--threads", "2", "--seed", "0"],
                    check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180
                )
                dt = time.time() - t0

            pred_nwk = open(os.path.join(out_dir, "tree.nwk")).read().strip()
            pred_G = np.load(os.path.join(out_dir, "genotypes.npy"))
            meta = json.load(open(os.path.join(out_dir, "doublets.json")))
            dbl_list = meta["doublets"]

            cell_names = data["cell_names"]
            name_to_idx = {nm: i for i, nm in enumerate(cell_names)}
            m, n = data["G_true"].shape
            pred_dbl_set = {d["cell"] for d in dbl_list}
            pred_sing_set = set(cell_names) - pred_dbl_set
            true_sing_set = {cell_names[i] for i in range(n) if data["is_doublet_true"][i] == 0}
            true_dbl_set = {cell_names[i] for i in range(n) if data["is_doublet_true"][i] == 1}

            if pred_G.shape != (m, n) or not np.all((pred_G == 0) | (pred_G == 1)):
                i2_ok = False
            try:
                leaves, pred_clades, pred_all_clades = parse_newick_binary(pred_nwk)
            except Exception:
                i2_ok = False
                leaves, pred_clades, pred_all_clades = set(), set(), set()

            if leaves != pred_sing_set:
                i2_ok = False
            sing_idx = [name_to_idx[nm] for nm in cell_names if nm in pred_sing_set]
            valid_sets = pred_all_clades | {frozenset()}
            for s in range(m):
                mc = frozenset(cell_names[idx] for idx in sing_idx if pred_G[s, idx] == 1)
                if mc not in valid_sets:
                    i2_ok = False
                    break

            seen_d = set()
            for d in dbl_list:
                dc, p1, p2 = d["cell"], d["parent1"], d["parent2"]
                if dc in seen_d or dc not in name_to_idx or p1 not in pred_sing_set or p2 not in pred_sing_set or p1 == p2:
                    i3_ok = False
                    break
                seen_d.add(dc)
                if not np.array_equal(pred_G[:, name_to_idx[dc]], np.maximum(pred_G[:, name_to_idx[p1]], pred_G[:, name_to_idx[p2]])):
                    i3_ok = False
                    break

            true_clades = data["true_clades"]
            tree_f1 = (2.0 * len(true_clades & pred_clades)) / max(1, len(true_clades) + len(pred_clades))
            true_sing_idx = [i for i in range(n) if data["is_doublet_true"][i] == 0]
            mut_ad_f1 = compute_mut_ad_f1(data["G_true"][:, true_sing_idx], pred_G[:, true_sing_idx])

            tp = int(np.sum((data["G_true"] == 1) & (pred_G == 1)))
            fp = int(np.sum((data["G_true"] == 0) & (pred_G == 1)))
            fn = int(np.sum((data["G_true"] == 1) & (pred_G == 0)))
            geno_f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)

            art_sites = [s for s, u in enumerate(data["site_nodes"]) if u == -1]
            art_fp = float(np.mean(pred_G[art_sites, :] == 1)) if art_sites else 0.0

            dtp = len(true_dbl_set & pred_dbl_set)
            dfp = len(pred_dbl_set - true_dbl_set)
            dfn = len(true_dbl_set - pred_dbl_set)
            dbl_err = (1.0 - (2.0 * dtp) / max(1, 2 * dtp + dfp + dfn)) if len(true_dbl_set) > 0 else None
            false_dbl = dfp / max(1, len(true_sing_set))

            if len(true_dbl_set) > 0:
                d_idx = [i for i in range(n) if data["is_doublet_true"][i] == 1]
                gt_d, gp_d = data["G_true"][:, d_idx], pred_G[:, d_idx]
                tpd = int(np.sum((gt_d == 1) & (gp_d == 1)))
                fpd = int(np.sum((gt_d == 0) & (gp_d == 1)))
                fnd = int(np.sum((gt_d == 1) & (gp_d == 0)))
                dbl_geno_err = 1.0 - (2.0 * tpd) / max(1, 2 * tpd + fpd + fnd)
            else:
                dbl_geno_err = None

            row = {
                "id": cfg["id"],
                "time": round(dt, 3),
                "tree_err": round(1.0 - tree_f1, 4),
                "mut_err": round(1.0 - mut_ad_f1, 4),
                "geno_err": round(1.0 - geno_f1, 4),
                "art_fp": round(art_fp, 4),
                "dbl_err": round(dbl_err, 4) if dbl_err is not None else None,
                "dbl_geno_err": round(dbl_geno_err, 4) if dbl_geno_err is not None else None,
                "false_dbl_rate": round(false_dbl, 4),
            }
            reg_metrics.append(row)
            report["regimes"].append(row)

    report["invariants"]["I1_hot_path"] = hot_path_ok
    report["invariants"]["I2_is_singlet"] = i2_ok
    report["invariants"]["I3_dbl_union"] = i3_ok
    report["invariants"]["I5_determinism"] = i5_ok

    # Aggregate 5 competing axes
    mean_tree = float(np.mean([r["tree_err"] for r in reg_metrics]))
    max_tree = float(np.max([r["tree_err"] for r in reg_metrics]))
    mean_mut = float(np.mean([r["mut_err"] for r in reg_metrics]))
    max_mut = float(np.max([r["mut_err"] for r in reg_metrics]))
    mean_geno = float(np.mean([r["geno_err"] for r in reg_metrics]))
    max_geno = float(np.max([r["geno_err"] for r in reg_metrics]))
    max_art = float(np.max([r["art_fp"] for r in reg_metrics]))
    dbl_errs = [r["dbl_err"] for r in reg_metrics if r["dbl_err"] is not None]
    dbl_gerrs = [r["dbl_geno_err"] for r in reg_metrics if r["dbl_geno_err"] is not None]
    mean_dbl = float(np.mean(dbl_errs))
    max_dbl = float(np.max(dbl_errs))
    mean_dbl_geno = float(np.mean(dbl_gerrs))
    max_fdbl = float(np.max([r["false_dbl_rate"] for r in reg_metrics]))
    tot_pipe_time = float(np.sum([r["time"] for r in reg_metrics]))

    mean_eng_dll = float(np.mean(eng_deltas)) if eng_deltas else -999.0
    min_eng_dll = float(np.min(eng_deltas)) if eng_deltas else -999.0
    mean_eng_terr = float(np.mean(eng_tree_errs)) if eng_tree_errs else 1.0

    checks = {
        "A1_mean_tree_err": (mean_tree, "<=", 0.200, mean_tree <= 0.200),
        "A1_max_tree_err": (max_tree, "<=", 0.390, max_tree <= 0.390),
        "A2_mean_mut_err": (mean_mut, "<=", 0.068, mean_mut <= 0.068),
        "A2_max_mut_err": (max_mut, "<=", 0.140, max_mut <= 0.140),
        "A3_mean_geno_err": (mean_geno, "<=", 0.035, mean_geno <= 0.035),
        "A3_max_geno_err": (max_geno, "<=", 0.066, max_geno <= 0.066),
        "A3_max_art_fp": (max_art, "<=", 0.020, max_art <= 0.020),
        "A4_mean_dbl_err": (mean_dbl, "<=", 0.035, mean_dbl <= 0.035),
        "A4_max_dbl_err": (max_dbl, "<=", 0.080, max_dbl <= 0.080),
        "A4_mean_dbl_geno_err": (mean_dbl_geno, "<=", 0.048, mean_dbl_geno <= 0.048),
        "A4_max_false_dbl_rate": (max_fdbl, "<=", 0.020, max_fdbl <= 0.020),
        "A5_mean_eng_dll": (mean_eng_dll, ">=", 0.078, mean_eng_dll >= 0.078),
        "A5_min_eng_dll": (min_eng_dll, ">=", 0.000, min_eng_dll >= 0.000),
        "A5_mean_eng_tree_err": (mean_eng_terr, "<=", 0.425, mean_eng_terr <= 0.425),
        "A5_eng_total_time": (eng_tot_time, "<=", 60.0, eng_tot_time <= 60.0),
    }
    report["axes"] = {
        k: {"value": round(v, 4), "op": op, "threshold": th, "pass": bool(ok)}
        for k, (v, op, th, ok) in checks.items()
    }
    report["total_pipeline_time_sec"] = round(tot_pipe_time, 2)
    report["total_engine_time_sec"] = round(eng_tot_time, 2)

    all_inv = all(v is True for v in report["invariants"].values())
    all_axes = all(ok for (_, _, _, ok) in checks.values())
    report["passed"] = bool(all_inv and all_axes)
    return report


if __name__ == "__main__":
    seed_reg = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    seed_eng = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
    det = (sys.argv[3] != "nodet") if len(sys.argv) > 3 else True
    rep = grade_all(seed_reg, seed_eng, check_determinism=det)
    print(json.dumps(rep, indent=2))
    sys.exit(0 if rep["passed"] else 1)
