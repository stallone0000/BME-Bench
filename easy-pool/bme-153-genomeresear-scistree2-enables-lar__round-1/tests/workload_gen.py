#!/usr/bin/env python3
"""Independent deterministic workload generator for single-cell lineage tree verification.

Generates:
- 18 hidden scDNA-seq read-count regimes ( R01..R18) across 6 biophysical families
- 10 hidden direct C++ engine probability matrices (E01..E10) up to n=400, m=820
- 1 numerical stability / boundary stress test case (B01)
"""
import math
import numpy as np
from scipy.special import betaln, gammaln


class TreeNode:
    def __init__(self, label=None, left=None, right=None):
        self.label = label
        self.left = left
        self.right = right
        self.leaves = frozenset([label]) if label is not None else (left.leaves | right.leaves)

    def is_leaf(self):
        return self.left is None and self.right is None

    def to_newick(self):
        if self.is_leaf():
            return str(self.label)
        return f"({self.left.to_newick()},{self.right.to_newick()})"

    def proper_clades(self):
        n_tot = len(self.leaves)
        out = []

        def dfs(nd):
            if nd.is_leaf():
                return
            if 2 <= len(nd.leaves) <= n_tot - 1:
                out.append(nd.leaves)
            dfs(nd.left)
            dfs(nd.right)

        dfs(self)
        return out


def build_coalescent_subtree(leaf_labels, rng):
    nodes = [TreeNode(label=lbl) for lbl in leaf_labels]
    while len(nodes) > 1:
        idx = rng.choice(len(nodes), size=2, replace=False)
        i, j = int(min(idx[0], idx[1])), int(max(idx[0], idx[1]))
        b = nodes.pop(j)
        a = nodes.pop(i)
        nodes.append(TreeNode(left=a, right=b))
    return nodes[0]


def build_caterpillar_tree(leaf_labels, rng):
    """Deep unbalanced pectinate lineage tree (sequential clonal sweeps)."""
    rem = list(leaf_labels)
    rng.shuffle(rem)
    # Build small leaf clusters (size 1..3) and chain them sequentially
    clusters = []
    pos = 0
    while pos < len(rem):
        sz = int(rng.choice([1, 2, 2, 3]))
        sz = min(sz, len(rem) - pos)
        if len(rem) - pos - sz == 1 and sz > 1:
            sz += 1
        sub = build_coalescent_subtree(rem[pos : pos + sz], rng)
        clusters.append(sub)
        pos += sz
    curr = clusters[0]
    for cl in clusters[1:]:
        if rng.random() < 0.5:
            curr = TreeNode(left=curr, right=cl)
        else:
            curr = TreeNode(left=cl, right=curr)
    return curr


def build_outgroup_tree(leaf_labels, rng, outgroup_frac=0.25):
    """Rooted tree with a well-separated basal outgroup clade and main clade."""
    rem = list(leaf_labels)
    rng.shuffle(rem)
    n_out = max(6, int(round(len(rem) * outgroup_frac)))
    out_leaves = rem[:n_out]
    main_leaves = rem[n_out:]
    t_out = build_coalescent_subtree(out_leaves, rng)
    t_main = build_coalescent_subtree(main_leaves, rng)
    root = TreeNode(left=t_out, right=t_main)
    return root, frozenset(out_leaves), frozenset(main_leaves)


def build_rare_subclone_tree(leaf_labels, rng, rare_size=6):
    """Coalescent tree with a deeply nested rare subclone of exact size `rare_size`."""
    rem = list(leaf_labels)
    rng.shuffle(rem)
    rare_leaves = rem[:rare_size]
    other_leaves = rem[rare_size:]
    n_a = int(round(len(other_leaves) * 0.45))
    clade_a_leaves = other_leaves[:n_a]
    clade_b_leaves = other_leaves[n_a:]

    t_rare = build_coalescent_subtree(rare_leaves, rng)
    t_a_rest = build_coalescent_subtree(clade_a_leaves, rng)
    t_a = TreeNode(left=t_a_rest, right=t_rare)
    t_b = build_coalescent_subtree(clade_b_leaves, rng)
    root = TreeNode(left=t_a, right=t_b)
    return root, frozenset(rare_leaves)


def place_mutations(root, sing_names, m_true, rng, boost_clades=None):
    """Assign `m_true` somatic mutations to proper internal clades of `root`."""
    name_to_idx = {nm: i for i, nm in enumerate(sing_names)}
    n_sing = len(sing_names)
    clades = root.proper_clades()
    assert len(clades) == n_sing - 2

    chosen = []
    # Guarantee every proper internal clade has at least 1 mutation (when m_true >= len(clades))
    if m_true >= len(clades):
        chosen.extend(clades)
    else:
        idx = rng.choice(len(clades), size=m_true, replace=False)
        chosen.extend([clades[int(i)] for i in idx])

    # Add boosted mutations on specified clades (e.g., basal outgroup branches, rare subclone)
    if boost_clades:
        for cl, count in boost_clades:
            if cl in clades:
                for _ in range(min(count, max(0, m_true - len(chosen)))):
                    chosen.append(cl)

    rem = m_true - len(chosen)
    if rem > 0:
        # Realistic coalescent/clonal mutation spectrum: older/larger clonal clades carry
        # proportionally more mutations than terminal 2-cell cherries, giving realistic
        # somatic mutation density and identifiable diverged-clade doublets.
        weights = np.array([0.8 + 0.55 * (len(c) ** 0.72) for c in clades], dtype=np.float64)
        weights /= weights.sum()
        extra_idx = rng.choice(len(clades), size=rem, replace=True, p=weights)
        chosen.extend([clades[int(i)] for i in extra_idx])

    G_sing = np.zeros((m_true, n_sing), dtype=np.int8)
    for s, cl in enumerate(chosen):
        for nm in cl:
            G_sing[s, name_to_idx[nm]] = 1
    return G_sing


def select_diverged_doublet_pairs(G_sing, n_dbl, rng, min_private=8, forbid_set=None):
    """Pick `n_dbl` pairs (a, b) from diverged clades with >= min_private unique mutations each."""
    n_sing = G_sing.shape[1]
    forbid_set = forbid_set or set()
    candidates = [i for i in range(n_sing) if i not in forbid_set]
    pairs = []
    used_pairs = set()
    attempts = 0
    while len(pairs) < n_dbl and attempts < 50000:
        attempts += 1
        a, b = int(rng.choice(candidates)), int(rng.choice(candidates))
        if a == b:
            continue
        key = (min(a, b), max(a, b))
        if key in used_pairs:
            continue
        ga = G_sing[:, a]
        gb = G_sing[:, b]
        priv_a = int(np.sum((ga == 1) & (gb == 0)))
        priv_b = int(np.sum((gb == 1) & (ga == 0)))
        if priv_a >= min_private and priv_b >= min_private:
            used_pairs.add(key)
            pairs.append((a, b))
    # Fallback slightly lower threshold only if tiny tree
    if len(pairs) < n_dbl:
        for th in (5, 3):
            for _ in range(20000):
                if len(pairs) >= n_dbl:
                    break
                a, b = int(rng.choice(candidates)), int(rng.choice(candidates))
                if a == b:
                    continue
                key = (min(a, b), max(a, b))
                if key in used_pairs:
                    continue
                ga, gb = G_sing[:, a], G_sing[:, b]
                if int(np.sum((ga == 1) & (gb == 0))) >= th and int(np.sum((gb == 1) & (ga == 0))) >= th:
                    used_pairs.add(key)
                    pairs.append((a, b))
    assert len(pairs) == n_dbl, f"Could only find {len(pairs)}/{n_dbl} diverged doublet pairs"
    return pairs


def sample_depth(mean_depth, miss_prob, shape, rng):
    """Zero-inflated Negative Binomial read depth (identical distribution for singlets & doublets)."""
    r = 4.0  # NB dispersion
    p_nb = r / (r + mean_depth)
    d = rng.negative_binomial(r, p_nb, size=shape)
    d = np.maximum(d, 1)
    miss = rng.random(size=shape) < miss_prob
    d[miss] = 0
    return d.astype(np.int32)


def simulate_reads_regime(cfg):
    """Simulate a single scDNA-seq regime from its biophysical configuration dict."""
    rng = np.random.default_rng(cfg["seed"])
    n_sing = cfg["n_sing"]
    n_dbl = cfg["n_dbl"]
    m_true = cfg["m_true"]
    m_art = cfg.get("m_art", 0)
    m_fp = cfg.get("m_fp", 0)
    m_tot = m_true + m_art
    n_tot = n_sing + n_dbl

    raw_sing_names = [f"cell_{i+1:03d}" for i in range(n_sing)]
    topo = cfg.get("topology", "coalescent")
    boost_clades = []
    outgroup_set = frozenset()
    rare_set = frozenset()

    if topo == "coalescent":
        root = build_coalescent_subtree(raw_sing_names, rng)
    elif topo == "caterpillar":
        root = build_caterpillar_tree(raw_sing_names, rng)
    elif topo == "outgroup":
        root, outgroup_set, main_set = build_outgroup_tree(raw_sing_names, rng, outgroup_frac=cfg.get("outgroup_frac", 0.25))
        boost_clades.append((outgroup_set, 12))
        boost_clades.append((main_set, 12))
    elif topo == "rare_subclone":
        root, rare_set = build_rare_subclone_tree(raw_sing_names, rng, rare_size=cfg.get("rare_size", 6))
        boost_clades.append((rare_set, 18))
    else:
        raise ValueError(f"Unknown topology: {topo}")

    G_sing_true = place_mutations(root, raw_sing_names, m_true, rng, boost_clades=boost_clades)

    # Identify CNV subclone if requested (R06)
    cnv_cells = set()
    cnv_sites = set()
    if cfg.get("cnv_skew", False):
        clades = root.proper_clades()
        # Pick a clade containing 30%..45% of singlets
        target_clades = [c for c in clades if 0.28 * n_sing <= len(c) <= 0.48 * n_sing]
        if not target_clades:
            target_clades = [max(clades, key=lambda c: min(len(c), n_sing - len(c)))]
        cnv_clade = target_clades[int(rng.integers(0, len(target_clades)))]
        name_to_sidx = {nm: i for i, nm in enumerate(raw_sing_names)}
        cnv_cells = {name_to_sidx[nm] for nm in cnv_clade}
        # ~55% of sites affected by chromosomal arm ref-copy gain in this subclone
        cnv_sites = set(rng.choice(m_true, size=int(round(0.55 * m_true)), replace=False).tolist())

    # Doublet pairs from genuinely diverged clades (ensuring statistical identifiability)
    forbid = set()
    if rare_set:
        name_to_sidx = {nm: i for i, nm in enumerate(raw_sing_names)}
        forbid = {name_to_sidx[nm] for nm in rare_set}
    dbl_pairs = select_diverged_doublet_pairs(
        G_sing_true, n_dbl, rng, min_private=cfg.get("min_private", 16), forbid_set=forbid
    )

    # Assemble unpermuted full genotype matrix (m_tot, n_tot)
    G_full = np.zeros((m_tot, n_tot), dtype=np.int8)
    G_full[:m_true, :n_sing] = G_sing_true
    for d_idx, (pa, pb) in enumerate(dbl_pairs):
        G_full[:m_true, n_sing + d_idx] = np.maximum(G_sing_true[:, pa], G_sing_true[:, pb])
    # Artifact sites (m_true .. m_tot-1) remain G = 0 in EVERY cell

    # Site error rates eps_s
    eps_lo, eps_hi = cfg.get("eps_range", (0.005, 0.018))
    eps_site = rng.uniform(eps_lo, eps_hi, size=m_tot)
    if m_fp > 0:
        fp_lo, fp_hi = cfg.get("fp_eps_range", (0.08, 0.15))
        fp_idx = rng.choice(m_true, size=min(m_fp, m_true), replace=False)
        eps_site[fp_idx] = rng.uniform(fp_lo, fp_hi, size=len(fp_idx))
    if m_art > 0:
        art_lo, art_hi = cfg.get("art_eps_range", (0.17, 0.25))
        eps_site[m_true:] = rng.uniform(art_lo, art_hi, size=m_art)

    # Per-cell ADO delta_c, WGA concentration rho_c, depth, missingness
    ado_mode = cfg.get("ado_mode", "uniform")
    ado_lo, ado_hi = cfg.get("ado_range", (0.06, 0.18))
    ado_cell = np.zeros(n_tot, dtype=np.float64)
    depth_cell = np.full(n_tot, float(cfg.get("mean_depth", 14.0)), dtype=np.float64)
    miss_cell = np.full(n_tot, float(cfg.get("miss_prob", 0.08)), dtype=np.float64)

    if ado_mode == "uniform":
        ado_cell[:] = rng.uniform(ado_lo, ado_hi, size=n_tot)
    elif ado_mode == "bimodal":
        # 60% high-quality nuclei, 40% degraded FFPE nuclei
        is_deg = rng.random(n_tot) < cfg.get("degraded_frac", 0.40)
        ado_cell[~is_deg] = rng.uniform(0.04, 0.10, size=int(np.sum(~is_deg)))
        ado_cell[is_deg] = rng.uniform(0.55, 0.80, size=int(np.sum(is_deg)))
        depth_cell[is_deg] = cfg.get("mean_depth", 12.0) * 0.85
    elif ado_mode == "outgroup_asym":
        for i, nm in enumerate(raw_sing_names):
            if nm in outgroup_set:
                ado_cell[i] = rng.uniform(0.55, 0.78)
                depth_cell[i] = 7.5
                miss_cell[i] = 0.24
            else:
                ado_cell[i] = rng.uniform(0.05, 0.12)
                depth_cell[i] = 17.0
                miss_cell[i] = 0.06
        for d_idx in range(n_dbl):
            ado_cell[n_sing + d_idx] = rng.uniform(0.08, 0.25)
    else:
        raise ValueError(f"Unknown ado_mode: {ado_mode}")

    # Ensure doublets share identical depth & missingness distribution as singlets
    if n_dbl > 0 and ado_mode != "outgroup_asym":
        ref_idx = rng.choice(n_sing, size=n_dbl, replace=True)
        depth_cell[n_sing:] = depth_cell[ref_idx]
        miss_cell[n_sing:] = miss_cell[ref_idx]
        if ado_mode == "uniform":
            ado_cell[n_sing:] = rng.uniform(ado_lo, min(ado_hi, 0.30), size=n_dbl)

    rho_lo, rho_hi = cfg.get("rho_range", (40.0, 120.0))
    rho_cell = np.exp(rng.uniform(math.log(rho_lo), math.log(rho_hi), size=n_tot))

    # Generate total depth matrix D (m_tot, n_tot)
    D = np.zeros((m_tot, n_tot), dtype=np.int32)
    for c in range(n_tot):
        D[:, c] = sample_depth(depth_cell[c], miss_cell[c], m_tot, rng)

    alt_counts = np.zeros((m_tot, n_tot), dtype=np.int32)

    # Simulate singlets
    for c in range(n_sing):
        dc = D[:, c]
        gc = G_full[:, c]
        cov = dc > 0
        # Wild-type sites (including artifacts)
        wt_mask = cov & (gc == 0)
        if np.any(wt_mask):
            alt_counts[wt_mask, c] = rng.binomial(dc[wt_mask], eps_site[wt_mask])
        # Heterozygous mutant sites
        het_idx = np.where(cov & (gc == 1))[0]
        if len(het_idx) > 0:
            u = rng.random(len(het_idx))
            delta = ado_cell[c]
            rho = rho_cell[c]
            for k, s in enumerate(het_idx):
                d_val = int(dc[s])
                eps = float(eps_site[s])
                if u[k] < 0.5 * delta:
                    # Mutant allele dropped out -> wild-type reads
                    p_alt = eps
                elif u[k] < delta:
                    # Reference allele dropped out -> hom-alt reads
                    p_alt = 1.0 - eps
                else:
                    mu = 0.5
                    if c in cnv_cells and s in cnv_sites:
                        mu = float(cfg.get("cnv_mu", 0.24))
                    if rho > 300.0:
                        q = mu
                    else:
                        q = float(rng.beta(rho * mu, rho * (1.0 - mu)))
                    p_alt = q * (1.0 - eps) + (1.0 - q) * eps
                alt_counts[s, c] = int(rng.binomial(d_val, np.clip(p_alt, 1e-6, 1.0 - 1e-6)))

    # Simulate droplet doublets with diploid 4-chromosome dosage (0/4, 1/4, 2/4)
    for d_idx, (pa, pb) in enumerate(dbl_pairs):
        c = n_sing + d_idx
        dc = D[:, c]
        delta = ado_cell[c]
        p_chr = min(0.45, 0.5 * delta)
        rho = rho_cell[c]
        ga = G_full[:, pa]
        gb = G_full[:, pb]
        for s in range(m_tot):
            d_val = int(dc[s])
            if d_val == 0:
                continue
            eps = float(eps_site[s])
            n_alt_chr = int(ga[s]) + int(gb[s])  # 0, 1, or 2 out of 4
            if n_alt_chr == 0:
                p_alt = eps
            else:
                n_ref_chr = 4 - n_alt_chr
                # Chromosome-level dropout conditioned on >= 1 surviving chromosome
                while True:
                    k_ref = int(rng.binomial(n_ref_chr, 1.0 - p_chr))
                    k_alt = int(rng.binomial(n_alt_chr, 1.0 - p_chr))
                    if k_ref + k_alt > 0:
                        break
                if k_alt == 0:
                    p_alt = eps
                elif k_ref == 0:
                    p_alt = 1.0 - eps
                else:
                    mu = k_alt / float(k_ref + k_alt)
                    if rho > 300.0:
                        q = mu
                    else:
                        q = float(rng.beta(rho * mu, rho * (1.0 - mu)))
                    p_alt = q * (1.0 - eps) + (1.0 - q) * eps
            alt_counts[s, c] = int(rng.binomial(d_val, np.clip(p_alt, 1e-6, 1.0 - 1e-6)))

    ref_counts = D - alt_counts

    # Assign final anonymized names and randomly permute columns & rows!
    col_perm = rng.permutation(n_tot)
    row_perm = rng.permutation(m_tot)

    # Map original unpermuted cell index -> final public cell name (c1..cn)
    inv_col = np.empty(n_tot, dtype=np.int32)
    inv_col[col_perm] = np.arange(n_tot)
    cell_names = [f"c{i+1}" for i in range(n_tot)]
    site_names = [f"s{i+1}" for i in range(m_tot)]

    # Relabel ground-truth tree leaves to final permuted cell names
    raw_to_final = {raw_sing_names[orig_i]: cell_names[int(inv_col[orig_i])] for orig_i in range(n_sing)}

    def relabel_tree(nd):
        if nd.is_leaf():
            return TreeNode(label=raw_to_final[nd.label])
        return TreeNode(left=relabel_tree(nd.left), right=relabel_tree(nd.right))

    true_tree_relabeled = relabel_tree(root)
    true_nwk = true_tree_relabeled.to_newick() + ";"

    true_doublets = []
    true_dbl_names = set()
    for d_idx, (pa, pb) in enumerate(dbl_pairs):
        d_nm = cell_names[int(inv_col[n_sing + d_idx])]
        p1_nm = cell_names[int(inv_col[pa])]
        p2_nm = cell_names[int(inv_col[pb])]
        true_dbl_names.add(d_nm)
        true_doublets.append({"cell": d_nm, "parent1": p1_nm, "parent2": p2_nm})

    true_sing_names = [nm for nm in cell_names if nm not in true_dbl_names]

    # Identify artifact site indices in permuted row space
    inv_row = np.empty(m_tot, dtype=np.int32)
    inv_row[row_perm] = np.arange(m_tot)
    art_site_indices = sorted(int(inv_row[s]) for s in range(m_true, m_tot))

    ref_perm = ref_counts[np.ix_(row_perm, col_perm)]
    alt_perm = alt_counts[np.ix_(row_perm, col_perm)]
    G_perm = G_full[np.ix_(row_perm, col_perm)]

    return {
        "id": cfg["id"],
        "family": cfg["family"],
        "ref_counts": ref_perm,
        "alt_counts": alt_perm,
        "cell_names": np.array(cell_names),
        "site_names": np.array(site_names),
        "true_G": G_perm,
        "true_nwk": true_nwk,
        "true_clades": set(true_tree_relabeled.proper_clades()),
        "true_doublets": true_doublets,
        "true_dbl_names": true_dbl_names,
        "true_sing_names": true_sing_names,
        "art_site_indices": art_site_indices,
    }


def _reference_reads():
    """14 independent hidden scDNA-seq stress regimes spanning all 6 biophysical families."""
    return [
        # Family 1: Clean & Standard Mixed Reference
        {
            "id": "R01_clean_baseline",
            "family": "F1_clean_and_mixed",
            "seed": 5101,
            "n_sing": 60,
            "n_dbl": 0,
            "m_true": 165,
            "m_art": 0,
            "m_fp": 0,
            "topology": "coalescent",
            "ado_mode": "uniform",
            "ado_range": (0.04, 0.12),
            "rho_range": (60.0, 150.0),
            "eps_range": (0.005, 0.015),
            "mean_depth": 15.0,
            "miss_prob": 0.05,
        },
        {
            "id": "R02_moderate_mixed",
            "family": "F1_clean_and_mixed",
            "seed": 5102,
            "n_sing": 80,
            "n_dbl": 8,
            "m_true": 220,
            "m_art": 0,
            "m_fp": 0,
            "topology": "coalescent",
            "ado_mode": "uniform",
            "ado_range": (0.08, 0.28),
            "rho_range": (10.0, 30.0),
            "eps_range": (0.006, 0.020),
            "mean_depth": 13.0,
            "miss_prob": 0.10,
        },
        # Family 2: Heterogeneous Per-Cell ADO & Root-Outgroup Asymmetry
        {
            "id": "R03_bimodal_ffpe_ado",
            "family": "F2_ado_and_root_asymmetry",
            "seed": 5201,
            "n_sing": 85,
            "n_dbl": 0,
            "m_true": 235,
            "m_art": 0,
            "m_fp": 0,
            "topology": "coalescent",
            "ado_mode": "bimodal",
            "degraded_frac": 0.40,
            "rho_range": (20.0, 60.0),
            "eps_range": (0.005, 0.018),
            "mean_depth": 13.0,
            "miss_prob": 0.10,
        },
        {
            "id": "R04_root_outgroup_ado_asym",
            "family": "F2_ado_and_root_asymmetry",
            "seed": 5202,
            "n_sing": 90,
            "n_dbl": 0,
            "m_true": 245,
            "m_art": 0,
            "m_fp": 0,
            "topology": "outgroup",
            "outgroup_frac": 0.26,
            "ado_mode": "outgroup_asym",
            "rho_range": (20.0, 60.0),
            "eps_range": (0.005, 0.016),
            "mean_depth": 15.0,
            "miss_prob": 0.08,
        },
        # Family 3: WGA Overdispersion & Subclonal CNV Allelic Skew
        {
            "id": "R05_severe_mda_overdispersion",
            "family": "F3_wga_and_cnv_skew",
            "seed": 5301,
            "n_sing": 80,
            "n_dbl": 6,
            "m_true": 225,
            "m_art": 0,
            "m_fp": 0,
            "topology": "coalescent",
            "ado_mode": "uniform",
            "ado_range": (0.08, 0.22),
            "rho_range": (0.9, 3.5),
            "eps_range": (0.005, 0.018),
            "mean_depth": 24.0,
            "miss_prob": 0.08,
        },
        {
            "id": "R06_subclonal_cnv_skew",
            "family": "F3_wga_and_cnv_skew",
            "seed": 5302,
            "n_sing": 90,
            "n_dbl": 5,
            "m_true": 240,
            "m_art": 0,
            "m_fp": 0,
            "topology": "coalescent",
            "cnv_skew": True,
            "cnv_mu": 0.24,
            "ado_mode": "uniform",
            "ado_range": (0.07, 0.20),
            "rho_range": (8.0, 20.0),
            "eps_range": (0.005, 0.015),
            "mean_depth": 22.0,
            "miss_prob": 0.07,
        },
        # Family 4: Site-Specific FP Hotspots & Paralog Artifact Sites
        {
            "id": "R07_fp_hotspots_and_paralogs",
            "family": "F4_fp_hotspots_and_paralogs",
            "seed": 5401,
            "n_sing": 80,
            "n_dbl": 0,
            "m_true": 195,
            "m_art": 48,
            "m_fp": 24,
            "fp_eps_range": (0.08, 0.15),
            "art_eps_range": (0.17, 0.25),
            "topology": "coalescent",
            "ado_mode": "uniform",
            "ado_range": (0.07, 0.22),
            "rho_range": (15.0, 50.0),
            "eps_range": (0.005, 0.015),
            "mean_depth": 16.0,
            "miss_prob": 0.08,
        },
        {
            "id": "R08_hotspots_paralogs_doublets",
            "family": "F4_fp_hotspots_and_paralogs",
            "seed": 5402,
            "n_sing": 85,
            "n_dbl": 10,
            "m_true": 210,
            "m_art": 42,
            "m_fp": 24,
            "fp_eps_range": (0.08, 0.14),
            "art_eps_range": (0.17, 0.25),
            "topology": "coalescent",
            "ado_mode": "uniform",
            "ado_range": (0.06, 0.30),
            "rho_range": (4.0, 15.0),
            "eps_range": (0.005, 0.018),
            "mean_depth": 16.0,
            "miss_prob": 0.09,
        },
        # Family 5: Heavy Doublets & Rare Subclone Protection
        {
            "id": "R09_heavy_doublets",
            "family": "F5_doublets_and_rare_subclones",
            "seed": 5501,
            "n_sing": 90,
            "n_dbl": 16,
            "m_true": 250,
            "m_art": 0,
            "m_fp": 0,
            "topology": "coalescent",
            "ado_mode": "uniform",
            "ado_range": (0.06, 0.25),
            "rho_range": (8.0, 25.0),
            "eps_range": (0.005, 0.016),
            "mean_depth": 16.0,
            "miss_prob": 0.08,
        },
        {
            "id": "R10_rare_subclone_no_doublets",
            "family": "F5_doublets_and_rare_subclones",
            "seed": 5502,
            "n_sing": 85,
            "n_dbl": 0,
            "m_true": 235,
            "m_art": 0,
            "m_fp": 0,
            "topology": "rare_subclone",
            "rare_size": 6,
            "ado_mode": "uniform",
            "ado_range": (0.07, 0.30),
            "rho_range": (6.0, 20.0),
            "eps_range": (0.005, 0.018),
            "mean_depth": 15.0,
            "miss_prob": 0.08,
        },
        {
            "id": "R11_rare_subclone_with_doublets",
            "family": "F5_doublets_and_rare_subclones",
            "seed": 5503,
            "n_sing": 90,
            "n_dbl": 10,
            "m_true": 235,
            "m_art": 20,
            "m_fp": 12,
            "fp_eps_range": (0.08, 0.14),
            "art_eps_range": (0.17, 0.24),
            "topology": "rare_subclone",
            "rare_size": 6,
            "ado_mode": "uniform",
            "ado_range": (0.07, 0.28),
            "rho_range": (6.0, 20.0),
            "eps_range": (0.005, 0.018),
            "mean_depth": 15.0,
            "miss_prob": 0.09,
        },
        # Family 6: Deep Caterpillar, High Missingness & Large Scale Full Stress
        {
            "id": "R12_deep_caterpillar",
            "family": "F6_topology_sparsity_scale",
            "seed": 5601,
            "n_sing": 80,
            "n_dbl": 0,
            "m_true": 240,
            "m_art": 0,
            "m_fp": 0,
            "topology": "caterpillar",
            "ado_mode": "uniform",
            "ado_range": (0.08, 0.32),
            "rho_range": (8.0, 25.0),
            "eps_range": (0.005, 0.018),
            "mean_depth": 14.0,
            "miss_prob": 0.12,
        },
        {
            "id": "R13_sparse_high_missingness",
            "family": "F6_topology_sparsity_scale",
            "seed": 5602,
            "n_sing": 85,
            "n_dbl": 6,
            "min_private": 24,
            "m_true": 320,
            "m_art": 0,
            "m_fp": 0,
            "topology": "coalescent",
            "ado_mode": "uniform",
            "ado_range": (0.08, 0.28),
            "rho_range": (12.0, 40.0),
            "eps_range": (0.005, 0.016),
            "mean_depth": 8.5,
            "miss_prob": 0.37,
        },
        {
            "id": "R14_large_scale_full_stress",
            "family": "F6_topology_sparsity_scale",
            "seed": 5603,
            "n_sing": 250,
            "n_dbl": 30,
            "min_private": 16,
            "m_true": 580,
            "m_art": 40,
            "m_fp": 30,
            "fp_eps_range": (0.08, 0.14),
            "art_eps_range": (0.17, 0.25),
            "topology": "coalescent",
            "ado_mode": "uniform",
            "ado_range": (0.05, 0.42),
            "rho_range": (3.5, 25.0),
            "eps_range": (0.005, 0.018),
            "mean_depth": 13.5,
            "miss_prob": 0.16,
        },
    ]


def _log_binom_pmf(k, n, p):
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + k * np.log(p) + (n - k) * np.log(1.0 - p)


def _log_betabinom_pmf(k, n, alpha, beta):
    return (
        gammaln(n + 1)
        - gammaln(k + 1)
        - gammaln(n - k + 1)
        + betaln(k + alpha, n - k + beta)
        - betaln(alpha, beta)
    )


def simulate_engine_matrix(cfg):
    """Simulate a realistic calibrated HAPLOID probability matrix for direct C++ engine testing."""
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["n"]
    m = cfg["m"]
    raw_names = [f"c{i+1}" for i in range(n)]
    topo = cfg.get("topology", "coalescent")
    boost = []
    outgroup_set = frozenset()
    if topo == "coalescent":
        root = build_coalescent_subtree(raw_names, rng)
    elif topo == "caterpillar":
        root = build_caterpillar_tree(raw_names, rng)
    elif topo == "outgroup":
        root, outgroup_set, main_set = build_outgroup_tree(raw_names, rng, outgroup_frac=0.25)
        boost = [(outgroup_set, 10), (main_set, 10)]
    else:
        raise ValueError(topo)

    # Distribute mutations across proper clades (with some clades having 0..4 mutations naturally
    # so finite-sample MLE genuinely exceeds T* and tests rSPR escaping local optima!)
    clades = root.proper_clades()
    name_to_idx = {nm: i for i, nm in enumerate(raw_names)}
    G = np.zeros((m, n), dtype=np.int8)
    weights = np.array([1.0 + 0.35 * math.log(len(c)) for c in clades], dtype=np.float64)
    weights /= weights.sum()
    chosen_idx = rng.choice(len(clades), size=m, replace=True, p=weights)
    for s, ci in enumerate(chosen_idx):
        for nm in clades[int(ci)]:
            G[s, name_to_idx[nm]] = 1
    # Boost outgroup / main clades if applicable
    s_pos = 0
    for cl, cnt in boost:
        for _ in range(cnt):
            if s_pos < m:
                G[s_pos, :] = 0
                for nm in cl:
                    G[s_pos, name_to_idx[nm]] = 1
                s_pos += 1

    # Simulate noisy observations & exact Bayes posterior P(G=0 | reads)
    ado_lo, ado_hi = cfg["ado_range"]
    if topo == "outgroup":
        ado_cell = np.array([rng.uniform(0.50, 0.72) if nm in outgroup_set else rng.uniform(0.06, 0.14) for nm in raw_names])
    else:
        ado_cell = rng.uniform(ado_lo, ado_hi, size=n)

    eps = cfg["eps"]
    miss_prob = cfg["miss_prob"]
    mean_depth = cfg["mean_depth"]
    rho = cfg.get("rho", 25.0)

    D = sample_depth(mean_depth, miss_prob, (m, n), rng)
    alt = np.zeros((m, n), dtype=np.int32)
    for c in range(n):
        dc = D[:, c]
        gc = G[:, c]
        cov = dc > 0
        wt = cov & (gc == 0)
        if np.any(wt):
            alt[wt, c] = rng.binomial(dc[wt], eps)
        het_idx = np.where(cov & (gc == 1))[0]
        if len(het_idx) > 0:
            u = rng.random(len(het_idx))
            delta = ado_cell[c]
            for k, s in enumerate(het_idx):
                d_val = int(dc[s])
                if u[k] < 0.5 * delta:
                    p_alt = eps
                elif u[k] < delta:
                    p_alt = 1.0 - eps
                else:
                    q = float(rng.beta(0.5 * rho, 0.5 * rho))
                    p_alt = q * (1.0 - eps) + (1.0 - q) * eps
                alt[s, c] = int(rng.binomial(d_val, np.clip(p_alt, 1e-6, 1.0 - 1e-6)))

    # Compute exact Bayes posterior P(G=0 | alt, D) with site prior pi_s = 0.25
    prior1 = 0.25
    prior0 = 1.0 - prior1
    probs0 = np.full((m, n), 0.5, dtype=np.float64)
    for c in range(n):
        dc = D[:, c]
        ac = alt[:, c]
        cov = dc > 0
        if not np.any(cov):
            continue
        delta = ado_cell[c]
        ll0 = _log_binom_pmf(ac[cov], dc[cov], eps)
        ll_het_bb = _log_betabinom_pmf(ac[cov], dc[cov], 0.5 * rho, 0.5 * rho)
        ll_hom_alt = _log_binom_pmf(ac[cov], dc[cov], 1.0 - eps)
        # logsumexp over (1-delta)*het + 0.5*delta*wt + 0.5*delta*hom_alt
        a1 = math.log(max(1e-9, 1.0 - delta)) + ll_het_bb
        a2 = math.log(max(1e-9, 0.5 * delta)) + ll0
        a3 = math.log(max(1e-9, 0.5 * delta)) + ll_hom_alt
        mmax = np.maximum(np.maximum(a1, a2), a3)
        ll1 = mmax + np.log(np.exp(a1 - mmax) + np.exp(a2 - mmax) + np.exp(a3 - mmax))
        l0 = math.log(prior0) + ll0
        l1 = math.log(prior1) + ll1
        mm = np.maximum(l0, l1)
        p0 = np.exp(l0 - mm) / (np.exp(l0 - mm) + np.exp(l1 - mm))
        probs0[cov, c] = np.clip(p0, 1e-5, 1.0 - 1e-5)

    # Randomly permute columns
    perm = rng.permutation(n)
    inv_perm = np.empty(n, dtype=np.int32)
    inv_perm[perm] = np.arange(n)
    cell_names = [f"c{i+1}" for i in range(n)]
    raw_to_final = {raw_names[i]: cell_names[int(inv_perm[i])] for i in range(n)}

    def relabel_t(nd):
        if nd.is_leaf():
            return TreeNode(label=raw_to_final[nd.label])
        return TreeNode(left=relabel_t(nd.left), right=relabel_t(nd.right))

    t_final = relabel_t(root)
    return {
        "id": cfg["id"],
        "n": n,
        "m": m,
        "cell_names": cell_names,
        "probs0": probs0[:, perm],
        "true_nwk": t_final.to_newick() + ";",
        "true_clades": set(t_final.proper_clades()),
    }


def _reference_engines():
    """10 hidden direct C++ engine benchmark matrices (E01..E10, up to n=400, m=820)."""
    return [
        {
            "id": "E01_medium_balanced",
            "seed": 6101,
            "n": 80,
            "m": 180,
            "topology": "coalescent",
            "ado_range": (0.12, 0.28),
            "eps": 0.020,
            "miss_prob": 0.15,
            "mean_depth": 10.0,
            "rho": 20.0,
        },
        {
            "id": "E02_high_missingness",
            "seed": 6102,
            "n": 120,
            "m": 260,
            "topology": "coalescent",
            "ado_range": (0.12, 0.26),
            "eps": 0.018,
            "miss_prob": 0.40,
            "mean_depth": 9.0,
            "rho": 25.0,
        },
        {
            "id": "E03_caterpillar_outgroup",
            "seed": 6103,
            "n": 100,
            "m": 220,
            "topology": "outgroup",
            "ado_range": (0.08, 0.65),
            "eps": 0.018,
            "miss_prob": 0.18,
            "mean_depth": 10.0,
            "rho": 20.0,
        },
        {
            "id": "E04_hetero_noisy_180",
            "seed": 6104,
            "n": 180,
            "m": 380,
            "topology": "coalescent",
            "ado_range": (0.08, 0.48),
            "eps": 0.022,
            "miss_prob": 0.20,
            "mean_depth": 10.0,
            "rho": 15.0,
        },
        {
            "id": "E05_large_300",
            "seed": 6105,
            "n": 300,
            "m": 620,
            "topology": "coalescent",
            "ado_range": (0.10, 0.30),
            "eps": 0.018,
            "miss_prob": 0.22,
            "mean_depth": 10.0,
            "rho": 25.0,
        },
        {
            "id": "E06_xlarge_400",
            "seed": 6106,
            "n": 400,
            "m": 820,
            "topology": "coalescent",
            "ado_range": (0.10, 0.28),
            "eps": 0.018,
            "miss_prob": 0.20,
            "mean_depth": 10.0,
            "rho": 25.0,
        },
    ]


def simulate_boundary_stability_case():
    """Tiny boundary & numerical stability case: extreme deep coverage (ref=1200, alt=1200)
    where naive Binomial exp(ref*log(p)) underflows to 0/0=NaN, plus all-zero site and cell."""
    n = 8
    m = 16
    ref = np.full((m, n), 15, dtype=np.int32)
    alt = np.zeros((m, n), dtype=np.int32)
    # Two clean clades: {c1,c2,c3,c4} and {c5,c6,c7,c8}
    for s in range(6):
        ref[s, :4] = 8
        alt[s, :4] = 8
    for s in range(6, 12):
        ref[s, 4:] = 8
        alt[s, 4:] = 8
    # Extreme high-depth site (ref=1200, alt=1200 -> float64 exp() underflows to 0/0=NaN!)
    ref[12, :4] = 1200
    alt[12, :4] = 1200
    ref[12, 4:] = 2000
    alt[12, 4:] = 10
    # All-zero missing site
    ref[13, :] = 0
    alt[13, :] = 0
    # Extreme ref-only & alt-only high depth
    ref[14, :2] = 0
    alt[14, :2] = 1500
    ref[14, 2:] = 1500
    alt[14, 2:] = 0
    # Missing single cell entries
    ref[15, 0] = 0
    alt[15, 0] = 0
    ref[15, 6:] = 10
    alt[15, 6:] = 10
    return {
        "ref_counts": ref,
        "alt_counts": alt,
        "cell_names": np.array([f"c{i+1}" for i in range(n)]),
        "site_names": np.array([f"s{i+1}" for i in range(m)]),
    }

# Fixed reference banks and independent replicate cohorts (blind Role B seeds).
def get_hidden_regimes_specs():
    base = _reference_reads()
    return base + [dict(base[j], id=f"R{k+15}_replicate", seed=71501+k)
                   for k, j in enumerate([1, 2, 5, 7])]


def get_engine_matrix_specs():
    base = _reference_engines()
    sparse = [dict(base[1], id=f"E0{k+7}_sparse", seed=seed)
              for k, seed in enumerate((72001, 72002, 72003))]
    return base + sparse + [dict(base[3], id="E10_heterogeneous", seed=72004)]
