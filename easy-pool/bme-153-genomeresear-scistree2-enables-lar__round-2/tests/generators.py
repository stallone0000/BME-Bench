"""Independent synthetic workload generators strictly following CONTRACT.md."""
import math
import numpy as np


def _build_coalescent(n, rng):
    """Build a rooted binary coalescent tree over 0..n-1.
    Returns (node_sets, parent_edge, root_id, children_map).
    """
    t = 0.0
    active = list(range(n))
    node_sets = [{i} for i in range(n)]
    node_time = [0.0] * n
    parent_edge = {}
    children = {}
    while len(active) > 1:
        k = len(active)
        dt = float(rng.exponential(2.0 / (k * (k - 1))))
        t += dt
        i, j = rng.choice(len(active), size=2, replace=False)
        u, v = active[int(i)], active[int(j)]
        nid = len(node_sets)
        node_sets.append(node_sets[u] | node_sets[v])
        node_time.append(t)
        parent_edge[u] = max(1e-3, t - node_time[u])
        parent_edge[v] = max(1e-3, t - node_time[v])
        children[nid] = (u, v)
        active = [x for idx, x in enumerate(active) if idx not in (int(i), int(j))]
        active.append(nid)
    return node_sets, parent_edge, active[0], children


def _merge_subtrees(sub_a, sub_b, edge_a, edge_b):
    """Merge two subtrees (node_sets, parent_edge, root, children) under a new root.
    Leaves of sub_b are shifted by len_leaves(sub_a).
    """
    ns_a, pe_a, root_a, ch_a = sub_a
    ns_b, pe_b, root_b, ch_b = sub_b
    n_a = len(ns_a[root_a])
    offset = len(ns_a)

    node_sets = [set(s) for s in ns_a]
    parent_edge = dict(pe_a)
    children = dict(ch_a)

    for s in ns_b:
        node_sets.append({c + n_a for c in s})
    for nid, w in pe_b.items():
        parent_edge[nid + offset] = w
    for nid, (l, r) in ch_b.items():
        children[nid + offset] = (l + offset, r + offset)

    new_root = len(node_sets)
    node_sets.append(node_sets[root_a] | node_sets[root_b + offset])
    parent_edge[root_a] = edge_a
    parent_edge[root_b + offset] = edge_b
    children[new_root] = (root_a, root_b + offset)
    return node_sets, parent_edge, new_root, children


def _build_unbalanced(n, rng):
    """Build a highly unbalanced (skewed pectinate) rooted binary tree over 0..n-1."""
    node_sets = [{i} for i in range(n)]
    parent_edge = {}
    children = {}

    def rec(leaves):
        if len(leaves) == 1:
            return leaves[0]
        k = int(rng.choice([1, 1, 2, max(1, min(3, len(leaves) // 5))]))
        k = max(1, min(len(leaves) - 1, k))
        left_id = rec(leaves[:k])
        right_id = rec(leaves[k:])
        nid = len(node_sets)
        node_sets.append(node_sets[left_id] | node_sets[right_id])
        children[nid] = (left_id, right_id)
        parent_edge[left_id] = float(rng.uniform(0.35, 1.0))
        parent_edge[right_id] = float(rng.uniform(0.35, 1.0))
        return nid

    root = rec(list(range(n)))
    return node_sets, parent_edge, root, children


def build_tree(n, topology, rng):
    """Build a rooted binary tree over leaf indices 0..n-1.
    Returns dict with:
      - node_sets: list of sets of 0-based leaf indices
      - parent_edge: dict node_id -> branch weight
      - root: root node_id
      - children: dict internal_node_id -> (left, right)
      - rare_clade: set of 0-based leaf indices (if topology == 'rare_subclone') else None
    """
    rare_clade = None
    if topology == "coalescent":
        ns, pe, root, ch = _build_coalescent(n, rng)
    elif topology == "outgroup":
        n_out = max(4, min(n // 4, int(round(n * float(rng.uniform(0.10, 0.16))))))
        sub_out = _build_coalescent(n_out, rng)
        sub_main = _build_coalescent(n - n_out, rng)
        ns, pe, root, ch = _merge_subtrees(sub_out, sub_main, 1.4, 1.4)
    elif topology == "rare_subclone":
        n_rare = int(rng.choice([5, 6]))
        sub_rare = _build_coalescent(n_rare, rng)
        # Attach rare subclone inside one of two main subtrees or near base
        n_rem = n - n_rare
        n_s1 = max(6, n_rem // 2)
        n_s2 = n_rem - n_s1
        sub_s1 = _build_coalescent(n_s1, rng)
        sub_s2 = _build_coalescent(n_s2, rng)
        merged_rare = _merge_subtrees(sub_rare, sub_s1, 1.1, 0.8)
        ns, pe, root, ch = _merge_subtrees(merged_rare, sub_s2, 0.9, 1.0)
        rare_clade = set(range(n_rare))
    elif topology == "unbalanced":
        # Two highly unbalanced pectinate subtrees merged at root (or single deep ladder when no doublets)
        n_l = max(8, int(round(n * 0.35)))
        n_r = n - n_l
        sub_l = _build_unbalanced(n_l, rng)
        sub_r = _build_unbalanced(n_r, rng)
        ns, pe, root, ch = _merge_subtrees(sub_l, sub_r, 0.9, 0.9)
    else:
        raise ValueError(f"Unknown topology: {topology}")

    return {
        "node_sets": ns,
        "parent_edge": pe,
        "root": root,
        "children": ch,
        "rare_clade": rare_clade,
    }


def tree_to_newick(tree_info, leaf_names):
    """Serialize rooted binary tree to Newick string ending with ';'."""
    ch = tree_info["children"]
    ns = tree_info["node_sets"]

    def rec(nid):
        if nid not in ch:
            leaf_idx = next(iter(ns[nid]))
            return str(leaf_names[leaf_idx])
        l, r = ch[nid]
        return f"({rec(l)},{rec(r)})"

    return rec(tree_info["root"]) + ";"


def _sample_doublet_surviving_fraction(k_alt0, delta_d, rng):
    """Exact 4-chromosome independent dropout model from CONTRACT.md §4.2."""
    p_drop = min(0.45, 0.5 * float(delta_d))
    p_surv = 1.0 - p_drop
    k_ref0 = 4 - k_alt0
    # Compute exact conditional PMF over (a_s, r_s) != (0, 0)
    states = []
    probs = []
    for a_s in range(k_alt0 + 1):
        pa = math.comb(k_alt0, a_s) * (p_surv ** a_s) * (p_drop ** (k_alt0 - a_s))
        for r_s in range(k_ref0 + 1):
            if a_s == 0 and r_s == 0:
                continue
            pr = math.comb(k_ref0, r_s) * (p_surv ** r_s) * (p_drop ** (k_ref0 - r_s))
            states.append((a_s, r_s))
            probs.append(pa * pr)
    probs = np.asarray(probs, dtype=np.float64)
    probs /= probs.sum()
    idx = int(rng.choice(len(states), p=probs))
    a_s, r_s = states[idx]
    return a_s / float(a_s + r_s)


def _sample_read_entry(N, err, q, rng):
    if N <= 0:
        return 0, 0
    theta = float(np.clip(err + (1.0 - 2.0 * err) * q, 1e-9, 1.0 - 1e-9))
    alt = int(rng.binomial(int(N), theta))
    return int(N) - alt, alt


def generate_direct_prob_matrix(spec, seed):
    """Generate a direct probability matrix (m, n) for Deliverable 1 benchmarks.
    No guarantee that every proper internal clade carries a marker (§4.2).
    """
    rng = np.random.default_rng(seed)
    n = spec["n"]
    m = spec["m"]
    topo = spec["topology"]
    ado = spec["ado"]
    fp = spec["fp"]
    miss = spec["miss"]
    named_header = spec.get("named_header", True)

    tinfo = build_tree(n, topo, rng)
    ns = tinfo["node_sets"]
    pe = tinfo["parent_edge"]
    root = tinfo["root"]

    internal_edges = [nid for nid in range(len(ns)) if nid != root and len(ns[nid]) > 1]
    leaf_edges = [nid for nid in range(len(ns)) if nid != root and len(ns[nid]) == 1]

    # Sample sites mostly on internal clades (94%) plus some leaf sites (6%), NO guarantee all clades covered
    w_int = np.array([max(0.05, pe[nid]) ** 0.25 for nid in internal_edges], dtype=np.float64)
    w_int /= w_int.sum()
    w_lf = np.array([max(0.05, pe[nid]) ** 0.25 for nid in leaf_edges], dtype=np.float64)
    w_lf /= w_lf.sum()

    n_int = int(round(0.94 * m))
    n_lf = m - n_int
    chosen = list(rng.choice(internal_edges, size=n_int, p=w_int)) + list(
        rng.choice(leaf_edges, size=n_lf, p=w_lf)
    )
    rng.shuffle(chosen)

    G = np.zeros((m, n), dtype=np.int8)
    for s, nid in enumerate(chosen):
        for c in ns[nid]:
            G[s, c] = 1

    # Permute column order
    perm = rng.permutation(n)
    inv_perm = np.empty(n, dtype=int)
    inv_perm[perm] = np.arange(n)
    G = G[:, perm]

    if named_header:
        cell_names = [f"cell_{i + 1}" for i in range(n)]
    else:
        cell_names = [str(i + 1) for i in range(n)]

    # Leaf name for original leaf index c is cell_names[inv_perm[c]]
    orig_leaf_names = [cell_names[inv_perm[c]] for c in range(n)]
    true_nwk = tree_to_newick(tinfo, orig_leaf_names)
    true_proper_clades = {
        frozenset(orig_leaf_names[c] for c in ns[nid])
        for nid in internal_edges
    }

    # Generate noisy P(G=0) matrix with missing (0.5), ADO, FP, and heterogeneous cell/site uncertainty
    cell_ado = np.clip(rng.normal(ado, 0.04, size=n), 0.05, 0.45)
    site_fp = np.clip(rng.normal(fp, 0.01, size=m), 0.005, 0.10)

    probs = np.empty((m, n), dtype=np.float64)
    u_miss = rng.random((m, n))
    u_err = rng.random((m, n))

    # Calibrated probabilities
    p_tp = rng.uniform(0.015, 0.095, size=(m, n))
    p_fn = rng.uniform(0.79, 0.945, size=(m, n))
    p_tn = rng.uniform(0.88, 0.985, size=(m, n))
    p_fp = rng.uniform(0.025, 0.135, size=(m, n))

    is_mut = G == 1
    is_fn = is_mut & (u_err < cell_ado[None, :])
    is_fp = (~is_mut) & (u_err < site_fp[:, None])

    probs = np.where(is_mut, np.where(is_fn, p_fn, p_tp), np.where(is_fp, p_fp, p_tn))
    probs = np.where(u_miss < miss, 0.5, probs)
    probs = np.clip(probs, 1e-5, 1.0 - 1e-5)

    return {
        "name": spec["name"],
        "probs": probs,
        "cell_names": cell_names,
        "named_header": named_header,
        "true_newick": true_nwk,
        "true_proper_clades": true_proper_clades,
        "true_G": G,
    }


def generate_read_cohort(spec, seed):
    """Generate a single-cell read-count cohort strictly matching CONTRACT.md §2 & §4.2."""
    rng = np.random.default_rng(seed)
    n_tot = spec["n"]
    m = spec["m"]
    topo = spec["topology"]
    dbl_frac = spec.get("dbl_frac", 0.0)
    n_dbl = int(round(n_tot * dbl_frac)) if dbl_frac > 0 else 0
    n_sing = n_tot - n_dbl
    n_art = spec.get("n_art", 0)
    n_hotspot = spec.get("n_hotspot", 0)

    tinfo = build_tree(n_sing, topo, rng)
    ns = tinfo["node_sets"]
    pe = tinfo["parent_edge"]
    root = tinfo["root"]
    rare_clade = tinfo["rare_clade"]

    internal_edges = [nid for nid in range(len(ns)) if nid != root and len(ns[nid]) > 1]
    assert m - n_art >= len(internal_edges), (
        f"Need m - n_art >= n_sing - 2 ({m - n_art} < {len(internal_edges)})"
    )

    # 1) Assign somatic mutations: guarantee >= 1 per proper internal clade (§4.2)
    m_som = m - n_art
    G_sing = np.zeros((m, n_sing), dtype=np.int8)
    site_clade_nid = []

    idx = 0
    for nid in internal_edges:
        for c in ns[nid]:
            G_sing[idx, c] = 1
        site_clade_nid.append(nid)
        idx += 1

    # Give rare subclone extra support if present so it is clearly clonal
    if rare_clade is not None:
        rare_nid = None
        for nid in internal_edges:
            if ns[nid] == rare_clade:
                rare_nid = nid
                break
        if rare_nid is not None:
            n_rare_extra = min(6, m_som - idx)
            for _ in range(n_rare_extra):
                for c in rare_clade:
                    G_sing[idx, c] = 1
                site_clade_nid.append(rare_nid)
                idx += 1

    # Distribute remaining somatic mutations across proper internal clades with clonal weights
    # (so major clades carry multiple co-clade markers, matching real somatic phylogenies)
    rem = m_som - idx
    if rem > 0:
        w = np.array(
            [(max(0.05, pe[nid]) ** 0.50) * (len(ns[nid]) ** 0.32) for nid in internal_edges],
            dtype=np.float64,
        )
        w /= w.sum()
        extra = rng.choice(internal_edges, size=rem, p=w)
        for nid in extra:
            for c in ns[int(nid)]:
                G_sing[idx, c] = 1
            site_clade_nid.append(int(nid))
            idx += 1

    # Remaining n_art rows are all-zero pure wild-type artifact sites
    art_mask_orig = np.zeros(m, dtype=bool)
    if n_art > 0:
        art_mask_orig[m_som:] = True

    # 2) Pick doublet parent pairs from diverged clades
    doublet_parents_orig = []  # list of (p1, p2) in 0..n_sing-1
    G_dbl = np.zeros((m, n_dbl), dtype=np.int8)
    if n_dbl > 0:
        # Require substantial divergence so doublet union is truly distinguishable from singlets
        min_diff = max(8, int(0.10 * m_som))
        # Also ensure neither parent's rare_clade is collapsed into doublets
        used_pairs = set()
        attempts = 0
        while len(doublet_parents_orig) < n_dbl and attempts < 20000:
            attempts += 1
            p1, p2 = int(rng.integers(0, n_sing)), int(rng.integers(0, n_sing))
            if p1 == p2:
                continue
            pair = (min(p1, p2), max(p1, p2))
            if pair in used_pairs:
                continue
            g1 = G_sing[:m_som, p1]
            g2 = G_sing[:m_som, p2]
            only1 = int(np.sum((g1 == 1) & (g2 == 0)))
            only2 = int(np.sum((g1 == 0) & (g2 == 1)))
            if only1 >= max(4, min_diff // 2) and only2 >= max(4, min_diff // 2) and (only1 + only2) >= min_diff:
                used_pairs.add(pair)
                d_idx = len(doublet_parents_orig)
                doublet_parents_orig.append((p1, p2))
                G_dbl[:, d_idx] = np.maximum(G_sing[:, p1], G_sing[:, p2])
        assert len(doublet_parents_orig) == n_dbl, (
            f"Could not sample {n_dbl} diverged doublet pairs (got {len(doublet_parents_orig)})"
        )

    G_full_orig = np.concatenate([G_sing, G_dbl], axis=1) if n_dbl > 0 else G_sing.copy()

    # 3) Cell-level parameters: ADO delta_c, WGA concentration rho_c, depth mean, missing prob
    ado_mode = spec.get("ado_mode", "mild")
    if ado_mode == "mild":
        delta = rng.uniform(0.05, 0.22, size=n_tot)
    elif ado_mode == "moderate":
        delta = rng.uniform(0.08, 0.34, size=n_tot)
    elif ado_mode == "bimodal_ffpe":
        delta = np.empty(n_tot, dtype=np.float64)
        n_deg = int(round(0.28 * n_tot))
        deg_idx = set(rng.choice(n_tot, size=n_deg, replace=False).tolist())
        for c in range(n_tot):
            delta[c] = rng.uniform(0.55, 0.80) if c in deg_idx else rng.uniform(0.04, 0.16)
    elif ado_mode == "clade_correlated":
        # Pick one major clade (25-45% of singlets) with elevated ADO & lower depth
        target_clade = None
        for nid in internal_edges:
            sz = len(ns[nid])
            if 0.25 * n_sing <= sz <= 0.45 * n_sing:
                target_clade = ns[nid]
                break
        if target_clade is None:
            # fallback: root's smaller child
            l_ch, r_ch = tinfo["children"][root]
            target_clade = ns[l_ch] if len(ns[l_ch]) <= len(ns[r_ch]) else ns[r_ch]
        delta = rng.uniform(0.05, 0.18, size=n_tot)
        for c in target_clade:
            delta[c] = rng.uniform(0.45, 0.72)
        for d_i in range(n_dbl):
            delta[n_sing + d_i] = rng.uniform(0.10, 0.38)
    else:
        delta = rng.uniform(0.06, 0.28, size=n_tot)

    # WGA overdispersion rho_c
    wga_mode = spec.get("wga_mode", "normal")
    if wga_mode == "mda":
        rho = rng.uniform(1.0, 4.5, size=n_tot)
    elif wga_mode == "mixed_mda":
        rho = np.where(rng.random(n_tot) < 0.5, rng.uniform(1.0, 4.5, size=n_tot), rng.uniform(10.0, 35.0, size=n_tot))
    else:
        rho = rng.uniform(18.0, 55.0, size=n_tot)

    # Subclonal copy-number allelic skew (mu ~ 0.20-0.28 in a tumor subclone)
    cn_skew_cells = set()
    cn_mu = 0.5
    if spec.get("cn_skew", False):
        cn_mu = float(rng.uniform(0.21, 0.28))
        cand_clades = [ns[nid] for nid in internal_edges if 0.18 * n_sing <= len(ns[nid]) <= 0.42 * n_sing]
        if cand_clades:
            cn_skew_cells = set(cand_clades[int(rng.integers(0, len(cand_clades)))])
        else:
            l_ch, r_ch = tinfo["children"][root]
            cn_skew_cells = set(ns[l_ch] if len(ns[l_ch]) <= len(ns[r_ch]) else ns[r_ch])

    # Site error rates
    eps = rng.uniform(0.004, 0.016, size=m)
    if n_hotspot > 0:
        hs_rows = rng.choice(m_som, size=min(n_hotspot, m_som), replace=False)
        eps[hs_rows] = rng.uniform(0.08, 0.15, size=len(hs_rows))
    if n_art > 0:
        eps[m_som:] = rng.uniform(0.16, 0.25, size=n_art)

    # Depth distribution (depth-matched between singlets and doublets!)
    depth_mode = spec.get("depth_mode", "standard")
    if depth_mode == "sparse":
        # 36-42% missing zero-read entries
        zero_prob = np.full(n_tot, float(rng.uniform(0.35, 0.39)))
        cell_mu_depth = rng.uniform(7.5, 13.5, size=n_tot)
    elif depth_mode == "sparse_ffpe":
        # Moderate missingness combined with bimodal FFPE ADO
        zero_prob = np.full(n_tot, float(rng.uniform(0.22, 0.26)))
        cell_mu_depth = rng.uniform(11.0, 18.0, size=n_tot)
    elif depth_mode == "deep_mda":
        zero_prob = rng.uniform(0.04, 0.10, size=n_tot)
        cell_mu_depth = rng.uniform(26.0, 52.0, size=n_tot)
    elif depth_mode == "clade_asym":
        zero_prob = rng.uniform(0.06, 0.12, size=n_tot)
        cell_mu_depth = rng.uniform(18.0, 32.0, size=n_tot)
        if ado_mode == "clade_correlated":
            for c in target_clade:
                zero_prob[c] = float(rng.uniform(0.18, 0.26))
                cell_mu_depth[c] = float(rng.uniform(9.0, 15.0))
    else:
        zero_prob = rng.uniform(0.05, 0.14, size=n_tot)
        cell_mu_depth = rng.uniform(14.0, 30.0, size=n_tot)

    # Ensure doublets share exact same depth distribution as singlets
    if n_dbl > 0:
        donor_idx = rng.integers(0, n_sing, size=n_dbl)
        zero_prob[n_sing:] = zero_prob[donor_idx]
        cell_mu_depth[n_sing:] = cell_mu_depth[donor_idx]

    # Sample read counts strictly per CONTRACT.md §4.2
    site_scale = rng.lognormal(mean=0.0, sigma=0.22, size=m)
    ref_counts = np.zeros((m, n_tot), dtype=np.int32)
    alt_counts = np.zeros((m, n_tot), dtype=np.int32)

    # Vectorized depth draw
    lam_mat = np.clip(site_scale[:, None] * cell_mu_depth[None, :], 0.5, 250.0)
    depths = rng.poisson(lam_mat).astype(np.int32)
    drop_zero = rng.random((m, n_tot)) < zero_prob[None, :]
    depths[drop_zero] = 0

    # Singlets
    for c in range(n_sing):
        dc = delta[c]
        rc = rho[c]
        mu_c = cn_mu if c in cn_skew_cells else 0.5
        for s in range(m):
            N = int(depths[s, c])
            if N <= 0:
                continue
            if G_full_orig[s, c] == 0:
                q = 0.0
            else:
                u = rng.random()
                if u < 0.5 * dc:
                    q = 0.0
                elif u < dc:
                    q = 1.0
                else:
                    q = float(rng.beta(rc * mu_c, rc * (1.0 - mu_c)))
            ref_counts[s, c], alt_counts[s, c] = _sample_read_entry(N, eps[s], q, rng)

    # Doublets (exact 4-chromosome dropout model from §4.2)
    for d_i, (p1, p2) in enumerate(doublet_parents_orig):
        c = n_sing + d_i
        dd = delta[c]
        rd = rho[c]
        for s in range(m):
            N = int(depths[s, c])
            if N <= 0:
                continue
            k_alt0 = int(G_sing[s, p1]) + int(G_sing[s, p2])
            if k_alt0 == 0:
                q = 0.0
            else:
                f_surv = _sample_doublet_surviving_fraction(k_alt0, dd, rng)
                if f_surv <= 0.0:
                    q = 0.0
                elif f_surv >= 1.0:
                    q = 1.0
                else:
                    q = float(rng.beta(rd * f_surv, rd * (1.0 - f_surv)))
            ref_counts[s, c], alt_counts[s, c] = _sample_read_entry(N, eps[s], q, rng)

    # 4) Arbitrarily permute site and cell order
    site_perm = rng.permutation(m)
    cell_perm = rng.permutation(n_tot)
    inv_cell_perm = np.empty(n_tot, dtype=int)
    inv_cell_perm[cell_perm] = np.arange(n_tot)

    ref_counts = ref_counts[site_perm][:, cell_perm]
    alt_counts = alt_counts[site_perm][:, cell_perm]
    G_true = G_full_orig[site_perm][:, cell_perm]
    art_mask = art_mask_orig[site_perm]

    prefix_c = spec.get("cell_prefix", "c")
    prefix_s = spec.get("site_prefix", "s")
    cell_names = [f"{prefix_c}{i + 1}" for i in range(n_tot)]
    site_names = [f"{prefix_s}{i + 1}" for i in range(m)]

    sing_orig_names = [cell_names[inv_cell_perm[c]] for c in range(n_sing)]
    true_nwk = tree_to_newick(tinfo, sing_orig_names)
    true_proper_clades = {
        frozenset(sing_orig_names[c] for c in ns[nid])
        for nid in internal_edges
    }
    true_singlet_names = set(sing_orig_names)
    true_doublet_names = {cell_names[inv_cell_perm[n_sing + i]] for i in range(n_dbl)}
    true_doublet_parents = {
        cell_names[inv_cell_perm[n_sing + i]]: (sing_orig_names[p1], sing_orig_names[p2])
        for i, (p1, p2) in enumerate(doublet_parents_orig)
    }

    return {
        "name": spec["name"],
        "family": spec["family"],
        "ref_counts": ref_counts,
        "alt_counts": alt_counts,
        "cell_names": cell_names,
        "site_names": site_names,
        "true_G": G_true,
        "true_newick": true_nwk,
        "true_proper_clades": true_proper_clades,
        "true_singlet_names": true_singlet_names,
        "true_doublet_names": true_doublet_names,
        "true_doublet_parents": true_doublet_parents,
        "artifact_rows": np.where(art_mask)[0].tolist(),
        "has_doublets": n_dbl > 0,
    }


def generate_boundary_cohort():
    """Exact 8-cell, 2-clade numerical stability cohort required by CONTRACT.md §6.1."""
    # 8 cells in two 4-cell clades: A={0,1,2,3}, B={4,5,6,7}
    # Balanced binary tree: (((0,1),(2,3)),((4,5),(6,7)))
    # Proper internal clades: {0,1,2,3}, {4,5,6,7}, {0,1}, {2,3}, {4,5}, {6,7}
    rng = np.random.default_rng(20260601)
    n = 8
    clades = [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [0, 1],
        [2, 3],
        [4, 5],
        [6, 7],
    ]
    rows_ref = []
    rows_alt = []
    site_names = []

    # 3 clean markers per proper internal clade (18 sites)
    s_idx = 1
    for cl in clades:
        cl_set = set(cl)
        for _ in range(3):
            r_row = np.zeros(n, dtype=np.int32)
            a_row = np.zeros(n, dtype=np.int32)
            for c in range(n):
                if c in cl_set:
                    r_row[c] = int(rng.integers(12, 22))
                    a_row[c] = int(rng.integers(12, 22))
                else:
                    r_row[c] = int(rng.integers(24, 40))
                    a_row[c] = 0
            rows_ref.append(r_row)
            rows_alt.append(a_row)
            site_names.append(f"s_clade_{s_idx}")
            s_idx += 1

    # Required extreme balanced site: 1200 ref / 1200 alt in clade A; 2000 ref / 10 alt in clade B
    rows_ref.append(np.array([1200, 1200, 1200, 1200, 2000, 2000, 2000, 2000], dtype=np.int32))
    rows_alt.append(np.array([1200, 1200, 1200, 1200, 10, 10, 10, 10], dtype=np.int32))
    site_names.append("s_extreme_balanced")
    bal_row_orig = len(site_names) - 1

    # Required completely uncovered site: 0 ref / 0 alt everywhere
    rows_ref.append(np.zeros(n, dtype=np.int32))
    rows_alt.append(np.zeros(n, dtype=np.int32))
    site_names.append("s_uncovered")
    zero_row_orig = len(site_names) - 1

    # Pure reference up to 1500
    rows_ref.append(np.full(n, 1500, dtype=np.int32))
    rows_alt.append(np.zeros(n, dtype=np.int32))
    site_names.append("s_pure_ref")

    # Pure alternate up to 1500 on clade B, pure ref on clade A
    rows_ref.append(np.array([1500, 1500, 1500, 1500, 0, 0, 0, 0], dtype=np.int32))
    rows_alt.append(np.array([0, 0, 0, 0, 1500, 1500, 1500, 1500], dtype=np.int32))
    site_names.append("s_pure_alt")

    ref_mat = np.stack(rows_ref, axis=0)
    alt_mat = np.stack(rows_alt, axis=0)

    # Permute columns so order is non-trivial
    perm = rng.permutation(n)
    inv_perm = np.empty(n, dtype=int)
    inv_perm[perm] = np.arange(n)
    ref_mat = ref_mat[:, perm]
    alt_mat = alt_mat[:, perm]
    cell_names = [f"bcell_{i + 1}" for i in range(n)]

    bal_clade_cells = [cell_names[inv_perm[c]] for c in [0, 1, 2, 3]]
    other_clade_cells = [cell_names[inv_perm[c]] for c in [4, 5, 6, 7]]

    return {
        "ref_counts": ref_mat,
        "alt_counts": alt_mat,
        "cell_names": cell_names,
        "site_names": site_names,
        "bal_site_idx": bal_row_orig,
        "zero_site_idx": zero_row_orig,
        "bal_clade_cells": bal_clade_cells,
        "other_clade_cells": other_clade_cells,
    }


DIRECT_BENCHMARK_SPECS = [
    {"name": "D01_coalescent_60x140", "n": 60, "m": 140, "topology": "coalescent", "ado": 0.152, "fp": 0.048, "miss": 0.13, "named_header": True},
    {"name": "D02_outgroup_90x210", "n": 90, "m": 210, "topology": "outgroup", "ado": 0.160, "fp": 0.049, "miss": 0.15, "named_header": False},
    {"name": "D03_unbalanced_120x270", "n": 120, "m": 270, "topology": "unbalanced", "ado": 0.152, "fp": 0.048, "miss": 0.14, "named_header": True},
    {"name": "D04_rare_subclone_150x340", "n": 150, "m": 340, "topology": "rare_subclone", "ado": 0.160, "fp": 0.049, "miss": 0.15, "named_header": True},
    {"name": "D05_coalescent_180x400", "n": 180, "m": 400, "topology": "coalescent", "ado": 0.164, "fp": 0.050, "miss": 0.16, "named_header": False},
    {"name": "D06_unbalanced_200x450", "n": 200, "m": 450, "topology": "unbalanced", "ado": 0.158, "fp": 0.049, "miss": 0.15, "named_header": True},
    {"name": "D07_outgroup_240x530", "n": 240, "m": 530, "topology": "outgroup", "ado": 0.162, "fp": 0.049, "miss": 0.16, "named_header": True},
    {"name": "D08_coalescent_290x620", "n": 290, "m": 620, "topology": "coalescent", "ado": 0.164, "fp": 0.050, "miss": 0.16, "named_header": True},
    {"name": "D09_rare_subclone_340x710", "n": 340, "m": 710, "topology": "rare_subclone", "ado": 0.162, "fp": 0.049, "miss": 0.16, "named_header": False},
    {"name": "D10_max_scale_400x820", "n": 400, "m": 820, "topology": "coalescent", "ado": 0.160, "fp": 0.049, "miss": 0.15, "named_header": True},
]


ATLAS_COHORT_SPECS = [
    # Family F5: Clean, topology diversity, and single-cell noise/artifact/skew regimes (9 cohorts)
    {"name": "C01_clean_coalescent", "family": "F5_atlas_noise_and_topologies", "n": 64, "m": 180, "topology": "coalescent", "ado_mode": "mild", "wga_mode": "normal", "depth_mode": "standard", "dbl_frac": 0.0, "n_art": 0, "n_hotspot": 0, "cn_skew": False},
    {"name": "C02_clean_outgroup", "family": "F5_atlas_noise_and_topologies", "n": 80, "m": 220, "topology": "outgroup", "ado_mode": "mild", "wga_mode": "normal", "depth_mode": "standard", "dbl_frac": 0.0, "n_art": 0, "n_hotspot": 0, "cn_skew": False},
    {"name": "C03_rare_subclone_zero_dbl", "family": "F5_atlas_noise_and_topologies", "n": 90, "m": 250, "topology": "rare_subclone", "ado_mode": "moderate", "wga_mode": "normal", "depth_mode": "standard", "dbl_frac": 0.0, "n_art": 0, "n_hotspot": 0, "cn_skew": False},
    {"name": "C04_unbalanced_cn_skew", "family": "F5_atlas_noise_and_topologies", "n": 84, "m": 240, "topology": "unbalanced", "ado_mode": "moderate", "wga_mode": "normal", "depth_mode": "standard", "dbl_frac": 0.0, "n_art": 0, "n_hotspot": 0, "cn_skew": True},
    {"name": "C05_bimodal_ffpe_ado", "family": "F5_atlas_noise_and_topologies", "n": 96, "m": 310, "topology": "coalescent", "ado_mode": "bimodal_ffpe", "wga_mode": "normal", "depth_mode": "standard", "dbl_frac": 0.0, "n_art": 0, "n_hotspot": 0, "cn_skew": False},
    {"name": "C06_clade_corr_ado_depth", "family": "F5_atlas_noise_and_topologies", "n": 100, "m": 330, "topology": "outgroup", "ado_mode": "clade_correlated", "wga_mode": "normal", "depth_mode": "clade_asym", "dbl_frac": 0.0, "n_art": 0, "n_hotspot": 0, "cn_skew": False},
    {"name": "C07_mda_overdispersion", "family": "F5_atlas_noise_and_topologies", "n": 100, "m": 280, "topology": "coalescent", "ado_mode": "moderate", "wga_mode": "mda", "depth_mode": "deep_mda", "dbl_frac": 0.0, "n_art": 0, "n_hotspot": 0, "cn_skew": False},
    {"name": "C08_hotspots_and_wt_artifacts", "family": "F5_atlas_noise_and_topologies", "n": 104, "m": 310, "topology": "coalescent", "ado_mode": "moderate", "wga_mode": "normal", "depth_mode": "standard", "dbl_frac": 0.0, "n_art": 26, "n_hotspot": 32, "cn_skew": False},
    {"name": "C09_sparse_high_missing", "family": "F5_atlas_noise_and_topologies", "n": 104, "m": 370, "topology": "coalescent", "ado_mode": "mild", "wga_mode": "normal", "depth_mode": "sparse", "dbl_frac": 0.0, "n_art": 0, "n_hotspot": 12, "cn_skew": False},

    # Family F6: Depth-matched doublets, multi-mechanism stress, and large scale up to 280x620 (9 cohorts)
    {"name": "C10_doublets_clean_10pct", "family": "F6_atlas_doublets_and_scale", "n": 100, "m": 280, "topology": "coalescent", "ado_mode": "mild", "wga_mode": "normal", "depth_mode": "standard", "dbl_frac": 0.10, "n_art": 0, "n_hotspot": 0, "cn_skew": False},
    {"name": "C11_doublets_high_15pct", "family": "F6_atlas_doublets_and_scale", "n": 120, "m": 340, "topology": "coalescent", "ado_mode": "moderate", "wga_mode": "normal", "depth_mode": "standard", "dbl_frac": 0.15, "n_art": 0, "n_hotspot": 0, "cn_skew": False},
    {"name": "C12_doublets_plus_rare_subclone", "family": "F6_atlas_doublets_and_scale", "n": 120, "m": 340, "topology": "rare_subclone", "ado_mode": "moderate", "wga_mode": "normal", "depth_mode": "standard", "dbl_frac": 0.10, "n_art": 0, "n_hotspot": 12, "cn_skew": False},
    {"name": "C13_doublets_plus_unbalanced", "family": "F6_atlas_doublets_and_scale", "n": 120, "m": 360, "topology": "unbalanced", "ado_mode": "moderate", "wga_mode": "normal", "depth_mode": "standard", "dbl_frac": 0.12, "n_art": 14, "n_hotspot": 16, "cn_skew": False},
    {"name": "C14_doublets_plus_artifacts", "family": "F6_atlas_doublets_and_scale", "n": 140, "m": 390, "topology": "outgroup", "ado_mode": "moderate", "wga_mode": "normal", "depth_mode": "standard", "dbl_frac": 0.12, "n_art": 30, "n_hotspot": 32, "cn_skew": False},
    {"name": "C15_doublets_plus_mda_cnskew", "family": "F6_atlas_doublets_and_scale", "n": 150, "m": 410, "topology": "coalescent", "ado_mode": "moderate", "wga_mode": "mixed_mda", "depth_mode": "deep_mda", "dbl_frac": 0.12, "n_art": 16, "n_hotspot": 18, "cn_skew": True},
    {"name": "C16_doublets_plus_ffpe_sparse", "family": "F6_atlas_doublets_and_scale", "n": 150, "m": 450, "topology": "coalescent", "ado_mode": "bimodal_ffpe", "wga_mode": "normal", "depth_mode": "sparse_ffpe", "dbl_frac": 0.10, "n_art": 16, "n_hotspot": 16, "cn_skew": False},
    {"name": "C17_large_outgroup_stress", "family": "F6_atlas_doublets_and_scale", "n": 220, "m": 520, "topology": "outgroup", "ado_mode": "moderate", "wga_mode": "mixed_mda", "depth_mode": "standard", "dbl_frac": 0.12, "n_art": 24, "n_hotspot": 24, "cn_skew": True},
    {"name": "C18_max_scale_280x620", "family": "F6_atlas_doublets_and_scale", "n": 280, "m": 620, "topology": "rare_subclone", "ado_mode": "moderate", "wga_mode": "mixed_mda", "depth_mode": "standard", "dbl_frac": 0.13, "n_art": 26, "n_hotspot": 28, "cn_skew": True, "cell_prefix": "bc_", "site_prefix": "snv_"},
]
