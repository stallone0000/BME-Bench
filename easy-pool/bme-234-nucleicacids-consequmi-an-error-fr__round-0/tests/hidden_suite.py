"""Independent hidden workload generator for nanopore read-depth audit verification."""
import numpy as np


# Ten distinct acquisition regimes over the ten human nanopore tiles in tiles.npz.
# Tuple: (regime_name, tile_id, strand_mode, major_width, depth_mode, N, H, k)
NANOPORE_REGIMES = [
    ("R00_ins_heavy_balanced_geo",   0,  "balanced",  220, "geo",    256, 8, 36),
    ("R01_lowvar_fwd_skew_linear",   1,  "fwd_skew",  320, "linear", 256, 6, 38),
    ("R02_deep_rev_skew_low",        2,  "rev_skew",  300, "low",    256, 6, 40),
    ("R03_modvar_balanced_high",     3,  "balanced",  340, "high",   256, 7, 38),
    ("R04_highvar_natural_low",      5,  "all",       280, "low",    256, 5, 42),
    ("R05_highvar_fwd_skew_linear",  6,  "all",       300, "linear", 256, 5, 44),
    ("R06_indel_natural_geo",        7,  "all",       260, "geo",    256, 5, 40),
    ("R07_deepest_rev_heavy_high",   13, "rev_heavy", 360, "high",   256, 7, 40),
    ("R08_ins_rich_balanced_geo",    14, "balanced",  320, "geo",    256, 6, 40),
    ("R09_mixed_extreme_skew_lin",   15, "extreme",   300, "linear", 256, 8, 36),
]


def _make_readonly(obs, pos, paths, depths):
    obs = np.ascontiguousarray(obs, dtype=np.int8)
    pos = np.ascontiguousarray(pos, dtype=np.int32)
    paths = np.ascontiguousarray(paths, dtype=np.int64)
    depths = np.ascontiguousarray(depths, dtype=np.int64)
    obs.setflags(write=False)
    pos.setflags(write=False)
    paths.setflags(write=False)
    depths.setflags(write=False)
    return obs, pos, paths, depths


def _strict_depths(candidates, h, r):
    vals = sorted({int(v) for v in candidates if 1 <= int(v) < r})
    cur = 1
    while len(vals) < h and cur < r:
        if cur not in vals:
            vals.append(cur)
        cur += 1
    vals = sorted(vals[:h])
    assert len(vals) == h and vals[0] >= 1 and vals[-1] < r
    return np.array(vals, dtype=np.int64)


def build_strand_and_tie_cases():
    """Family 2: Strand-aware support formula, tie-break order (*ACGT), and minor insertions."""
    cases = []
    rng = np.random.default_rng(71001)

    # Case 2.1: Strand-balanced beats higher single-strand count:
    # Col 0 (major 0): 3F+3R C (support=15) vs 7F+0R A (support=14) => C wins!
    # Col 1 (major 1): 2F+2R A (support=10) vs 5F+0R * (support=10) => tie => * wins (* before A)!
    # Col 2 (major 2): 2F+2R G (support=10) vs 5F+0R T (support=10) => tie => G wins (G before T)!
    # Col 3 (major 3): 1F+1R T (support=5) vs 2F+0R C (support=4) => T wins!
    # Total reads: 13 (7 fwd-only-group? Wait: each read has a single consistent strand!)
    # Let's construct 13 reads: 10 forward (indices 0..9), 3 reverse (indices 10..12).
    # Col 0: fwd 0..6 = A(4), fwd 7..9 = C(5), rev 10..12 = C(1) -> A:(f=7,r=0,s=14), C:(f=3,r=3,s=15) -> C
    # Col 1: fwd 0..4 = del(9), fwd 5..6 = A(4), fwd 7..9 = G(6), rev 10..11 = A(0), rev 12 = T(3)
    #        -> *:(f=5,r=0,s=10), A:(f=2,r=2,s=10), G:(f=3,r=0,s=6), T:(f=0,r=1,s=2) -> tie * vs A => * wins!
    # Col 2: fwd 0..4 = T(7), fwd 5..6 = G(6), fwd 7..9 = C(5), rev 10..11 = G(2), rev 12 = C(1)
    #        -> T:(f=5,r=0,s=10), G:(f=2,r=2,s=10), C:(f=3,r=1,s=9) -> tie G vs T => G wins!
    # Col 3: fwd 0..1 = C(5), fwd 2 = T(7), fwd 3..9 = A(4)? Make T(1F+1R,s=5) vs C(2F+0R,s=4) vs G(2F+0R,s=4) vs A(2F+0R,s=4) vs *(3F+0R,s=6)?
    #        Let's make: fwd 0..1 = C(5), fwd 2..3 = G(6), fwd 4..5 = A(4), fwd 6..7 = del(9), fwd 8..9 = T(7), rev 10..12 = T(3) -> T(f=2,r=3,s=12)
    obs = np.empty((13, 4), dtype=np.int8)
    obs[:, 0] = [4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 1, 1, 1]
    obs[:, 1] = [9, 9, 9, 9, 9, 4, 4, 6, 6, 6, 0, 0, 3]
    obs[:, 2] = [7, 7, 7, 7, 7, 6, 6, 5, 5, 5, 2, 2, 1]
    obs[:, 3] = [5, 5, 6, 6, 4, 4, 9, 9, 7, 7, 3, 3, 3]
    pos = np.array([[0, 0], [1, 0], [2, 0], [3, 0]], dtype=np.int32)
    paths = np.array([rng.permutation(13) for _ in range(16)], dtype=np.int64)
    depths = np.array([4, 7, 10, 12], dtype=np.int64)
    cases.append(("strand_dominance_and_exact_ties", *_make_readonly(obs, pos, paths, depths), 4))

    # Case 2.2: Exact 5-way / pairwise ties in every order (*ACGT)
    # 8 reads: 4 fwd (0..3), 4 rev (4..7)
    obs2 = np.array([
        [9, 4, 5, 6, 7],  # fwd
        [4, 5, 6, 7, 9],
        [5, 6, 7, 9, 4],
        [6, 7, 9, 4, 5],
        [8, 0, 1, 2, 3],  # rev
        [0, 1, 2, 3, 8],
        [1, 2, 3, 8, 0],
        [2, 3, 8, 0, 1],
    ], dtype=np.int8)
    pos2 = np.array([[i, 0] for i in range(5)], dtype=np.int32)
    paths2 = np.array([rng.permutation(8) for _ in range(12)], dtype=np.int64)
    depths2 = np.array([2, 4, 6], dtype=np.int64)
    cases.append(("exact_symbol_tie_order", *_make_readonly(obs2, pos2, paths2, depths2), 3))

    # Case 2.3: Multi-minor insertions, variable-minor under invariant-major, AND insertions AFTER last major!
    # 10 reads: 5 fwd (0..4), 5 rev (5..9)
    # Major 0: all A (invariant major!), minor 1: 3F+3R C vs 2F+2R missing (-1) -> sym_indels fills 2F+2R del!
    # Major 1: variable (A/G/del), minor 1: all -1 (invariant gap), minor 2: 4F+1R T vs missing
    # Major 2 (LAST major!): all G (invariant), minor 1: 2F+3R A vs missing, minor 2: 1F+2R C vs missing
    obs3 = np.array([
        [4,  5, 4, -1,  7, 6,  4, -1],  # fwd 0
        [4,  5, 4, -1,  7, 6,  4,  5],  # fwd 1
        [4,  5, 6, -1,  7, 6, -1, -1],  # fwd 2
        [4, -1, 9, -1,  7, 6, -1, -1],  # fwd 3
        [4, -1, 9, -1, -1, 6, -1, -1],  # fwd 4
        [0,  1, 0, -1,  3, 2,  0,  1],  # rev 5
        [0,  1, 2, -1, -1, 2,  0,  1],  # rev 6
        [0,  1, 2, -1, -1, 2,  0, -1],  # rev 7
        [0, -1, 8, -1, -1, 2, -1, -1],  # rev 8
        [0, -1, 8, -1, -1, 2, -1, -1],  # rev 9
    ], dtype=np.int8)
    pos3 = np.array([
        [0, 0], [0, 1],
        [1, 0], [1, 1], [1, 2],
        [2, 0], [2, 1], [2, 2],
    ], dtype=np.int32)
    paths3 = np.array([rng.permutation(10) for _ in range(16)], dtype=np.int64)
    depths3 = np.array([3, 6, 9], dtype=np.int64)
    cases.append(("minor_insertions_and_trailing_minors", *_make_readonly(obs3, pos3, paths3, depths3), 4))

    return cases


def build_boundary_and_degenerate_cases(tiles):
    """Family 3: Min/max dimensions, empty consensus, all-invariant, k=1, k=N-1, duplicate paths."""
    cases = []
    rng = np.random.default_rng(72002)

    # Case 3.1: Absolute minimum supported dimensions: R=2, M=1, N=2, H=1, k=1
    obs_min = np.array([[4], [1]], dtype=np.int8)
    pos_min = np.array([[0, 0]], dtype=np.int32)
    paths_min = np.array([[0, 1], [1, 0]], dtype=np.int64)
    depths_min = np.array([1], dtype=np.int64)
    cases.append(("min_dimensions_R2_M1_N2_H1_k1", *_make_readonly(obs_min, pos_min, paths_min, depths_min), 1))

    # Case 3.2: Empty consensus (F == "" and some S == "", some S != "") with positive & negative length drift
    # 8 reads: 6 have all deletions, 2 have bases -> full bin is all '*' (empty F = ""),
    # while low-depth subsets containing the 2 base reads have non-empty S (positive l)!
    obs_emp = np.array([
        [4, 5, 6, 7],
        [0, 1, 2, 3],
        [9, 9, 9, 9],
        [9, 9, 9, 9],
        [9, 9, 9, 9],
        [8, 8, 8, 8],
        [8, 8, 8, 8],
        [8, 8, 8, 8],
    ], dtype=np.int8)
    pos_emp = np.array([[i, 0] for i in range(4)], dtype=np.int32)
    paths_emp = np.array([rng.permutation(8) for _ in range(16)], dtype=np.int64)
    depths_emp = np.array([1, 2, 4, 6], dtype=np.int64)
    cases.append(("empty_fullbin_consensus", *_make_readonly(obs_emp, pos_emp, paths_emp, depths_emp), 5))

    # Case 3.3: All-invariant window (active.any() == False -> skips encoder.project, confidence == 1.0)
    # Mix fwd and rev of same base so symbols are identical across all reads!
    obs_inv = np.array([
        [4, 5, 6, 7, 9],
        [0, 1, 2, 3, 8],
        [4, 5, 6, 7, 9],
        [0, 1, 2, 3, 8],
        [4, 5, 6, 7, 9],
        [0, 1, 2, 3, 8],
    ], dtype=np.int8)
    pos_inv = np.array([[i, 0] for i in range(5)], dtype=np.int32)
    paths_inv = np.array([rng.permutation(6) for _ in range(10)], dtype=np.int64)
    depths_inv = np.array([1, 3, 5], dtype=np.int64)
    cases.append(("all_invariant_window", *_make_readonly(obs_inv, pos_inv, paths_inv, depths_inv), 3))

    # Case 3.4: Duplicate/identical paths with distinct row IDs + boundary k = N - 1
    x1, p1 = tiles["x1"], tiles["p1"]
    cmask = (p1[:, 0] >= 50) & (p1[:, 0] < 130)
    obs_dup = x1[:12, cmask]
    pos_dup = p1[cmask].copy()
    pos_dup[:, 0] -= 50
    base_perm = np.arange(12, dtype=np.int64)
    rev_perm = base_perm[::-1].copy()
    # 12 paths with heavy duplication (only 3 distinct permutations)
    paths_dup = np.vstack([
        np.tile(base_perm, (4, 1)),
        np.tile(rev_perm, (4, 1)),
        np.tile(rng.permutation(12), (4, 1)),
    ])
    depths_dup = np.array([2, 5, 9], dtype=np.int64)
    cases.append(("duplicate_paths_and_k_N_minus_1", *_make_readonly(obs_dup, pos_dup, paths_dup, depths_dup), 11))

    # Case 3.5: Boundary k = 1 with H = 1 (single depth -> B == F -> Block 2 == Block 0!)
    x5, p5 = tiles["x5"], tiles["p5"]
    cmask5 = (p5[:, 0] >= 10) & (p5[:, 0] < 110)
    obs_k1 = x5[:14, cmask5]
    pos_k1 = p5[cmask5].copy()
    pos_k1[:, 0] -= 10
    paths_k1 = np.array([rng.permutation(14) for _ in range(20)], dtype=np.int64)
    depths_k1 = np.array([5], dtype=np.int64)
    cases.append(("boundary_k1_and_H1", *_make_readonly(obs_k1, pos_k1, paths_k1, depths_k1), 1))

    # Case 3.6: Maximum supported dimensions: R=64, M=768, N=256, H=8, k=32
    # Construct R=64 by stacking tile 13 (48 reads) + 16 reads from tile 13 (real nanopore reads),
    # and slicing exact M=768 columns starting at a major boundary!
    x13, p13 = tiles["x13"], tiles["p13"]
    # Find largest major end such that total columns <= 768; pad trailing major if needed to hit exact 768
    start_maj = 0
    end_maj = 700
    while True:
        m_mask = (p13[:, 0] >= start_maj) & (p13[:, 0] < end_maj)
        cnt = int(m_mask.sum())
        if cnt == 768:
            break
        elif cnt > 768:
            end_maj -= 1
            # if stepping by 1 major overshoots below 768, trim trailing minor columns of last major
            m_mask2 = (p13[:, 0] >= start_maj) & (p13[:, 0] < end_maj)
            if int(m_mask2.sum()) < 768:
                # take first 768 columns of (start_maj .. end_maj+1): since sorted by (major, minor),
                # prefix of length 768 always keeps consecutive minors starting at 0!
                idx768 = np.flatnonzero((p13[:, 0] >= start_maj) & (p13[:, 0] <= end_maj))[:768]
                m_mask = np.zeros(len(p13), dtype=bool)
                m_mask[idx768] = True
                break
        else:
            end_maj += 1
    obs_base = x13[:, m_mask]
    pos_max = p13[m_mask].copy()
    pos_max[:, 0] -= start_maj
    obs_max = np.vstack([obs_base, obs_base[:16]])  # 48 + 16 = 64 reads, exact M = 768
    assert obs_max.shape == (64, 768) and pos_max.shape == (768, 2)
    paths_max = np.array([rng.permutation(64) for _ in range(256)], dtype=np.int64)
    depths_max = np.array([2, 5, 10, 18, 28, 38, 50, 60], dtype=np.int64)
    cases.append(("max_dimensions_R64_M768_N256_H8_k32", *_make_readonly(obs_max, pos_max, paths_max, depths_max), 32))

    return cases


def build_nanopore_panel(tiles, seed=20261231):
    """Build the 10-regime x 20-window (= 200 windows) real human nanopore audit suite."""
    rng = np.random.default_rng(seed)
    suite = []
    for r_idx, (rname, tid, smode, mwidth, dmode, N, H, k) in enumerate(NANOPORE_REGIMES):
        x, p = tiles[f"x{tid}"], tiles[f"p{tid}"]
        maj_mask = p[:, 1] == 0
        xm = x[:, maj_mask]
        rev_ids = np.flatnonzero(np.all((xm <= 3) | (xm == 8), axis=1))
        fwd_ids = np.flatnonzero(np.all(((xm >= 4) & (xm <= 7)) | (xm == 9), axis=1))
        assert len(rev_ids) + len(fwd_ids) == len(x)

        for w in range(20):
            start = int(rng.integers(0, 800 - mwidth))
            mw = mwidth
            cmask = (p[:, 0] >= start) & (p[:, 0] < start + mw)
            while int(cmask.sum()) > 768:
                mw -= 10
                cmask = (p[:, 0] >= start) & (p[:, 0] < start + mw)
            pos = p[cmask].copy()
            pos[:, 0] -= start

            if smode == "balanced":
                m = min(len(rev_ids), len(fwd_ids))
                r_sel = np.concatenate([
                    rng.choice(rev_ids, m, replace=False),
                    rng.choice(fwd_ids, m, replace=False),
                ])
            elif smode == "fwd_skew":
                r_sel = np.concatenate([
                    fwd_ids,
                    rng.choice(rev_ids, max(3, len(rev_ids) // 3), replace=False),
                ])
            elif smode == "rev_skew":
                r_sel = np.concatenate([
                    rev_ids,
                    rng.choice(fwd_ids, max(3, len(fwd_ids) // 3), replace=False),
                ])
            elif smode == "fwd_heavy":
                r_sel = np.concatenate([
                    fwd_ids,
                    rng.choice(rev_ids, max(2, len(rev_ids) // 4), replace=False),
                ])
            elif smode == "rev_heavy":
                r_sel = np.concatenate([
                    rev_ids,
                    rng.choice(fwd_ids, max(2, len(fwd_ids) // 4), replace=False),
                ])
            elif smode == "extreme":
                r_sel = np.concatenate([
                    rev_ids,
                    rng.choice(fwd_ids, 2, replace=False),
                ])
            else:
                r_sel = np.arange(len(x), dtype=np.int64)

            obs = x[r_sel][:, cmask]
            R = len(obs)
            assert 2 <= R <= 64 and 1 <= obs.shape[1] <= 768

            if dmode == "low":
                raw_d = np.geomspace(1, max(H + 2, int(R * 0.6)), H).round()
            elif dmode == "geo":
                raw_d = np.geomspace(2, R - 2, H).round()
            elif dmode == "high":
                raw_d = np.linspace(max(3, R // 4), R - 1, H).round()
            else:
                raw_d = np.linspace(2, R - 2, H).round()
            depths = _strict_depths(raw_d, H, R)
            paths = np.array([rng.permutation(R) for _ in range(N)], dtype=np.int64)
            obs, pos, paths, depths = _make_readonly(obs, pos, paths, depths)
            suite.append({
                "regime_idx": r_idx,
                "regime_name": rname,
                "window_idx": w,
                "obs": obs,
                "pos": pos,
                "paths": paths,
                "depths": depths,
                "k": int(k),
            })
    return suite
