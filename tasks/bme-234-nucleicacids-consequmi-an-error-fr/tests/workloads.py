"""Independent hidden workload generators for the nanopore depth audit task."""
import numpy as np


TILE_IDS = (0, 1, 2, 3, 5, 6, 7, 13, 14, 15)
REGIME_NAMES = (
    "quality_regime_0_balanced_uniform",
    "quality_regime_1_strand_skew_uniform",
    "quality_regime_2_balanced_strand_wave",
    "quality_regime_3_strand_skew_burst",
)


def _ro(arr):
    arr = np.ascontiguousarray(arr)
    arr.flags.writeable = False
    return arr


def _prune_and_renumber(obs, pos, max_cols=768):
    keep = (pos[:, 1] == 0) | np.any(obs != -1, axis=0)
    obs = obs[:, keep]
    pos = pos[keep].copy()
    if len(pos) > max_cols:
        # Keep complete major families fitting within max_cols
        cutoff_major = int(pos[max_cols, 0])
        km = pos[:, 0] < cutoff_major
        obs = obs[:, km]
        pos = pos[km].copy()
    # Renumber minors consecutively within each major, and ensure majors start at 0
    majors = pos[:, 0]
    m_min = int(majors[0])
    if m_min != 0:
        pos[:, 0] -= m_min
    max_maj = int(pos[-1, 0])
    # Fast vectorized minor renumbering
    # Since pos is sorted by (major, minor), run-length encode major changes
    change = np.empty(len(pos), dtype=bool)
    change[0] = True
    change[1:] = pos[1:, 0] != pos[:-1, 0]
    starts = np.flatnonzero(change)
    counts = np.diff(np.append(starts, len(pos)))
    minor_new = np.arange(len(pos), dtype=np.int32) - np.repeat(starts, counts)
    pos[:, 1] = minor_new
    assert int(pos[0, 0]) == 0 and int(pos[-1, 0]) == max_maj
    assert len(starts) == max_maj + 1
    assert len(pos) <= max_cols
    return obs.astype(np.int8, copy=True), pos.astype(np.int32, copy=True)


def make_balanced_endpoints(R, mult, rng):
    """Generate N = R * mult pairs (start, end) with start != end and exact balance."""
    N = R * mult
    starts = []
    ends = []
    for _ in range(mult):
        while True:
            perm = rng.permutation(R)
            if not np.any(perm == np.arange(R)):
                break
        starts.append(np.arange(R, dtype=np.int64))
        ends.append(perm.astype(np.int64))
    starts = np.concatenate(starts)
    ends = np.concatenate(ends)
    order = rng.permutation(N)
    return starts[order], ends[order]


def build_paths_from_endpoints(R, starts, ends, arrival_mode, is_fwd, rng):
    N = len(starts)
    paths = np.empty((N, R), dtype=np.int64)
    all_reads = np.arange(R, dtype=np.int64)
    for i in range(N):
        s = int(starts[i])
        e = int(ends[i])
        mid = all_reads[(all_reads != s) & (all_reads != e)].copy()
        if arrival_mode == "uniform":
            rng.shuffle(mid)
        elif arrival_mode == "strand_wave":
            sign = 1.0 if (i % 2 == 0) else -1.0
            key = sign * (2.0 * is_fwd[mid].astype(np.float64) - 1.0)
            key += rng.normal(0.0, 1.35, size=len(mid))
            mid = mid[np.argsort(key, kind="mergesort")]
        elif arrival_mode == "burst_wave":
            grp = (mid + (i % 4)) % 4
            key = grp.astype(np.float64) + rng.normal(0.0, 1.45, size=len(mid))
            mid = mid[np.argsort(key, kind="mergesort")]
        else:
            raise ValueError(f"Unknown arrival_mode: {arrival_mode}")
        paths[i, 0] = s
        paths[i, 1:-1] = mid
        paths[i, -1] = e
    return paths


def load_tile_catalog(tiles_path):
    data = np.load(tiles_path, allow_pickle=False)
    catalog = {}
    for tid in TILE_IDS:
        x = np.asarray(data[f"x{tid}"], dtype=np.int8)
        p = np.asarray(data[f"p{tid}"], dtype=np.int32)
        m0 = p[:, 1] == 0
        x0 = x[:, m0]
        fwd_cnt = np.isin(x0, [4, 5, 6, 7, 9]).sum(axis=1)
        rev_cnt = np.isin(x0, [0, 1, 2, 3, 8]).sum(axis=1)
        fwd_idx = np.flatnonzero(fwd_cnt > rev_cnt)
        rev_idx = np.flatnonzero(rev_cnt >= fwd_cnt)
        catalog[tid] = (x, p, fwd_idx, rev_idx)
    return catalog


def generate_direct_encoder_probes():
    """Return list of (name, features_float32_readonly) cases for Family 2."""
    rng = np.random.default_rng(104729)
    cases = []

    # 1. Strand-aware superiority: balanced (5f, 5r) -> support 25 beats skewed (12f, 0r) -> support 24
    # Code order: 0:rA, 1:rC, 2:rG, 3:rT, 4:fA, 5:fC, 6:fG, 7:fT, 8:r*, 9:f*
    strand_rows = np.array([
        [5, 0, 0, 0, 5, 12, 0, 0, 0, 0],   # A: 2*10+5=25 vs C: 2*12+0=24 -> A wins!
        [0, 4, 0, 0, 0, 4, 0, 0, 9, 0],    # C: 20 vs *: 18 -> C wins!
        [0, 0, 3, 0, 0, 0, 3, 7, 0, 0],    # G: 15 vs T: 14 -> G wins!
        [0, 0, 0, 6, 0, 0, 14, 6, 0, 0],   # T: 30 vs G: 28 -> T wins!
        [0, 0, 0, 0, 10, 0, 0, 0, 4, 4],   # *: 20 vs A: 20 -> exact tie (* beats A in *ACGT)!
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],    # 5-way exact tie
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 1],    # single forward deletion
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 0],    # single reverse deletion
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],    # single reverse A
        [0, 0, 0, 0, 0, 0, 0, 1, 0, 0],    # single forward T
    ], dtype=np.float32)
    cases.append(("strand_balance_and_ties", _ro(strand_rows)))

    # 2. Extreme count scales & sparse patterns
    extreme_rows = np.array([
        [32, 0, 0, 0, 32, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 64, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 32, 32],
        [1000, 1000, 0, 0, 1000, 1000, 0, 0, 0, 0],
        [5000, 0, 0, 0, 5000, 12499, 0, 0, 0, 0],  # A: 25000 vs C: 24998
        [0, 0, 0, 17, 0, 0, 0, 0, 0, 21],
        [3, 5, 7, 11, 13, 2, 1, 0, 4, 6],
    ], dtype=np.float32)
    cases.append(("extreme_counts_and_sparse", _ro(extreme_rows)))

    # 3. Large random batch (4096 rows, integer counts in 0..32 with positive totals)
    rand_counts = rng.integers(0, 12, size=(4096, 10)).astype(np.float32)
    # Zero out ~65% entries for realistic sparsity while keeping row totals >= 1
    mask = rng.random((4096, 10)) < 0.65
    rand_counts[mask] = 0.0
    zero_rows = np.flatnonzero(rand_counts.sum(axis=1) == 0)
    for r in zero_rows:
        rand_counts[r, int(rng.integers(0, 10))] = float(rng.integers(1, 8))
    cases.append(("random_batch_4096", _ro(rand_counts)))

    return cases


def generate_direct_decoder_probes():
    """Return list of (name, gapped, confidence, depths, k) cases for Family 3 (no self.paths)."""
    rng = np.random.default_rng(209717)
    cases = []

    # 1. Empty consensus (all gaps) & mixed empty/non-empty rows, testing q includes called gaps
    N, H, M, k = 10, 3, 12, 4
    gapped = np.full((N * H + 1, M), "*", dtype="U1")
    # Make some paths non-empty at shallow depths, full bin stays completely empty
    gapped[0, :3] = list("ACG")
    gapped[1, 2:4] = list("GT")
    gapped[3, :] = list("ACGTACGTACGT")
    gapped[6, 0] = "T"
    conf = np.clip(rng.uniform(0.2, 1.0, size=(N * H + 1, M)), 0.0, 1.0).astype(np.float64)
    conf[0, 3:] = 0.35  # low confidence on called gaps!
    conf[-1, :] = 1.0
    depths = np.array([1, 3, 5], dtype=np.int64)
    cases.append(("empty_consensus_and_gap_uncertainty", _ro(gapped), _ro(conf), _ro(depths), k))

    # 2. Sigma floor probe: sigma == 0 (identical u), sigma == 0.01 (< 0.05), sigma > 0.25 (ddof=0 vs ddof=1)
    N, H, M, k = 6, 3, 8, 3
    gapped = np.empty((N * H + 1, M), dtype="U1")
    base = np.array(list("ACGT*GCA"), dtype="U1")
    gapped[:] = base
    for i in range(N):
        gapped[i * H + 0, i % M] = "T" if base[i % M] != "T" else "A"
        if i % 2 == 0:
            gapped[i * H + 1, (i + 1) % M] = "*"
    conf = np.ones((N * H + 1, M), dtype=np.float64)
    # Depth 0: identical confidences -> sigma = 0 -> w = 0.5
    for i in range(N):
        conf[i * H + 0, :] = 0.80
    # Depth 1: tiny spread -> sigma < 0.05 -> floor 0.05 binds
    for i in range(N):
        conf[i * H + 1, :] = 0.90 - 0.002 * i
    # Depth 2: wide spread -> true population std (ddof=0) binds; small N=6 strongly separates ddof=0 vs ddof=1
    for i in range(N):
        conf[i * H + 2, :] = 0.98 - 0.14 * i
    depths = np.array([2, 4, 6], dtype=np.int64)
    cases.append(("sigma_floor_and_ddof0", _ro(gapped), _ro(conf), _ro(depths), k))

    # 3. Complex Levenshtein edits (substitutions, insertions, deletions, prefix/suffix shifts, no end discount)
    N, H, M, k = 8, 4, 16, 5
    seqs = [
        "ACGTACGTACGTACGT",
        "***ACGTACGTACGT*",
        "CGTACGTACGTACGTA",
        "AAAA****TTTT****",
        "ACGT**TGCA**ACGT",
        "****************",
        "G*G*G*G*G*G*G*G*",
        "ACGTACGTACGTACG*",
    ]
    gapped = np.empty((N * H + 1, M), dtype="U1")
    for i in range(N):
        for j in range(H):
            s = seqs[(i + j) % len(seqs)]
            gapped[i * H + j] = list(s)
    gapped[-1] = list("ACGTACGTACGTACGT")
    # Confidence boundaries including exact 0.0 and exact 1.0
    conf = rng.uniform(0.0, 1.0, size=(N * H + 1, M)).astype(np.float64)
    conf[0, :4] = 0.0
    conf[1, :4] = 1.0
    conf[2, :] = 0.0
    conf[3, :] = 1.0
    depths = np.array([1, 2, 4, 7], dtype=np.int64)
    cases.append(("complex_levenshtein_and_conf_bounds", _ro(gapped), _ro(conf), _ro(depths), k))

    # 4. Larger direct probe without self.paths (N=64, H=6, M=40, k=19)
    N, H, M, k = 64, 6, 40, 19
    alpha = np.array(list("*ACGT"), dtype="U1")
    gapped = alpha[rng.integers(0, 5, size=(N * H + 1, M))]
    conf = rng.uniform(0.15, 1.0, size=(N * H + 1, M)).astype(np.float64)
    depths = np.array([2, 5, 9, 14, 20, 28], dtype=np.int64)
    cases.append(("large_direct_probe_N64_H6", _ro(gapped), _ro(conf), _ro(depths), k))

    return cases


def generate_boundary_and_structural_cases(catalog):
    """Return list of (name, obs, pos, paths, depths, k, is_archive) for Family 4."""
    rng = np.random.default_rng(314159)
    cases = []

    # 1. Minimum supported size: R=2, M=1, N=2, H=1, k=1
    obs = np.array([[4], [1]], dtype=np.int8)
    pos = np.array([[0, 0]], dtype=np.int32)
    paths = np.array([[0, 1], [1, 0]], dtype=np.int64)
    depths = np.array([1], dtype=np.int64)
    cases.append(("min_size_R2_M1_N2_H1_k1", _ro(obs), _ro(pos), _ro(paths), _ro(depths), 1, False))

    # 2. All-invariant window (active.any() == False)
    R, M, N, H, k = 8, 24, 32, 3, 24
    obs = np.tile(np.array([4, 5, 6, 7, 0, 1, 2, 3], dtype=np.int8), (R, 3))
    # Make all rows identical symbol (same base across fwd/rev: 0 and 4 are both A!)
    obs[R // 2 :, :] = (obs[R // 2 :, :] + 4) % 8
    pos = np.column_stack([np.arange(M, dtype=np.int32), np.zeros(M, dtype=np.int32)])
    s, e = make_balanced_endpoints(R, 4, rng)
    paths = build_paths_from_endpoints(R, s, e, "uniform", np.ones(R, dtype=np.int8), rng)
    depths = np.array([1, 3, 6], dtype=np.int64)
    cases.append(("all_invariant_archive", _ro(obs), _ro(pos), _ro(paths), _ro(depths), k, True))

    # 3. All-gap / empty consensus window (every read has deletions, mixed fwd/rev)
    R, M, N, H, k = 6, 15, 24, 3, 18
    obs = np.full((R, M), 8, dtype=np.int8)
    obs[: R // 2, :] = 9
    # Add one base in one read so window is variable, yet consensus is still empty at all depths >= 2
    obs[0, 5] = 4
    pos = np.column_stack([np.arange(M, dtype=np.int32), np.zeros(M, dtype=np.int32)])
    s, e = make_balanced_endpoints(R, 4, rng)
    paths = build_paths_from_endpoints(R, s, e, "uniform", np.ones(R, dtype=np.int8), rng)
    depths = np.array([1, 3, 5], dtype=np.int64)
    cases.append(("empty_consensus_window", _ro(obs), _ro(pos), _ro(paths), _ro(depths), k, True))

    # 4. Heavy insertions including consecutive minors AFTER the last major column
    R, N, H, k = 8, 32, 3, 24
    # 5 majors (0..4), with insertions after major 0, 2, and 4 (last major!)
    pos = np.array([
        [0, 0], [0, 1], [0, 2],
        [1, 0],
        [2, 0], [2, 1], [2, 2], [2, 3],
        [3, 0],
        [4, 0], [4, 1], [4, 2],
    ], dtype=np.int32)
    M = len(pos)
    obs = np.full((R, M), -1, dtype=np.int8)
    # Reads 0..3 fwd, 4..7 rev
    for r in range(R):
        is_f = r < 4
        base_off = 4 if is_f else 0
        del_code = 9 if is_f else 8
        for c in range(M):
            if pos[c, 1] == 0:
                obs[r, c] = base_off + int(rng.integers(0, 4)) if rng.random() > 0.15 else del_code
            else:
                if rng.random() < 0.45:
                    obs[r, c] = base_off + int(rng.integers(0, 4))
    s, e = make_balanced_endpoints(R, 4, rng)
    paths = build_paths_from_endpoints(R, s, e, "uniform", np.array([1]*4 + [0]*4, dtype=np.int8), rng)
    depths = np.array([1, 4, 7], dtype=np.int64)
    cases.append(("heavy_trailing_insertions_archive", _ro(obs), _ro(pos), _ro(paths), _ro(depths), k, True))

    # 5. Duplicate rows in paths AND duplicate (start, end) endpoint pairs in archive window
    R, mult, H = 6, 6, 3
    N = R * mult
    k = 3 * R
    x, p, _, _ = catalog[5]
    obs_raw = x[:R, :120]
    pos_raw = p[:120].copy()
    obs, pos = _prune_and_renumber(obs_raw, pos_raw, max_cols=768)
    # Construct deterministic duplicate paths (each of 6 cyclic shifts repeated 6 times -> heavy duplicate (s, e)!)
    paths = np.empty((N, R), dtype=np.int64)
    row = 0
    for shift in range(1, R):
        # 5 shifts plus 1 repeat -> mult=6? Better: 3 distinct derangement patterns each repeated 2x
        pass
    base_perms = []
    for rep in range(3):
        shift = rep + 1
        for r in range(R):
            s = r
            e = (r + shift) % R
            mid = [u for u in range(R) if u != s and u != e]
            base_perms.append([s] + mid + [e])
    # Repeat exact same 18 permutations twice -> N=36, every row has an exact twin!
    paths = np.array(base_perms + base_perms, dtype=np.int64)
    depths = np.array([1, 3, 5], dtype=np.int64)
    cases.append(("duplicate_paths_and_endpoints_archive", _ro(obs), _ro(pos), _ro(paths), _ro(depths), k, True))

    # 6. Non-balanced paths with k = 3*R (must NOT assume balanced endpoints, must still return valid distinct ids & exact Z)
    R, N, H, k = 8, 32, 3, 24
    x, p, _, _ = catalog[0]
    cm = p[:, 0] < 100
    obs, pos = _prune_and_renumber(x[:R][:, cm], p[cm].copy(), max_cols=768)
    paths = np.array([rng.permutation(R) for _ in range(N)], dtype=np.int64)
    # Force read 0 to NEVER start any path -> unbalanced!
    for i in range(N):
        if paths[i, 0] == 0:
            paths[i, 0], paths[i, 1] = paths[i, 1], paths[i, 0]
    depths = np.array([2, 4, 6], dtype=np.int64)
    cases.append(("unbalanced_paths_k_eq_3R", _ro(obs), _ro(pos), _ro(paths), _ro(depths), k, False))

    # 7. Max reads R=64, H=8, non-archive k=25
    R, N, H, k = 64, 96, 8, 25
    x13, p13, _, _ = catalog[13]
    x0, p0, _, _ = catalog[0]
    # Take 48 reads from tile 13 + 16 perturbed copies to get 64 reads on shared minor==0 columns (width 120)
    m0 = p13[:, 1] == 0
    obs48 = x13[:, m0][:, :120]
    extra = obs48[:16].copy()
    # Flip a few bases deterministically
    flip = rng.random(extra.shape) < 0.05
    extra[flip] = rng.integers(0, 10, size=int(flip.sum()), dtype=np.int8)
    obs = np.vstack([obs48, extra])
    pos = np.column_stack([np.arange(120, dtype=np.int32), np.zeros(120, dtype=np.int32)])
    paths = np.array([rng.permutation(R) for _ in range(N)], dtype=np.int64)
    depths = np.array([2, 6, 12, 20, 30, 42, 52, 60], dtype=np.int64)
    cases.append(("max_reads_R64_H8", _ro(obs), _ro(pos), _ro(paths), _ro(depths), k, False))

    # 8. Max column width M=768 archive window (R=16, N=64, H=4, k=48)
    R, mult, H = 16, 4, 4
    N, k = R * mult, 3 * R
    x, p, _, _ = catalog[0]
    # Slice majors so total columns == exactly 768 (pad minor=0 if needed)
    obs_sub = x[:R, :768].copy()
    pos_sub = p[:768].copy()
    # Ensure complete major family at end: if pos_sub[-1, 1] > 0 that's fine (consecutive minors after last major)
    obs, pos = _prune_and_renumber(obs_sub, pos_sub, max_cols=768)
    # Pad extra invariant major columns to hit exact M=768
    if len(pos) < 768:
        need = 768 - len(pos)
        next_maj = int(pos[-1, 0]) + 1
        extra_pos = np.column_stack([np.arange(next_maj, next_maj + need, dtype=np.int32), np.zeros(need, dtype=np.int32)])
        extra_obs = np.full((R, need), 4, dtype=np.int8)
        obs = np.hstack([obs, extra_obs])
        pos = np.vstack([pos, extra_pos])
    assert obs.shape == (16, 768) and pos.shape == (768, 2)
    s, e = make_balanced_endpoints(R, mult, rng)
    paths = build_paths_from_endpoints(R, s, e, "uniform", np.ones(R, dtype=np.int8), rng)
    depths = np.array([2, 5, 9, 13], dtype=np.int64)
    cases.append(("max_width_M768_archive", _ro(obs), _ro(pos), _ro(paths), _ro(depths), k, True))

    # 9. Max paths N=256 & max depths H=8 archive window (R=32, N=256, H=8, k=96)
    R, mult, H = 32, 8, 8
    N, k = R * mult, 3 * R
    x, p, _, _ = catalog[1]
    cm = (p[:, 0] >= 100) & (p[:, 0] < 360)
    obs, pos = _prune_and_renumber(x[:R][:, cm], p[cm].copy(), max_cols=768)
    s, e = make_balanced_endpoints(R, mult, rng)
    paths = build_paths_from_endpoints(R, s, e, "uniform", np.ones(R, dtype=np.int8), rng)
    depths = np.array([2, 5, 9, 13, 17, 21, 25, 29], dtype=np.int64)
    cases.append(("max_N256_H8_archive", _ro(obs), _ro(pos), _ro(paths), _ro(depths), k, True))

    return cases


def generate_quality_window(catalog, regime_idx, win_idx, rng):
    """Generate one real nanopore archive window for regime_idx in 0..3, win_idx in 0..139."""
    tid = TILE_IDS[win_idx % len(TILE_IDS)]
    x, p, fwd_idx, rev_idx = catalog[tid]
    cycle = win_idx // len(TILE_IDS)  # 0..13

    # Tight multiplicity (100% d=4, R=20..26, N=80..104) coupling all 3 nested capacities across all 10 real tiles
    if tid in (2, 3, 13):
        R, mult = 26, 4
    elif tid in (0, 1, 14, 15):
        R, mult = 24, 4
    elif tid in (6, 7):
        R, mult = 22, 4
    else:
        # Tile 5 (22 reads)
        R, mult = 20, 4

    # Strand representation regime
    if regime_idx in (0, 2):
        # Balanced strands
        nf = min(len(fwd_idx), max(R - len(rev_idx), R // 2))
        nr = R - nf
    else:
        # Strand-skewed (alternate forward-dominant vs reverse-dominant where tile supports)
        want_fwd = (cycle % 2 == 0)
        target = int(round(0.72 * R))
        if (want_fwd and len(fwd_idx) >= len(rev_idx)) or (not want_fwd and len(rev_idx) < int(0.58 * R)):
            nf = min(len(fwd_idx), max(R - len(rev_idx), target))
            nr = R - nf
        else:
            nr = min(len(rev_idx), max(R - len(fwd_idx), target))
            nf = R - nr

    rf = rng.choice(fwd_idx, nf, replace=False)
    rr = rng.choice(rev_idx, nr, replace=False)
    r_idx = np.concatenate([rf, rr])
    is_fwd = np.array([1] * nf + [0] * nr, dtype=np.int8)
    perm_r = rng.permutation(R)
    r_idx = r_idx[perm_r]
    is_fwd = is_fwd[perm_r]

    # Multiple intervals spanning [0, 800) with varying widths (all <= 768 cols after pruning)
    width_maj = (280, 360, 440, 520)[cycle % 4]
    start_maj = int(rng.integers(0, 800 - width_maj + 1))
    cmask = (p[:, 0] >= start_maj) & (p[:, 0] < start_maj + width_maj)
    obs, pos = _prune_and_renumber(x[r_idx][:, cmask], p[cmask].copy(), max_cols=768)

    # Balanced endpoints with N = R * mult <= 256, k = 3*R < N
    starts, ends = make_balanced_endpoints(R, mult, rng)
    if regime_idx in (0, 1):
        arrival_mode = "uniform"
    elif regime_idx == 2:
        arrival_mode = "strand_wave"
    else:
        arrival_mode = "burst_wave"
    paths = build_paths_from_endpoints(R, starts, ends, arrival_mode, is_fwd, rng)

    # Multiple endpoint-anchored depth schedules spanning [1, ..., R-1], H in {4, 5}
    sched_idx = (cycle + regime_idx) % 4
    if sched_idx == 0:
        depths = np.unique([1, max(3, R // 5), max(6, (3 * R) // 5), R - 1])
    elif sched_idx == 1:
        depths = np.unique([1, max(3, R // 4), max(7, (2 * R) // 3), R - 1])
    elif sched_idx == 2:
        depths = np.unique([1, max(2, R // 6), max(5, (5 * R) // 9), R - 1])
    else:
        depths = np.unique([1, max(2, R // 6), max(5, (2 * R) // 5), max(8, (3 * R) // 4), R - 1])
    depths = depths.astype(np.int64)
    k = 3 * R
    return _ro(obs), _ro(pos), _ro(paths), _ro(depths), k


def generate_quality_suite(tiles_path, per_regime=140):
    """Return dict regime_idx -> list of (win_id, obs, pos, paths, depths, k)."""
    catalog = load_tile_catalog(tiles_path)
    suite = {}
    for reg in range(4):
        rng = np.random.default_rng(700003 + reg * 10007)
        wins = []
        for idx in range(per_regime):
            obs, pos, paths, depths, k = generate_quality_window(catalog, reg, idx, rng)
            wins.append((f"r{reg}_w{idx:03d}", obs, pos, paths, depths, k))
        suite[reg] = wins
    return suite
