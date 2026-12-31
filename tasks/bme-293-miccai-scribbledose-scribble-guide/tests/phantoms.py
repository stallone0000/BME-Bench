import numpy as np
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    distance_transform_edt,
    gaussian_filter,
    label as cc_label,
)
from skimage.segmentation import slic

SHAPE = (16, 36, 36)

REGIME_SPECS = [
    ("R01_nominal", "Nominal compact target and curved tubular organ"),
    ("R02_tight_abutment", "Direct abutment between target and organ"),
    ("R03_lobulated_target", "Multi-lobed irregular target geometry"),
    ("R04_small_compact", "Smaller compact target with elevated surface-to-volume ratio"),
    ("R05_curved_narrow_oar", "High-curvature narrower tubular organ"),
    ("R06_sparse_strokes", "Very sparse axial strokes with many unmarked slices"),
    ("R07_low_contrast_noise", "Reduced contrast with elevated correlated CT noise"),
    ("R08_bias_offset", "Strong 3D shading bias field and baseline HU offset"),
    ("R09_similar_distractors", "Confounding same-contrast and high-contrast background structures"),
    ("R10_blur_thick_slice", "Thicker anisotropic slices with stronger acquisition PSF blur"),
    ("R11_artifacts_streaks", "Directional streak artifacts and axial slice banding"),
    ("R12_combined_compound", "Combined abutment, bias, distractors, noise, and sparse strokes"),
]


def _make_axial_stroke(mask_2d, rng, min_len=3, max_len=7, prefer_interior=True):
    """Create a short connected 2D stroke strictly inside mask_2d."""
    if prefer_interior:
        er = binary_erosion(mask_2d, iterations=1)
        cand = er if er.sum() >= 2 else mask_2d
    else:
        cand = mask_2d
    pts = np.argwhere(cand)
    if len(pts) == 0:
        pts = np.argwhere(mask_2d)
    if len(pts) == 0:
        return np.zeros_like(mask_2d, dtype=bool)

    target_len = int(rng.integers(min_len, max_len + 1))
    center = pts.mean(axis=0)
    dists = np.linalg.norm(pts - center, axis=1)
    order = np.argsort(dists)
    pick_pool = order[: max(1, min(len(order), max(3, len(order) // 3)))]
    cur = tuple(pts[rng.choice(pick_pool)])

    stroke = np.zeros_like(mask_2d, dtype=bool)
    stroke[cur] = True
    ang = rng.uniform(0, 2 * np.pi)
    dir_vec = np.array([np.sin(ang), np.cos(ang)], dtype=np.float64)
    H, W = mask_2d.shape
    for _ in range(target_len - 1):
        nbrs = []
        scores = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = cur[0] + dy, cur[1] + dx
                if 0 <= ny < H and 0 <= nx < W and cand[ny, nx] and not stroke[ny, nx]:
                    v = np.array([dy, dx], dtype=np.float64)
                    v /= np.linalg.norm(v)
                    nbrs.append((ny, nx))
                    scores.append(float(np.dot(v, dir_vec)) + rng.uniform(-0.35, 0.35))
        if not nbrs:
            break
        best = nbrs[int(np.argmax(scores))]
        step = np.array([best[0] - cur[0], best[1] - cur[1]], dtype=np.float64)
        step /= np.linalg.norm(step)
        dir_vec = 0.7 * dir_vec + 0.3 * step
        dir_vec /= np.linalg.norm(dir_vec) + 1e-8
        cur = best
        stroke[cur] = True
    return stroke


def _add_bg_strokes(marks, B_mask, T_mask, O_mask, distractors_mask, rng, n_slices=6, stroke_len=(4, 8)):
    D, H, W = B_mask.shape
    safe_B = B_mask & (~binary_dilation(T_mask | O_mask, iterations=1))
    z_choices = np.linspace(1, D - 2, n_slices).round().astype(int)
    z_choices = np.unique(np.clip(z_choices + rng.integers(-1, 2, size=len(z_choices)), 0, D - 1))
    for i, z in enumerate(z_choices):
        placed = False
        if i % 3 == 0 and distractors_mask is not None:
            d2d = distractors_mask[z] & safe_B[z]
            if d2d.sum() >= 6:
                st = _make_axial_stroke(d2d, rng, min_len=3, max_len=5, prefer_interior=True)
                if st.any():
                    marks[z][st] = 3
                    placed = True
        b2d = safe_B[z].copy()
        if distractors_mask is not None:
            soft_b2d = b2d & (~distractors_mask[z])
            if soft_b2d.sum() >= 20:
                b2d = soft_b2d
        qy = int(rng.choice([0, 1]))
        qx = int(rng.choice([0, 1]))
        quad = np.zeros_like(b2d)
        y0, y1 = (2, H // 2) if qy == 0 else (H // 2, H - 2)
        x0, x1 = (2, W // 2) if qx == 0 else (W // 2, W - 2)
        quad[y0:y1, x0:x1] = True
        cand = b2d & quad
        if cand.sum() < 8:
            cand = b2d
        st = _make_axial_stroke(cand, rng, min_len=stroke_len[0], max_len=stroke_len[1], prefer_interior=False)
        if st.any():
            marks[z][st] = 3
            placed = True
        if not placed and B_mask[z].any():
            pts = np.argwhere(B_mask[z])
            p = pts[int(rng.integers(0, len(pts)))]
            marks[z, p[0], p[1]] = 3


def generate_case(regime_idx, case_idx, master_seed=20260401):
    """Deterministically generate one hidden 3D CT scribble-dose phantom obeying CONTRACT.md."""
    seed = int(master_seed + regime_idx * 1009 + case_idx * 37)
    rng = np.random.default_rng(seed)
    regime_name = REGIME_SPECS[regime_idx][0]

    D, H, W = SHAPE
    if regime_name == "R10_blur_thick_slice":
        dz = float(rng.uniform(3.05, 3.30))
    else:
        dz = float(rng.uniform(2.45, 3.15))
    spacing = (round(dz, 3), 2.0, 2.0)

    zz, yy, xx = np.indices(SHAPE, dtype=np.float64)
    zm, ym, xm = zz * spacing[0], yy * spacing[1], xx * spacing[2]
    Lz = (D - 1) * spacing[0]
    Ly = (H - 1) * spacing[1]
    Lx = (W - 1) * spacing[2]

    cz = Lz * rng.uniform(0.42, 0.58)
    cy = Ly * rng.uniform(0.38, 0.62)
    cx = Lx * rng.uniform(0.38, 0.62)

    if regime_name == "R04_small_compact":
        r_base = rng.uniform(10.3, 11.4)
        lob_amp = rng.uniform(0.05, 0.12)
    elif regime_name == "R03_lobulated_target":
        r_base = rng.uniform(11.6, 13.4)
        lob_amp = rng.uniform(0.18, 0.28)
    elif regime_name == "R02_tight_abutment":
        r_base = rng.uniform(11.2, 13.2)
        lob_amp = rng.uniform(0.08, 0.16)
    elif regime_name == "R12_combined_compound":
        r_base = rng.uniform(11.2, 13.0)
        lob_amp = rng.uniform(0.10, 0.18)
    else:
        r_base = rng.uniform(11.2, 13.4)
        lob_amp = rng.uniform(0.06, 0.15)

    rz = min(r_base * rng.uniform(0.84, 1.00), Lz * 0.32)
    ry = r_base * rng.uniform(0.90, 1.12)
    rx = r_base * rng.uniform(0.90, 1.12)

    dz_c = (zm - cz) / rz
    dy_c = (ym - cy) / ry
    dx_c = (xm - cx) / rx
    r_ell = np.sqrt(dz_c**2 + dy_c**2 + dx_c**2)
    theta = np.arctan2(dy_c, dx_c)
    phi = np.arctan2(dz_c, np.sqrt(dx_c**2 + dy_c**2) + 1e-8)

    p1 = rng.uniform(0, 2 * np.pi)
    p2 = rng.uniform(0, 2 * np.pi)
    m_mode = int(rng.choice([2, 3]))
    mod = (
        1.0
        + lob_amp * np.cos(m_mode * theta + p1) * np.cos(phi)
        + 0.5 * lob_amp * np.sin(2 * theta - phi + p2)
    )
    T = r_ell <= mod
    T[:2, :, :] = False
    T[-2:, :, :] = False
    T[:, :3, :] = False
    T[:, -3:, :] = False
    T[:, :, :3] = False
    T[:, :, -3:] = False

    lbl, ncc = cc_label(T)
    if ncc > 1:
        sizes = np.bincount(lbl.ravel())[1:]
        T = lbl == (int(np.argmax(sizes)) + 1)

    if regime_name == "R05_curved_narrow_oar":
        r_O = rng.uniform(3.6, 4.3)
        curve_amp = rng.uniform(4.2, 6.2)
        gap_mm = rng.uniform(0.6, 2.4)
    elif regime_name == "R02_tight_abutment":
        r_O = rng.uniform(4.2, 5.2)
        curve_amp = rng.uniform(2.0, 3.8)
        gap_mm = rng.uniform(-1.0, 0.0)
    elif regime_name == "R12_combined_compound":
        r_O = rng.uniform(4.0, 4.8)
        curve_amp = rng.uniform(2.2, 4.2)
        gap_mm = rng.uniform(-0.3, 1.4)
    elif regime_name == "R04_small_compact":
        r_O = rng.uniform(4.0, 4.8)
        curve_amp = rng.uniform(2.0, 3.6)
        gap_mm = rng.uniform(0.6, 2.4)
    else:
        r_O = rng.uniform(4.2, 5.2)
        curve_amp = rng.uniform(2.0, 4.0)
        gap_mm = rng.uniform(0.6, 2.8)

    best_side = None
    best_margin = -1e9
    t_pts = np.argwhere(T)
    for ang_try in rng.uniform(0, 2 * np.pi, size=12):
        ux, uy = np.cos(ang_try), np.sin(ang_try)
        proj = (t_pts[:, 2] * spacing[2] - cx) * ux + (t_pts[:, 1] * spacing[1] - cy) * uy
        r_side = float(proj.max())
        ox0 = cx + (r_side + r_O + gap_mm) * ux
        oy0 = cy + (r_side + r_O + gap_mm) * uy
        margin = min(
            ox0 - (r_O + curve_amp + 4.0),
            Lx - ox0 - (r_O + curve_amp + 4.0),
            oy0 - (r_O + curve_amp + 4.0),
            Ly - oy0 - (r_O + curve_amp + 4.0),
        )
        if margin > best_margin:
            best_margin = margin
            best_side = (ang_try, ox0, oy0)

    ang_o, ox0, oy0 = best_side
    tx, ty = -np.sin(ang_o), np.cos(ang_o)
    nx, ny = np.cos(ang_o), np.sin(ang_o)
    z_norm = (zm - cz) / (Lz * 0.5)
    freq1 = rng.uniform(1.4, 2.3)
    ph_o = rng.uniform(0, 2 * np.pi)
    radial_bend = (
        curve_amp * 0.40 * (z_norm**2)
        if gap_mm <= 0.3
        else curve_amp * 0.30 * np.cos(freq1 * z_norm + ph_o)
    )
    tang_bend = curve_amp * np.sin(freq1 * z_norm + ph_o)
    ox_z = np.clip(ox0 + radial_bend * nx + tang_bend * tx, r_O + 4.0, Lx - r_O - 4.0)
    oy_z = np.clip(oy0 + radial_bend * ny + tang_bend * ty, r_O + 4.0, Ly - r_O - 4.0)

    r_O_z = r_O * (1.0 + 0.12 * np.sin(2.0 * z_norm + ph_o))
    dist_O = np.sqrt((ym - oy_z) ** 2 + (xm - ox_z) ** 2)
    O = (dist_O <= r_O_z) & (~T)

    for z in range(D):
        if O[z].sum() < 4:
            O[z] = (dist_O[z] <= (r_O_z[z] + 1.5)) & (~T[z])

    B = ~(T | O)

    if regime_name == "R08_bias_offset":
        base_hu = rng.uniform(-15.0, 85.0)
    else:
        base_hu = rng.uniform(20.0, 50.0)

    if regime_name == "R07_low_contrast_noise":
        c_T = rng.uniform(30.0, 39.0)
        c_O = -rng.uniform(30.0, 39.0)
    elif regime_name == "R12_combined_compound":
        c_T = rng.uniform(35.0, 46.0)
        c_O = -rng.uniform(35.0, 46.0)
    else:
        c_T = rng.uniform(38.0, 54.0)
        c_O = -rng.uniform(36.0, 52.0)

    ct_clean = np.full(SHAPE, base_hu, dtype=np.float64)

    tex_raw = rng.standard_normal(SHAPE)
    tex_bg = gaussian_filter(tex_raw, sigma=(1.2, 2.2, 2.2))
    tex_bg = tex_bg / (tex_bg.std() + 1e-8)
    tex_amp = (
        rng.uniform(3.0, 5.5)
        if regime_name in ("R07_low_contrast_noise", "R12_combined_compound")
        else rng.uniform(2.0, 4.2)
    )
    ct_clean += tex_amp * tex_bg

    t_var = gaussian_filter(rng.standard_normal(SHAPE), sigma=(1.5, 2.0, 2.0))
    t_var = t_var / (t_var.std() + 1e-8) * (0.055 * c_T)
    ct_clean[T] = base_hu + c_T + t_var[T]
    ct_clean[O] = base_hu + c_O + 0.5 * t_var[O]

    dist_from_T = distance_transform_edt(~T, sampling=spacing)
    dist_from_O = distance_transform_edt(~O, sampling=spacing)
    distractors_mask = np.zeros(SHAPE, dtype=bool)

    n_bright = 2 if regime_name in ("R09_similar_distractors", "R12_combined_compound") else 1
    n_dark = 2 if regime_name in ("R09_similar_distractors", "R12_combined_compound") else 1

    def place_distractor(hu_delta, min_gap_T, min_gap_O, r_range, tubular=False):
        for _ in range(35):
            dy_p = rng.uniform(5.0, Ly - 5.0)
            dx_p = rng.uniform(5.0, Lx - 5.0)
            dz_p = rng.uniform(6.0, Lz - 6.0)
            rad = rng.uniform(r_range[0], r_range[1])
            if tubular:
                m = np.sqrt((ym - dy_p) ** 2 + (xm - dx_p) ** 2) <= rad
            else:
                m = (
                    np.sqrt(((zm - dz_p) / (rad * 0.9)) ** 2 + ((ym - dy_p) / rad) ** 2 + ((xm - dx_p) / rad) ** 2)
                    <= 1.0
                )
            m = m & B
            if m.sum() < 25:
                continue
            if dist_from_T[m].min() >= min_gap_T and dist_from_O[m].min() >= min_gap_O:
                ct_clean[m] = base_hu + hu_delta + 0.4 * tex_amp * tex_bg[m]
                distractors_mask[m] = True
                return True
        return False

    bone_hu = rng.uniform(180.0, 320.0) if regime_name != "R11_artifacts_streaks" else rng.uniform(250.0, 380.0)
    place_distractor(bone_hu, min_gap_T=8.5, min_gap_O=5.5, r_range=(4.2, 6.4), tubular=True)

    for _ in range(n_bright):
        dh = c_T * rng.uniform(0.85, 1.15)
        place_distractor(dh, min_gap_T=7.8, min_gap_O=4.2, r_range=(4.0, 6.6), tubular=bool(rng.random() < 0.35))

    for _ in range(n_dark):
        dh = c_O * rng.uniform(0.85, 1.25)
        place_distractor(dh, min_gap_T=4.2, min_gap_O=7.8, r_range=(3.5, 5.5), tubular=bool(rng.random() < 0.5))

    if regime_name == "R10_blur_thick_slice":
        psf_xy = rng.uniform(0.72, 0.90)
        psf_z = rng.uniform(0.55, 0.72)
    elif regime_name == "R12_combined_compound":
        psf_xy = rng.uniform(0.55, 0.72)
        psf_z = rng.uniform(0.42, 0.58)
    else:
        psf_xy = rng.uniform(0.42, 0.65)
        psf_z = rng.uniform(0.32, 0.50)
    ct = gaussian_filter(ct_clean, sigma=(psf_z, psf_xy, psf_xy))

    if regime_name == "R08_bias_offset":
        bias_amp = rng.uniform(24.0, 36.0)
    elif regime_name == "R12_combined_compound":
        bias_amp = rng.uniform(14.0, 22.0)
    else:
        bias_amp = rng.uniform(4.0, 10.0)
    gz = zm / Lz - 0.5
    gy = ym / Ly - 0.5
    gx = xm / Lx - 0.5
    bdir = rng.standard_normal(3)
    bdir /= np.linalg.norm(bdir) + 1e-8
    quad_c = rng.uniform(-0.35, 0.35, size=3)
    bias = bias_amp * (
        bdir[0] * gz + bdir[1] * gy + bdir[2] * gx + quad_c[0] * gz**2 + quad_c[1] * gy**2 + quad_c[2] * gx**2
    )
    ct += bias

    if regime_name == "R07_low_contrast_noise":
        n_corr = rng.uniform(5.2, 6.8)
        n_white = rng.uniform(4.2, 5.8)
    elif regime_name == "R12_combined_compound":
        n_corr = rng.uniform(4.0, 5.5)
        n_white = rng.uniform(3.2, 4.5)
    else:
        n_corr = rng.uniform(3.0, 4.8)
        n_white = rng.uniform(2.5, 4.0)

    w1 = rng.standard_normal(SHAPE)
    c1 = gaussian_filter(rng.standard_normal(SHAPE), sigma=(0.4, 0.9, 0.9))
    c1 /= c1.std() + 1e-8
    ct += n_white * w1 + n_corr * c1

    if regime_name == "R11_artifacts_streaks":
        n_streaks = int(rng.integers(2, 4))
        for _ in range(n_streaks):
            ang_s = rng.uniform(0, np.pi)
            coord = yy * np.cos(ang_s) + xx * np.sin(ang_s)
            freq_s = rng.uniform(0.55, 1.05)
            phase_s = rng.uniform(0, 2 * np.pi)
            amp_s = rng.uniform(4.2, 6.8)
            z_env = 0.5 + 0.5 * np.cos(np.pi * (zz / D - rng.uniform(0.2, 0.8)))
            ct += amp_s * z_env * np.sin(freq_s * coord + phase_s)
        slice_jitter = rng.uniform(-5.2, 5.2, size=(D, 1, 1))
        ct += slice_jitter
    elif regime_name == "R12_combined_compound":
        ang_s = rng.uniform(0, np.pi)
        coord = yy * np.cos(ang_s) + xx * np.sin(ang_s)
        ct += rng.uniform(2.5, 4.2) * np.sin(rng.uniform(0.6, 1.0) * coord + rng.uniform(0, 2 * np.pi))
        ct += rng.uniform(-2.5, 2.5, size=(D, 1, 1))

    ct = ct.astype(np.float32)

    marks = np.zeros(SHAPE, dtype=np.uint8)
    t_slices = np.where(T.sum(axis=(1, 2)) >= 10)[0]
    o_slices = np.where(O.sum(axis=(1, 2)) >= 4)[0]

    if regime_name in ("R06_sparse_strokes", "R12_combined_compound"):
        n_t_sl = min(len(t_slices), int(rng.integers(2, 4)))
        n_o_sl = min(len(o_slices), int(rng.integers(3, 5)))
        t_len = (3, 5)
        o_len = (2, 4)
        n_b_sl = 5
    elif regime_name == "R05_curved_narrow_oar":
        n_t_sl = min(len(t_slices), int(rng.integers(3, 5)))
        n_o_sl = min(len(o_slices), int(rng.integers(4, 6)))
        t_len = (4, 6)
        o_len = (2, 4)
        n_b_sl = 6
    else:
        n_t_sl = min(len(t_slices), int(rng.integers(3, 6)))
        n_o_sl = min(len(o_slices), int(rng.integers(4, 7)))
        t_len = (4, 7)
        o_len = (3, 5)
        n_b_sl = 6

    if len(t_slices) > 0:
        idx = np.linspace(0, len(t_slices) - 1, n_t_sl).round().astype(int)
        for z in np.unique(t_slices[idx]):
            st = _make_axial_stroke(T[z], rng, min_len=t_len[0], max_len=t_len[1], prefer_interior=True)
            marks[z][st] = 1
    if (marks == 1).sum() == 0:
        pts = np.argwhere(T)
        p = pts[len(pts) // 2]
        marks[p[0], p[1], p[2]] = 1

    if len(o_slices) > 0:
        idx = np.linspace(0, len(o_slices) - 1, n_o_sl).round().astype(int)
        for z in np.unique(o_slices[idx]):
            st = _make_axial_stroke(O[z], rng, min_len=o_len[0], max_len=o_len[1], prefer_interior=True)
            marks[z][st] = 2
    if (marks == 2).sum() == 0:
        pts = np.argwhere(O)
        p = pts[len(pts) // 2]
        marks[p[0], p[1], p[2]] = 2

    _add_bg_strokes(marks, B, T, O, distractors_mask, rng, n_slices=n_b_sl)

    assert (T & O).sum() == 0
    assert ((marks == 1) & (~T)).sum() == 0
    assert ((marks == 2) & (~O)).sum() == 0
    assert ((marks == 3) & (~B)).sum() == 0
    assert (marks == 1).sum() >= 1 and (marks == 2).sum() >= 1 and (marks == 3).sum() >= 1

    lo, hi = np.percentile(ct, [2, 98])
    ct_norm = np.clip((ct - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    n_seg = int(rng.integers(90, 155))
    compact = float(rng.uniform(0.08, 0.22))
    cells = slic(
        ct_norm,
        n_segments=n_seg,
        compactness=compact,
        spacing=spacing,
        channel_axis=None,
        start_label=1,
        enforce_connectivity=True,
        max_num_iter=6,
    ).astype(np.int32)

    return dict(
        regime=regime_name,
        regime_idx=regime_idx,
        case_idx=case_idx,
        ct=ct,
        marks=marks,
        spacing=spacing,
        cells=cells,
        T=T,
        O=O,
        B=B,
    )


def make_smoke_case():
    shape = (10, 16, 16)
    z, y, x = np.indices(shape)
    ct = (30 + 35 * (x < 7) - 20 * (y > 10)).astype(np.float32)
    marks = np.zeros(shape, dtype=np.uint8)
    marks[4, 4, 2:5] = 1
    marks[5, 12, 8:12] = 2
    marks[3, 6, 9:11] = 3
    cells = (100 * (z // 4) + 10 * (y // 5) + x // 5).astype(np.int32)
    return dict(ct=ct, marks=marks, spacing=(3.0, 2.0, 2.0), cells=cells)
