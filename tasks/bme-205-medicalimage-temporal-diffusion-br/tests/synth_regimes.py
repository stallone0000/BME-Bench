"""Deterministic 12-regime synthetic dynamic coronary angiography generator.

Strictly follows CONTRACT.md acquisition, physics, motion, and nuisance specs.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix

import ref_ops

T_GRADED = 24
H_GRADED = 80
W_GRADED = 80
N_GRADED = 106
G_GRADED = 15

# 12 distinct adversarial clinical/physical regimes, 5 independent studies each.
REGIME_SPECS = [
    {
        "name": "R01_nominal_coronary",
        "sigma": (1.65, 1.85),
        "warp_trans": (1.0, 1.7),
        "warp_nonrigid": (0.35, 0.70),
        "warp_jitter": (0.025, 0.045),
        "shift_resp": (0.8, 1.4),
        "shift_card": (1.0, 1.7),
        "shift_jitter": (0.025, 0.045),
        "jump_prob": 0.25,
        "jump_amp": (0.5, 1.0),
        "scatter_rms": (3.5, 5.5),
        "n_devices": (1, 1),
        "dev_depth": (20.0, 32.0),
        "q_log_sd": 0.16,
        "start_range": (0.02, 0.10),
        "beta_range": (0.095, 0.130),
        "gain_range": (10.5, 13.5),
        "spread_range": (0.10, 0.22),
        "alpha_range": (2.2, 2.8),
        "time_start": (-0.03, 0.01),
        "duration": (1.28, 1.48),
        "dark_ref": False,
        "strong_ribs": False,
        "overlap": False,
        "stenosis": False,
        "invisible_tips": False,
        "add_dups": False,
    },
    {
        "name": "R02_strong_nonrigid_warp",
        "sigma": (1.65, 1.85),
        "warp_trans": (2.0, 3.0),
        "warp_nonrigid": (0.95, 1.55),
        "warp_jitter": (0.035, 0.065),
        "shift_resp": (0.8, 1.5),
        "shift_card": (1.0, 1.8),
        "shift_jitter": (0.03, 0.05),
        "jump_prob": 0.30,
        "jump_amp": (0.5, 1.1),
        "scatter_rms": (4.0, 6.5),
        "n_devices": (1, 2),
        "dev_depth": (22.0, 35.0),
        "q_log_sd": 0.18,
        "start_range": (0.02, 0.11),
        "beta_range": (0.095, 0.130),
        "gain_range": (10.5, 13.5),
        "spread_range": (0.10, 0.22),
        "alpha_range": (2.2, 2.8),
        "time_start": (-0.03, 0.01),
        "duration": (1.28, 1.48),
        "dark_ref": False,
        "strong_ribs": True,
        "overlap": False,
        "stenosis": False,
        "invisible_tips": False,
        "add_dups": False,
    },
    {
        "name": "R03_large_vessel_shift",
        "sigma": (1.65, 1.85),
        "warp_trans": (1.2, 2.0),
        "warp_nonrigid": (0.45, 0.85),
        "warp_jitter": (0.03, 0.05),
        "shift_resp": (1.4, 2.1),
        "shift_card": (1.8, 2.7),
        "shift_jitter": (0.035, 0.06),
        "jump_prob": 0.40,
        "jump_amp": (0.6, 1.3),
        "scatter_rms": (4.0, 6.0),
        "n_devices": (1, 2),
        "dev_depth": (22.0, 34.0),
        "q_log_sd": 0.18,
        "start_range": (0.02, 0.10),
        "beta_range": (0.095, 0.130),
        "gain_range": (10.5, 13.5),
        "spread_range": (0.10, 0.22),
        "alpha_range": (2.2, 2.8),
        "time_start": (-0.03, 0.01),
        "duration": (1.28, 1.48),
        "dark_ref": False,
        "strong_ribs": False,
        "overlap": False,
        "stenosis": False,
        "invisible_tips": False,
        "add_dups": False,
    },
    {
        "name": "R04_abrupt_vessel_jumps",
        "sigma": (1.65, 1.85),
        "warp_trans": (1.0, 1.8),
        "warp_nonrigid": (0.40, 0.75),
        "warp_jitter": (0.04, 0.075),
        "shift_resp": (0.9, 1.5),
        "shift_card": (1.1, 1.8),
        "shift_jitter": (0.05, 0.09),
        "jump_prob": 1.0,
        "jump_amp": (1.2, 2.4),
        "jump_count": (2, 3),
        "scatter_rms": (4.0, 6.0),
        "n_devices": (1, 2),
        "dev_depth": (22.0, 34.0),
        "q_log_sd": 0.18,
        "start_range": (0.02, 0.10),
        "beta_range": (0.095, 0.130),
        "gain_range": (10.5, 13.5),
        "spread_range": (0.10, 0.22),
        "alpha_range": (2.2, 2.8),
        "time_start": (-0.03, 0.01),
        "duration": (1.28, 1.48),
        "dark_ref": False,
        "strong_ribs": False,
        "overlap": False,
        "stenosis": False,
        "invisible_tips": False,
        "add_dups": False,
    },
    {
        "name": "R05_severe_scatter_drift",
        "sigma": (1.65, 1.85),
        "warp_trans": (1.2, 2.0),
        "warp_nonrigid": (0.45, 0.85),
        "warp_jitter": (0.03, 0.05),
        "shift_resp": (0.9, 1.5),
        "shift_card": (1.1, 1.8),
        "shift_jitter": (0.03, 0.05),
        "jump_prob": 0.40,
        "jump_amp": (0.6, 1.2),
        "scatter_rms": (10.0, 15.0),
        "n_devices": (1, 2),
        "dev_depth": (22.0, 35.0),
        "q_log_sd": 0.18,
        "start_range": (0.02, 0.10),
        "beta_range": (0.095, 0.130),
        "gain_range": (10.5, 13.5),
        "spread_range": (0.10, 0.22),
        "alpha_range": (2.2, 2.8),
        "time_start": (-0.03, 0.01),
        "duration": (1.28, 1.48),
        "dark_ref": False,
        "strong_ribs": False,
        "overlap": False,
        "stenosis": False,
        "invisible_tips": False,
        "add_dups": False,
    },
    {
        "name": "R06_dense_crossing_devices",
        "sigma": (1.65, 1.85),
        "warp_trans": (1.1, 1.9),
        "warp_nonrigid": (0.40, 0.80),
        "warp_jitter": (0.03, 0.05),
        "shift_resp": (0.9, 1.5),
        "shift_card": (1.1, 1.8),
        "shift_jitter": (0.03, 0.05),
        "jump_prob": 0.40,
        "jump_amp": (0.6, 1.2),
        "scatter_rms": (4.5, 7.0),
        "n_devices": (2, 3),
        "dev_depth": (28.0, 46.0),
        "q_log_sd": 0.18,
        "start_range": (0.02, 0.10),
        "beta_range": (0.095, 0.130),
        "gain_range": (10.5, 13.5),
        "spread_range": (0.10, 0.22),
        "alpha_range": (2.2, 2.8),
        "time_start": (-0.03, 0.01),
        "duration": (1.28, 1.48),
        "dark_ref": False,
        "strong_ribs": False,
        "overlap": False,
        "stenosis": False,
        "invisible_tips": False,
        "add_dups": False,
    },
    {
        "name": "R07_low_dose_high_noise",
        "sigma": (2.25, 2.55),
        "warp_trans": (1.1, 1.9),
        "warp_nonrigid": (0.40, 0.80),
        "warp_jitter": (0.03, 0.05),
        "shift_resp": (0.9, 1.5),
        "shift_card": (1.1, 1.8),
        "shift_jitter": (0.03, 0.05),
        "jump_prob": 0.35,
        "jump_amp": (0.5, 1.1),
        "scatter_rms": (4.0, 6.5),
        "n_devices": (1, 2),
        "dev_depth": (22.0, 34.0),
        "q_log_sd": 0.16,
        "start_range": (0.02, 0.10),
        "beta_range": (0.100, 0.132),
        "gain_range": (11.5, 14.5),
        "spread_range": (0.08, 0.18),
        "alpha_range": (2.2, 2.7),
        "time_start": (-0.03, 0.01),
        "duration": (1.28, 1.45),
        "dark_ref": True,
        "strong_ribs": False,
        "overlap": False,
        "stenosis": False,
        "invisible_tips": False,
        "add_dups": False,
    },
    {
        "name": "R08_stenosis_heterogeneous_flow",
        "sigma": (1.65, 1.85),
        "warp_trans": (1.1, 1.9),
        "warp_nonrigid": (0.40, 0.80),
        "warp_jitter": (0.03, 0.05),
        "shift_resp": (0.9, 1.5),
        "shift_card": (1.1, 1.8),
        "shift_jitter": (0.03, 0.05),
        "jump_prob": 0.40,
        "jump_amp": (0.6, 1.2),
        "scatter_rms": (4.5, 7.0),
        "n_devices": (1, 2),
        "dev_depth": (22.0, 36.0),
        "q_log_sd": 0.34,
        "start_range": (0.01, 0.10),
        "beta_range": (0.095, 0.132),
        "gain_range": (11.0, 14.0),
        "spread_range": (0.10, 0.24),
        "alpha_range": (2.2, 2.8),
        "time_start": (-0.03, 0.01),
        "duration": (1.35, 1.58),
        "dark_ref": False,
        "strong_ribs": False,
        "overlap": False,
        "stenosis": True,
        "invisible_tips": False,
        "add_dups": False,
    },
    {
        "name": "R09_high_dispersion_late_bolus",
        "sigma": (1.60, 1.80),
        "warp_trans": (1.1, 1.9),
        "warp_nonrigid": (0.40, 0.80),
        "warp_jitter": (0.03, 0.05),
        "shift_resp": (0.9, 1.5),
        "shift_card": (1.1, 1.8),
        "shift_jitter": (0.03, 0.05),
        "jump_prob": 0.35,
        "jump_amp": (0.6, 1.2),
        "scatter_rms": (4.5, 7.0),
        "n_devices": (1, 2),
        "dev_depth": (22.0, 35.0),
        "q_log_sd": 0.20,
        "start_range": (0.06, 0.18),
        "beta_range": (0.130, 0.175),
        "gain_range": (12.0, 15.0),
        "spread_range": (0.30, 0.48),
        "alpha_range": (2.0, 2.6),
        "time_start": (-0.02, 0.03),
        "duration": (1.50, 1.75),
        "dark_ref": False,
        "strong_ribs": False,
        "overlap": False,
        "stenosis": False,
        "invisible_tips": False,
        "add_dups": False,
    },
    {
        "name": "R10_early_arrival_fast_bolus",
        "sigma": (1.65, 1.85),
        "warp_trans": (1.1, 1.9),
        "warp_nonrigid": (0.40, 0.80),
        "warp_jitter": (0.03, 0.05),
        "shift_resp": (0.9, 1.5),
        "shift_card": (1.1, 1.8),
        "shift_jitter": (0.03, 0.05),
        "jump_prob": 0.40,
        "jump_amp": (0.6, 1.2),
        "scatter_rms": (4.5, 7.0),
        "n_devices": (1, 2),
        "dev_depth": (22.0, 35.0),
        "q_log_sd": 0.20,
        "start_range": (-0.025, 0.015),
        "beta_range": (0.068, 0.095),
        "gain_range": (11.0, 14.0),
        "spread_range": (0.08, 0.20),
        "alpha_range": (2.4, 3.1),
        "time_start": (0.03, 0.08),
        "duration": (1.10, 1.30),
        "dark_ref": False,
        "strong_ribs": False,
        "overlap": False,
        "stenosis": False,
        "invisible_tips": False,
        "add_dups": False,
    },
    {
        "name": "R11_overlapping_invisible_tips",
        "sigma": (1.65, 1.85),
        "warp_trans": (1.1, 1.9),
        "warp_nonrigid": (0.45, 0.85),
        "warp_jitter": (0.03, 0.05),
        "shift_resp": (0.9, 1.5),
        "shift_card": (1.1, 1.8),
        "shift_jitter": (0.03, 0.05),
        "jump_prob": 0.40,
        "jump_amp": (0.6, 1.2),
        "scatter_rms": (4.5, 7.0),
        "n_devices": (1, 2),
        "dev_depth": (22.0, 35.0),
        "q_log_sd": 0.22,
        "start_range": (0.02, 0.10),
        "beta_range": (0.095, 0.130),
        "gain_range": (11.0, 14.0),
        "spread_range": (0.10, 0.24),
        "alpha_range": (2.2, 2.8),
        "time_start": (-0.03, 0.01),
        "duration": (1.28, 1.48),
        "dark_ref": False,
        "strong_ribs": False,
        "overlap": True,
        "stenosis": False,
        "invisible_tips": True,
        "add_dups": True,
    },
    {
        "name": "R12_combined_clinical_stress",
        "sigma": (1.95, 2.15),
        "warp_trans": (1.6, 2.4),
        "warp_nonrigid": (0.75, 1.25),
        "warp_jitter": (0.04, 0.065),
        "shift_resp": (1.2, 1.8),
        "shift_card": (1.5, 2.2),
        "shift_jitter": (0.045, 0.075),
        "jump_prob": 1.0,
        "jump_amp": (0.9, 1.8),
        "jump_count": (1, 2),
        "scatter_rms": (8.0, 11.5),
        "n_devices": (2, 2),
        "dev_depth": (26.0, 40.0),
        "q_log_sd": 0.26,
        "start_range": (-0.01, 0.12),
        "beta_range": (0.088, 0.135),
        "gain_range": (11.5, 14.5),
        "spread_range": (0.15, 0.30),
        "alpha_range": (2.2, 2.9),
        "time_start": (-0.02, 0.04),
        "duration": (1.30, 1.52),
        "dark_ref": False,
        "strong_ribs": True,
        "overlap": True,
        "stenosis": True,
        "invisible_tips": False,
        "add_dups": True,
    },
]


def make_smoke_case():
    """Exact tiny constant-image smoke fixture from smoke.py / CONTRACT.md."""
    T, H, W = 6, 16, 16
    t = np.linspace(0.0, 1.0, T, dtype=np.float64)
    return {
        "tree": np.array(
            [[5.0, 4.0, 3.0, 3.0], [6.0, 7.0, 3.0, 2.0], [7.0, 9.0, 4.0, 2.0]],
            dtype=np.float64,
        ),
        "parent": np.array([0, 1], dtype=np.int64),
        "group": np.array([0, 0], dtype=np.int64),
        "pixel": np.array([70, 118], dtype=np.int64),
        "node": np.array([0, 1], dtype=np.int64),
        "value": np.array([1.0, 1.0], dtype=np.float64),
        "ref": np.full((H, W), 150.0, dtype=np.float64),
        "cine": np.full((T, H, W), 150.0, dtype=np.float64),
        "cal": np.array([3.0, 12.0, 0.1], dtype=np.float64),
        "sigma": np.array(3.0, dtype=np.float64),
        "time": t,
        "phase": np.stack((t, 5.0 * t), axis=1).astype(np.float64),
    }


def _build_coronary_tree(rng, overlap=False, stenosis=False):
    """Build a 106-node, 15-branch 3D coronary tree on 1mm integer grid.

    Every branch spans distinct, non-collapsing detector regions so all 15
    branch velocity multipliers are geometrically well-conditioned.
    """
    # 15 branches in a 4-level binary hierarchy: 1 + 2 + 4 + 8 = 15 branches
    # Total edges = 105 (so N = 106 nodes)
    base_lens = np.array([7] * G_GRADED, dtype=int)
    for _ in range(12):
        i, j = rng.choice(G_GRADED, size=2, replace=False)
        if base_lens[i] > 5 and base_lens[j] < 9:
            base_lens[i] -= 1
            base_lens[j] += 1
    assert int(base_lens.sum()) == N_GRADED - 1

    parent_branch = [-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]

    # Pre-planned target spread angles for clean fan-out inside [10..69, 10..69]
    rx = float(rng.integers(35, 46))
    ry = float(rng.integers(9, 13))
    rz = 30.0
    rd = float(rng.uniform(4.7, 5.4))

    nodes = [[rx, ry, rz, rd]]
    parents = []
    groups = []
    branch_end_node = {}
    branch_end_dir = {}

    # Planned directional offsets per branch level to avoid detector-border pileups
    level_spread = {1: 0.48, 2: 0.34, 3: 0.24}
    init_angle = np.pi / 2.0 + rng.uniform(-0.14, 0.14)
    init_dz = rng.uniform(-0.12, 0.12)

    for g in range(G_GRADED):
        n_edges = int(base_lens[g])
        if g == 0:
            p_node = 0
            angle, dz, d_cur = init_angle, init_dz, rd
            lvl = 0
        else:
            pb = parent_branch[g]
            p_node = branch_end_node[pb]
            p_angle, p_dz = branch_end_dir[pb]
            is_left = (g % 2 == 1)
            lvl = 1 if g <= 2 else (2 if g <= 6 else 3)
            if overlap and g in (4, 5, 10, 11):
                # Deliberately cross sister branch in (x, y) while separating in z
                delta_ang = (0.38 if is_left else -0.38) * rng.uniform(0.85, 1.15)
                dz = 0.58 if is_left else -0.58
            else:
                sp = level_spread[lvl] * rng.uniform(0.85, 1.20)
                delta_ang = -sp if is_left else sp
                dz = np.clip(p_dz + rng.uniform(-0.20, 0.20), -0.45, 0.45)
            angle = p_angle + delta_ang
            d_parent = nodes[p_node][3]
            # Asymmetric Murray-like daughters
            d_cur = d_parent * (
                rng.uniform(0.84, 0.90) if is_left else rng.uniform(0.75, 0.83)
            )

        cur_node = p_node
        cur_x, cur_y, cur_z = nodes[cur_node][:3]
        cur_ang, cur_dz = angle, dz
        curvature = rng.uniform(-0.055, 0.055)
        if overlap and g in (4, 5, 10, 11):
            curvature = -0.10 if (g % 2 == 1) else 0.10

        stenosis_idx = (
            int(rng.integers(1, n_edges - 1))
            if (stenosis and g in (1, 2, 4, 5, 8, 12))
            else -1
        )

        used_xy = {(int(cur_x), int(cur_y))}
        for e in range(n_edges):
            step = rng.uniform(2.0, 2.5) if lvl <= 1 else rng.uniform(1.9, 2.4)
            cur_ang += curvature + rng.uniform(-0.04, 0.04)

            # Smooth steering away from outer 10-pixel margin so vessels stay clear
            if cur_x < 14.0:
                cur_ang = 0.55 * cur_ang + 0.45 * (np.pi / 4.0)
            elif cur_x > 65.0:
                cur_ang = 0.55 * cur_ang + 0.45 * (3.0 * np.pi / 4.0)
            if cur_y > 62.0:
                target = 0.15 if cur_x < 40.0 else (np.pi - 0.15)
                cur_ang = 0.5 * cur_ang + 0.5 * target
            elif cur_y < 11.0 and g > 0:
                cur_ang = 0.5 * cur_ang + 0.5 * (np.pi / 2.0)

            nx = int(np.clip(np.round(cur_x + step * np.cos(cur_ang)), 9, 70))
            ny = int(np.clip(np.round(cur_y + step * np.sin(cur_ang)), 9, 70))
            nz = int(np.clip(np.round(cur_z + step * cur_dz), 5, 55))

            # Avoid zero-length edge or repeating the same (x, y) within the branch
            if (nx, ny) in used_xy or (
                nx == int(cur_x) and ny == int(cur_y) and nz == int(cur_z)
            ):
                best_cand = None
                best_score = -1e9
                for dx in (-2, -1, 0, 1, 2):
                    for dy in (-2, -1, 0, 1, 2):
                        if dx == 0 and dy == 0:
                            continue
                        cx = int(np.clip(cur_x + dx, 9, 70))
                        cy = int(np.clip(cur_y + dy, 9, 70))
                        if (cx, cy) in used_xy:
                            continue
                        dot = dx * np.cos(cur_ang) + dy * np.sin(cur_ang)
                        dist_c = np.hypot(cx - 40.0, cy - 40.0)
                        score = dot - 0.03 * dist_c
                        if score > best_score:
                            best_score = score
                            best_cand = (cx, cy)
                if best_cand is not None:
                    nx, ny = best_cand
                else:
                    nz = int(np.clip(cur_z + (2 if cur_z < 30 else -2), 5, 55))

            used_xy.add((nx, ny))
            d_next = max(2.05, d_cur * rng.uniform(0.972, 0.992))
            d_eff = (
                max(1.25, d_next * rng.uniform(0.56, 0.70))
                if e == stenosis_idx
                else d_next
            )
            nodes.append([float(nx), float(ny), float(nz), float(d_eff)])
            parents.append(cur_node)
            groups.append(g)
            cur_node = len(nodes) - 1
            cur_x, cur_y, cur_z = float(nx), float(ny), float(nz)
            d_cur = d_next

        branch_end_node[g] = cur_node
        branch_end_dir[g] = (cur_ang, cur_dz)

    return (
        np.array(nodes, dtype=np.float64),
        np.array(parents, dtype=np.int64),
        np.array(groups, dtype=np.int64),
    )


def _rasterize_tree(
    tree,
    parent,
    H=H_GRADED,
    W=W_GRADED,
    psf_sigma=0.60,
    invisible_tips=False,
    add_dups=False,
    rng=None,
):
    """3D capsule rasterizer with nearest-node voxel ownership, z-projection, and PSF."""
    N = len(tree)
    sub = 2
    zmin = max(0, int(np.floor(tree[:, 2].min() - 4)))
    zmax = int(np.ceil(tree[:, 2].max() + 4))
    nz = (zmax - zmin) * sub
    ny = H * sub
    nx = W * sub

    best_d2 = np.full((nz, ny, nx), np.inf, dtype=np.float32)
    owner = np.full((nz, ny, nx), -1, dtype=np.int16)

    for j in range(1, N):
        p = int(parent[j - 1])
        p0 = tree[p, :3]
        p1 = tree[j, :3]
        r0 = 0.5 * tree[p, 3]
        r1 = 0.5 * tree[j, 3]
        rmax = max(r0, r1) + 0.5

        x0 = max(0, int(np.floor((min(p0[0], p1[0]) - rmax) * sub)))
        x1 = min(nx, int(np.ceil((max(p0[0], p1[0]) + rmax) * sub)) + 1)
        y0 = max(0, int(np.floor((min(p0[1], p1[1]) - rmax) * sub)))
        y1 = min(ny, int(np.ceil((max(p0[1], p1[1]) + rmax) * sub)) + 1)
        zz0 = max(0, int(np.floor((min(p0[2], p1[2]) - rmax - zmin) * sub)))
        zz1 = min(nz, int(np.ceil((max(p0[2], p1[2]) + rmax - zmin) * sub)) + 1)
        if x0 >= x1 or y0 >= y1 or zz0 >= zz1:
            continue

        xs = (np.arange(x0, x1, dtype=np.float32) + 0.5) / sub - 0.5
        ys = (np.arange(y0, y1, dtype=np.float32) + 0.5) / sub - 0.5
        zs = (np.arange(zz0, zz1, dtype=np.float32) + 0.5) / sub + zmin - 0.5

        Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
        v = (p1 - p0).astype(np.float32)
        v2 = float(np.dot(v, v))
        t = (
            (X - p0[0]) * v[0] + (Y - p0[1]) * v[1] + (Z - p0[2]) * v[2]
        ) / max(v2, 1e-6)
        t_c = np.clip(t, 0.0, 1.0)
        cx = p0[0] + t_c * v[0]
        cy = p0[1] + t_c * v[1]
        cz = p0[2] + t_c * v[2]
        d2 = (X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2
        rad = r0 + t_c * (r1 - r0)
        inside = d2 <= rad ** 2

        sub_best = best_d2[zz0:zz1, y0:y1, x0:x1]
        upd = inside & (d2 < sub_best)
        if np.any(upd):
            sub_best[upd] = d2[upd]
            sub_own = owner[zz0:zz1, y0:y1, x0:x1]
            node_id = np.where(t_c >= 0.5, j, p).astype(np.int16)
            sub_own[upd] = node_id[upd]

    leaves = sorted(set(range(N)) - set(parent.tolist()))
    hidden_nodes = set(leaves[:2]) if invisible_tips else set()

    vol_mask = owner >= 0
    z_idx, y_idx, x_idx = np.nonzero(vol_mask)
    own_vals = owner[z_idx, y_idx, x_idx]
    pflat = (y_idx // sub) * W + (x_idx // sub)

    raw_R = csr_matrix(
        (np.full(len(own_vals), 1.0 / (sub ** 3), dtype=np.float64), (pflat, own_vals)),
        shape=(H * W, N),
    )

    pixels_list, nodes_list, vals_list = [], [], []
    for j in range(N):
        if j in hidden_nodes:
            continue
        col = raw_R[:, j].toarray().reshape(H, W)
        if col.max() <= 0.0:
            continue
        blurred = gaussian_filter(col, sigma=psf_sigma, mode="constant", cval=0.0)
        ys_n, xs_n = np.nonzero(blurred > 1e-4)
        if len(ys_n) == 0:
            continue
        pixels_list.append((ys_n * W + xs_n).astype(np.int64))
        nodes_list.append(np.full(len(ys_n), j, dtype=np.int64))
        vals_list.append(blurred[ys_n, xs_n].astype(np.float64))

    pixel = np.concatenate(pixels_list)
    node = np.concatenate(nodes_list)
    value = np.concatenate(vals_list)

    if add_dups and rng is not None and len(pixel) > 50:
        idx = rng.choice(len(pixel), size=40, replace=False)
        frac = rng.uniform(0.25, 0.75, size=40)
        v_orig = value[idx].copy()
        value[idx] = v_orig * frac
        pixel = np.concatenate([pixel, pixel[idx]])
        node = np.concatenate([node, node[idx]])
        value = np.concatenate([value, v_orig * (1.0 - frac)])

    return pixel, node, value


def _build_reference(rng, H=H_GRADED, W=W_GRADED, dark_ref=False, strong_ribs=False):
    """Synthesize contrast-free chest radiograph with bone, texture & stationary wire."""
    y, x = np.indices((H, W), dtype=np.float64)
    u = 2.0 * x / (W - 1) - 1.0
    v = 2.0 * y / (H - 1) - 1.0

    base = rng.uniform(116.0, 130.0) if dark_ref else rng.uniform(152.0, 174.0)
    ang = rng.uniform(-0.35, 0.35)
    u_r = u * np.cos(ang) - v * np.sin(ang)
    v_r = u * np.sin(ang) + v * np.cos(ang)

    bg = (
        base
        + rng.uniform(18.0, 26.0)
        * np.exp(-((u_r + rng.uniform(-0.22, 0.22)) / 0.52) ** 2)
        - rng.uniform(14.0, 22.0) * np.tanh(2.1 * (v_r - rng.uniform(0.28, 0.44)))
    )

    rib_amp = rng.uniform(22.0, 30.0) if strong_ribs else rng.uniform(13.0, 20.0)
    rib_freq = rng.uniform(4.2, 5.8)
    rib_phase = rng.uniform(0.0, 2.0 * np.pi)
    rib_curve = v + 0.22 * (u ** 2) + rng.uniform(-0.14, 0.14) * u
    bg += rib_amp * np.sin(rib_freq * np.pi * rib_curve + rib_phase) * (
        0.65 + 0.35 * np.cos(1.3 * u)
    )

    tex1 = gaussian_filter(rng.normal(0.0, 1.0, (H, W)), sigma=1.6)
    tex2 = gaussian_filter(rng.normal(0.0, 1.0, (H, W)), sigma=3.4)
    tex1 *= rng.uniform(10.0, 14.5) / max(tex1.std(), 1e-6)
    tex2 *= rng.uniform(8.5, 13.0) / max(tex2.std(), 1e-6)
    bg += tex1 + tex2

    # Stationary instrumentation baked into ref (moves with anatomy warp)
    if rng.random() < 0.70 or strong_ribs:
        cx = rng.uniform(14.0, 66.0)
        cy = rng.uniform(14.0, 66.0)
        th = rng.uniform(0.0, np.pi)
        dx = x - cx
        dy = y - cy
        s_along = dx * np.cos(th) + dy * np.sin(th)
        d_perp = np.abs(dx * np.sin(th) - dy * np.cos(th) + 0.012 * (s_along ** 2))
        w_inst = rng.uniform(0.9, 1.35)
        bg -= rng.uniform(16.0, 28.0) * np.exp(-0.5 * (d_perp / w_inst) ** 2)

    return np.clip(bg, 72.0, 232.0).astype(np.float64)


def _generate_scatter(rng, T, H, W, target_rms):
    """Smooth spatiotemporally correlated bidirectional scatter field."""
    y, x = np.indices((H, W), dtype=np.float64)
    u = 2.0 * x / (W - 1) - 1.0
    v = 2.0 * y / (H - 1) - 1.0

    # Smooth low-order 2D spatial basis (Chebyshev / cosine modes, wavelength >= 40 px)
    modes = [
        np.ones_like(u),
        u,
        v,
        u * v,
        2.0 * u ** 2 - 1.0,
        2.0 * v ** 2 - 1.0,
        np.cos(0.5 * np.pi * u) * np.cos(0.5 * np.pi * v),
        np.sin(0.5 * np.pi * u) * v,
        u * np.sin(0.5 * np.pi * v),
    ]
    modes = np.stack(modes, axis=0)  # (M, H, W)
    M = len(modes)

    # Smoothly correlated temporal trajectories for each spatial mode
    t_norm = np.linspace(-1.0, 1.0, T)
    coeffs = np.zeros((T, M), dtype=np.float64)
    for m in range(M):
        raw = rng.normal(0.0, 1.0, T)
        smooth = gaussian_filter(raw, sigma=rng.uniform(2.5, 4.5), mode="nearest")
        trend = rng.normal(0.0, 0.8) + rng.normal(0.0, 0.6) * t_norm
        weight = 1.0 if m < 4 else 0.55
        coeffs[:, m] = weight * (smooth + trend)

    scatter = np.tensordot(coeffs, modes, axes=([1], [0]))  # (T, H, W)
    cur_rms = float(np.sqrt(np.mean(scatter ** 2)))
    if cur_rms > 1e-8:
        scatter *= target_rms / cur_rms
    return scatter


def _generate_devices(rng, T, H, W, phase, n_devices, depth_range):
    """Superposed moving dark linear/curved device shadows crossing the tree."""
    y, x = np.indices((H, W), dtype=np.float64)
    shadow = np.zeros((T, H, W), dtype=np.float64)
    s_grid = np.linspace(0.0, 1.0, 65)
    resp = phase[:, 0]
    card = phase[:, 1]
    t_lin = np.linspace(0.0, 1.0, T)

    for _ in range(n_devices):
        # Unrestricted orientation; anchor curve midpoint inside central vessel region
        ang = rng.uniform(0.0, np.pi)
        dir_x, dir_y = np.cos(ang), np.sin(ang)
        perp_x, perp_y = -dir_y, dir_x

        mid_x = rng.uniform(22.0, 58.0)
        mid_y = rng.uniform(22.0, 58.0)
        crosses_whole = rng.random() < 0.55
        half_len0 = 62.0
        half_len1 = 62.0 if crosses_whole else rng.uniform(10.0, 28.0)
        bend = rng.uniform(-11.0, 11.0)

        p0_base = np.array([mid_x - half_len0 * dir_x, mid_y - half_len0 * dir_y])
        p2_base = np.array([mid_x + half_len1 * dir_x, mid_y + half_len1 * dir_y])
        p1_base = np.array([mid_x + bend * perp_x, mid_y + bend * perp_y])

        width = rng.uniform(0.80, 1.45)
        depth = rng.uniform(*depth_range)

        # Smooth device motion (respiratory + cardiac + slow drift)
        r_amp = rng.uniform(0.6, 1.8, size=2)
        c_amp = rng.uniform(0.5, 1.6, size=2)
        r_phi = rng.uniform(0.0, 2.0 * np.pi, size=2)
        c_phi = rng.uniform(0.0, 2.0 * np.pi, size=2)
        drift = rng.uniform(-3.0, 3.0, size=2)
        bend_amp = rng.uniform(-3.0, 3.0)

        for fr in range(T):
            disp = (
                r_amp * np.cos(resp[fr] + r_phi)
                + c_amp * np.cos(card[fr] + c_phi)
                + drift * t_lin[fr]
            )
            p0 = p0_base + disp
            p2 = p2_base + disp
            p1 = p1_base + disp + bend_amp * np.sin(card[fr]) * np.array([perp_x, perp_y])

            # Quadratic Bezier polyline samples
            one_m = 1.0 - s_grid
            cx = (one_m ** 2) * p0[0] + 2.0 * one_m * s_grid * p1[0] + (s_grid ** 2) * p2[0]
            cy = (one_m ** 2) * p0[1] + 2.0 * one_m * s_grid * p1[1] + (s_grid ** 2) * p2[1]

            # Approximate minimum distance from each pixel to sampled Bezier curve
            # Compute distance to segment midpoints / dense samples (step ~ 1.5 px -> accurate to < 0.05 px)
            dx = x[:, :, None] - cx[None, None, :]
            dy = y[:, :, None] - cy[None, None, :]
            d2 = dx * dx + dy * dy
            idx_min = np.argmin(d2, axis=2)
            d2_min = np.take_along_axis(d2, idx_min[:, :, None], axis=2)[:, :, 0]

            prof = depth * np.exp(-0.5 * d2_min / (width * width))
            if not crosses_whole:
                # Smooth taper near the endpoint inside FOV (s -> 1)
                s_near = s_grid[idx_min]
                taper = np.clip((1.0 - s_near) / 0.14, 0.0, 1.0)
                taper = taper * taper * (3.0 - 2.0 * taper)
                prof *= taper

            shadow[fr] += prof

    return shadow


def generate_study(regime_idx, study_idx):
    """Deterministically generate one graded study and its hidden ground truth."""
    spec = REGIME_SPECS[regime_idx]
    seed = 205000 + regime_idx * 100 + study_idx
    rng = np.random.default_rng(seed)

    tree, parent, group = _build_coronary_tree(
        rng, overlap=spec["overlap"], stenosis=spec["stenosis"]
    )
    pixel, node, value = _rasterize_tree(
        tree,
        parent,
        H=H_GRADED,
        W=W_GRADED,
        psf_sigma=float(rng.uniform(0.55, 0.68)),
        invisible_tips=spec["invisible_tips"],
        add_dups=spec["add_dups"],
        rng=rng,
    )
    ref = _build_reference(
        rng,
        H=H_GRADED,
        W=W_GRADED,
        dark_ref=spec["dark_ref"],
        strong_ribs=spec["strong_ribs"],
    )

    t0_acq = float(rng.uniform(*spec["time_start"]))
    dur = float(rng.uniform(*spec["duration"]))
    # Slight non-uniformity allowed, strictly increasing
    dt_base = dur / (T_GRADED - 1)
    t_steps = dt_base * rng.uniform(0.95, 1.05, size=T_GRADED - 1)
    t_steps *= dur / t_steps.sum()
    t = np.concatenate([[t0_acq], t0_acq + np.cumsum(t_steps)]).astype(np.float64)

    # Synchronized respiratory and cardiac phases with arbitrary offsets
    omega_r = float(rng.uniform(2.0, 3.0))
    omega_c = float(rng.uniform(7.2, 10.2))
    phi_r0 = float(rng.uniform(0.0, 2.0 * np.pi))
    phi_c0 = float(rng.uniform(0.0, 2.0 * np.pi))
    resp = phi_r0 + omega_r * t
    card = phi_c0 + omega_c * t
    phase = np.stack([resp, card], axis=1).astype(np.float64)

    # Calibration and transport state q
    alpha = float(rng.uniform(*spec["alpha_range"]))
    spread = float(rng.uniform(*spec["spread_range"]))
    q_branches = np.clip(
        np.exp(rng.normal(0.0, spec["q_log_sd"], size=G_GRADED)), 0.45, 1.92
    )
    start = float(rng.uniform(*spec["start_range"]))
    beta = float(rng.uniform(*spec["beta_range"]))
    gain = float(rng.uniform(*spec["gain_range"]))
    q = np.concatenate([q_branches, [start, beta, gain]]).astype(np.float64)

    # Choose velocity scale speed so distal transit time lands nicely inside ~45-62% of duration
    # Compute unit-speed tree transit times first
    tmp_cal = np.array([alpha, 1.0, spread], dtype=np.float64)
    tmp_c = {
        "tree": tree,
        "parent": parent,
        "group": group,
        "cal": tmp_cal,
        "time": t,
    }
    arr_unit, _ = ref_ops.propagate(tmp_c, q)
    max_unit_travel = float(np.max(arr_unit - start))
    target_max_travel = float(rng.uniform(0.46, 0.62) * dur)
    speed = float(np.clip(max_unit_travel / max(target_max_travel, 0.2), 18.0, 75.0))
    cal = np.array([alpha, speed, spread], dtype=np.float64)

    # Anatomy warp: translation follows resp fundamental; non-translation dominated by 2nd harmonic
    warp = np.zeros((T_GRADED, 2, 5), dtype=np.float64)
    w_jit = float(rng.uniform(*spec["warp_jitter"]))
    for ax in range(2):
        # Translation component (k=0)
        off0 = rng.uniform(-1.1, 1.1)
        amp0 = rng.uniform(*spec["warp_trans"])
        phi0 = rng.uniform(0.0, 2.0 * np.pi)
        warp[:, ax, 0] = off0 + amp0 * np.cos(resp + phi0) + rng.normal(0.0, w_jit, T_GRADED)
        # Non-translation components (k=1..4): 2nd harmonic dominant + smaller fundamental + offset
        for k in range(1, 5):
            offk = rng.uniform(-0.35, 0.35)
            amp2 = rng.uniform(*spec["warp_nonrigid"])
            amp1 = amp2 * rng.uniform(0.10, 0.38)
            phi2 = rng.uniform(0.0, 2.0 * np.pi)
            phi1 = rng.uniform(0.0, 2.0 * np.pi)
            warp[:, ax, k] = (
                offk
                + amp2 * np.cos(2.0 * resp + phi2)
                + amp1 * np.cos(resp + phi1)
                + rng.normal(0.0, 0.6 * w_jit, T_GRADED)
            )
    warp = np.clip(warp, -4.8, 4.8)

    # Vessel layer shift: respiratory + cardiac fundamentals + offset + jitter + abrupt jumps
    shift = np.zeros((T_GRADED, 2), dtype=np.float64)
    s_jit = float(rng.uniform(*spec["shift_jitter"]))
    for ax in range(2):
        off = rng.uniform(-1.0, 1.0)
        ar = rng.uniform(*spec["shift_resp"])
        ac = rng.uniform(*spec["shift_card"])
        pr = rng.uniform(0.0, 2.0 * np.pi)
        pc = rng.uniform(0.0, 2.0 * np.pi)
        shift[:, ax] = (
            off
            + ar * np.cos(resp + pr)
            + ac * np.cos(card + pc)
            + rng.normal(0.0, s_jit, T_GRADED)
        )

    # Abrupt short-interval vessel jumps independent of phase
    if rng.random() < spec["jump_prob"]:
        j_min, j_max = spec.get("jump_count", (1, 1))
        n_jumps = int(rng.integers(j_min, j_max + 1))
        for _ in range(n_jumps):
            j_start = int(rng.integers(2, T_GRADED - 3))
            j_len = int(rng.integers(1, 4))
            j_end = min(T_GRADED, j_start + j_len)
            j_ang = rng.uniform(0.0, 2.0 * np.pi)
            j_mag = rng.uniform(*spec["jump_amp"])
            shift[j_start:j_end, 0] += j_mag * np.sin(j_ang)
            shift[j_start:j_end, 1] += j_mag * np.cos(j_ang)
    shift = np.clip(shift, -5.8, 5.8)

    sigma = float(rng.uniform(*spec["sigma"]))

    case = {
        "ref": ref,
        "cine": np.zeros((T_GRADED, H_GRADED, W_GRADED), dtype=np.float64),
        "time": t,
        "phase": phase,
        "sigma": np.array(sigma, dtype=np.float64),
        "tree": tree,
        "parent": parent,
        "group": group,
        "cal": cal,
        "pixel": pixel,
        "node": node,
        "value": value,
    }

    bg_gt, V_gt, U_gt = ref_ops.render(case, q, warp, shift)
    clean_I = bg_gt - 0.5 * V_gt

    # Add smooth spatiotemporally correlated scatter (either sign)
    scatter = _generate_scatter(
        rng, T_GRADED, H_GRADED, W_GRADED, float(rng.uniform(*spec["scatter_rms"]))
    )
    # Subtract moving dark linear/curved device shadows
    n_dev = int(rng.integers(spec["n_devices"][0], spec["n_devices"][1] + 1))
    devices = _generate_devices(
        rng, T_GRADED, H_GRADED, W_GRADED, phase, n_dev, spec["dev_depth"]
    )

    disturbed_I = clean_I + scatter - devices
    local_sd = sigma * (128.0 / np.clip(disturbed_I, 96.0, 255.0)) ** 0.85
    noisy_cine = np.clip(
        disturbed_I + rng.normal(0.0, local_sd), 0.0, 255.0
    ).astype(np.float64)
    case["cine"] = noisy_cine

    truth = {
        "q": q,
        "warp": warp,
        "shift": shift,
        "B": bg_gt,
        "V": V_gt,
        "U": U_gt,
        "regime": spec["name"],
        "study_id": f"{spec['name']}_s{study_idx}",
    }
    return case, truth
