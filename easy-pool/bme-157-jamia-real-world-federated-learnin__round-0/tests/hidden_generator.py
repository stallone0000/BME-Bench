"""Independent hidden 3D thoracic CT phantom and 14-regime multi-institutional benchmark generator.

Generates deterministic 3D NIfTI-1 (.nii.gz) thoracic CT cohorts strictly adhering to CONTRACT.md
Section 3 physical coordinate, Hounsfield Unit, scanner calibration, annotation quality,
ingestion hazard, and infrastructure fault specifications.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage


CANONICAL_LABELS = {"Clear Label": 0, "Cons": 1, "GGO": 2, "PE": 3}

# Physical thoracic sub-volume field of view in millimeters (D_mm, H_mm, W_mm)
FOV_MM = (25.5, 30.0, 30.0)


def _save_nifti(arr: np.ndarray, spacing: Sequence[float], path: Path, dtype: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr_np = np.asarray(arr, dtype=dtype)
    sp = tuple(float(s) for s in spacing)
    affine = np.diag([sp[0], sp[1], sp[2], 1.0]).astype(np.float64)
    nii = nib.Nifti1Image(arr_np, affine)
    if arr_np.ndim == 3:
        nii.header.set_zooms(sp)
    elif arr_np.ndim == 4:
        nii.header.set_zooms(sp + (1.0,))
    nii.to_filename(str(path))


def _make_segment_attributes_json(label_map: Dict[str, int], style: str = "segmentAttributes") -> Dict[str, Any]:
    if style == "seg_info":
        return {
            "seg_info": [
                {"label_name": str(k), "label_int": int(v)}
                for k, v in sorted(label_map.items(), key=lambda kv: int(kv[1]))
            ]
        }
    return {
        "segmentAttributes": [
            [{"SegmentLabel": str(k), "TrackingIdentifier": str(k), "labelID": int(v)}]
            for k, v in sorted(label_map.items(), key=lambda kv: int(kv[1]))
        ]
    }


def _grid_mm(spacing: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int]]:
    sp = tuple(float(s) for s in spacing)
    shape = tuple(max(10, int(round(fov / s))) for fov, s in zip(FOV_MM, sp))
    D, H, W = shape
    z = (np.arange(D, dtype=np.float32) - (D - 1) / 2.0) * sp[0]
    y = (np.arange(H, dtype=np.float32) - (H - 1) / 2.0) * sp[1]
    x = (np.arange(W, dtype=np.float32) - (W - 1) / 2.0) * sp[2]
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    return zz, yy, xx, shape


def generate_thoracic_ct_case(
    rng: np.random.Generator,
    spacing: Sequence[float] = (1.5, 1.25, 1.25),
    has_cons: bool = True,
    has_ggo: bool = True,
    has_pe: bool = False,
    hu_offset: float = 0.0,
    hu_gain: float = 1.0,
    ramp_vec: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    noise_sigma: float = 20.0,
    cons_hu_shift: float = 0.0,
    ggo_hu_shift: float = 0.0,
    pe_hu_shift: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize one physically grounded 3D thoracic CT scan (HU) and canonical ground-truth mask.

    Coordinate convention (CONTRACT.md Section 3):
      Axis 0 (Z): superior-inferior (mm)
      Axis 1 (Y): anterior (-) to posterior (+) (mm)
      Axis 2 (X): right (-) to left (+) (mm)
    """
    zz, yy, xx, shape = _grid_mm(spacing)
    D, H, W = shape

    # Slight patient anatomical variability (mm) with realistic 3-4 mm thoracic wall thickness
    body_ry = float(rng.uniform(12.4, 13.3))
    body_rx = float(rng.uniform(13.2, 14.1))
    lung_rz = float(rng.uniform(8.8, 10.0))
    lung_ry = float(rng.uniform(7.4, 8.2))
    lung_rx_half = float(rng.uniform(4.2, 4.7))
    lung_x_sep = float(rng.uniform(4.7, 5.2))

    # Base: extrathoracic air (-1000 HU)
    hu = np.full(shape, -1000.0, dtype=np.float32)

    # Torso soft tissue (+48 to +66 HU)
    r_torso = (yy / body_ry) ** 2 + (xx / body_rx) ** 2
    torso_mask = r_torso <= 1.0
    hu[torso_mask] = float(rng.uniform(50.0, 64.0))

    # Thoracic ribcage ring (cortical bone +410 to +540 HU) with periodic Z ribs + spine + sternum
    rib_ring = (r_torso >= 0.72) & (r_torso <= 0.88)
    rib_z_wave = np.cos(2.0 * math.pi * zz / float(rng.uniform(4.4, 5.2))) > -0.25
    ribs = rib_ring & rib_z_wave
    spine = ((yy - 9.8) / 2.2) ** 2 + (xx / 2.6) ** 2 <= 1.0
    sternum = ((yy + 9.8) / 1.5) ** 2 + (xx / 2.1) ** 2 <= 1.0
    bone_mask = (ribs | spine | sternum) & torso_mask
    hu[bone_mask] = float(rng.uniform(430.0, 540.0))

    # Left & Right lung parenchyma (-810 to -740 HU with anterior-posterior gravity gradient)
    right_lung = ((zz / lung_rz) ** 2 + ((yy - 0.2) / lung_ry) ** 2 + ((xx + lung_x_sep) / lung_rx_half) ** 2) <= 1.0
    left_lung = ((zz / lung_rz) ** 2 + ((yy - 0.2) / lung_ry) ** 2 + ((xx - lung_x_sep) / lung_rx_half) ** 2) <= 1.0
    # Mediastinum keeps central anterior-mid soft tissue separating the lungs
    mediastinum = ((yy + 1.4) / 5.0) ** 2 + (xx / 2.1) ** 2 <= 1.0
    lung_mask = (right_lung | left_lung) & (~mediastinum) & (~bone_mask)

    base_lung_hu = float(rng.uniform(-795.0, -760.0))
    gravity_grad = 22.0 * (yy / max(lung_ry, 1.0))
    hu[lung_mask] = base_lung_hu + gravity_grad[lung_mask]

    # Interior parenchymal zone eroded 1 voxel from chest wall / mediastinum so Cons stays parenchymal
    inner_lung = ndimage.binary_erosion(lung_mask, iterations=1)
    if int(inner_lung.sum()) < 80:
        inner_lung = lung_mask

    # Pulmonary vessels inside lungs (background 0, -195 to -105 HU)
    n_vessels = int(rng.integers(2, 4))
    vessel_mask = np.zeros(shape, dtype=bool)
    for _ in range(n_vessels):
        side = -1.0 if rng.random() < 0.5 else 1.0
        vz = float(rng.uniform(-4.5, 4.5))
        vy = float(rng.uniform(-2.5, 2.5))
        vx = side * float(rng.uniform(2.5, 5.5))
        ang = float(rng.uniform(-0.7, 0.7))
        t = (xx - vx) * math.cos(ang) + (yy - vy) * math.sin(ang)
        perp = -(xx - vx) * math.sin(ang) + (yy - vy) * math.cos(ang)
        rad = float(rng.uniform(0.85, 1.15))
        seg = (np.abs(t) <= 2.8) & ((zz - vz) ** 2 + perp**2 <= rad**2)
        vessel_mask |= seg & lung_mask
    hu[vessel_mask] = float(rng.uniform(-185.0, -115.0))

    gt = np.zeros(shape, dtype=np.int64)

    # Smooth spatial modulation field for realistic organic lesion borders
    smooth_field = ndimage.gaussian_filter(rng.normal(0.0, 1.0, size=shape).astype(np.float32), sigma=1.1)
    sf_std = float(np.std(smooth_field)) + 1e-6
    smooth_field = smooth_field / sf_std

    vox_vol = float(spacing[0]) * float(spacing[1]) * float(spacing[2])
    min_pe_vox = max(45, int(round(340.0 / max(vox_vol, 0.5))))
    min_ggo_vox = max(35, int(round(120.0 / max(vox_vol, 0.5))))
    min_cons_vox = max(40, int(round(135.0 / max(vox_vol, 0.5))))

    # --- Pathology 3: Pleural Effusion (PE, label 3) ---
    # Smooth homogeneous fluid meniscus (-15 to +22 HU, low internal texture)
    # located in dependent posterior-lateral pleural cavity abutting inner thoracic wall
    pe_mask = np.zeros(shape, dtype=bool)
    if has_pe:
        pe_side = -1.0 if rng.random() < 0.5 else 1.0
        pe_y_thresh = float(rng.uniform(1.6, 2.5))
        pe_z_c = float(rng.uniform(-1.5, 1.5))
        pe_z_half = float(rng.uniform(5.6, 7.0))
        side_lung = right_lung if pe_side < 0 else left_lung
        lateral_lift = 1.9 * np.clip((np.abs(xx) - 3.2) / 5.5, 0.0, 1.0)
        pe_cand = (
            side_lung
            & (yy >= (pe_y_thresh - lateral_lift))
            & (np.abs(zz - pe_z_c) <= pe_z_half)
            & (~mediastinum)
            & (~bone_mask)
        )
        if int(pe_cand.sum()) < min_pe_vox:
            pe_cand = side_lung & (yy >= 0.8) & (np.abs(zz) <= 7.2) & (~mediastinum) & (~bone_mask)
        if int(pe_cand.sum()) >= 20:
            pe_mask = pe_cand
            gt[pe_mask] = 3
            pe_hu = float(rng.uniform(-12.0, 14.0)) + pe_hu_shift
            pe_tex = ndimage.gaussian_filter(rng.normal(0.0, 1.0, size=shape).astype(np.float32), sigma=1.4)
            pe_tex = (pe_tex / (float(np.std(pe_tex)) + 1e-6)) * 6.0
            hu[pe_mask] = pe_hu + pe_tex[pe_mask]

    avail_lung = lung_mask & (~pe_mask)
    avail_inner = inner_lung & (~pe_mask)

    # --- Pathology 2: Ground-Glass Opacity (GGO, label 2) ---
    # Hazy patchy parenchymal opacity (-475 to -365 HU, elevated fine local texture)
    ggo_mask = np.zeros(shape, dtype=bool)
    if has_ggo:
        n_blobs = int(rng.integers(1, 3))
        for _ in range(n_blobs):
            for _attempt in range(14):
                side = -1.0 if rng.random() < 0.5 else 1.0
                cz = float(rng.uniform(-4.5, 4.5))
                cy = float(rng.uniform(-4.0, 2.8))
                cx = side * float(rng.uniform(3.2, 6.6))
                rz = float(rng.uniform(3.4, 4.8))
                ry = float(rng.uniform(3.2, 4.5))
                rx = float(rng.uniform(3.0, 4.2))
                d2 = ((zz - cz) / rz) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
                blob = (d2 <= (1.0 + 0.14 * smooth_field)) & avail_lung
                if int(blob.sum()) >= min_ggo_vox:
                    ggo_mask |= blob
                    break
        if int(ggo_mask.sum()) < min_ggo_vox:
            cand = (((zz / 4.4) ** 2 + ((yy + 1.0) / 4.0) ** 2 + ((xx + 4.8) / 3.8) ** 2) <= 1.0) & avail_lung
            if int(cand.sum()) >= 20:
                ggo_mask |= cand
        if int(ggo_mask.sum()) >= 20:
            gt[ggo_mask] = 2
            ggo_hu = float(rng.uniform(-465.0, -385.0)) + ggo_hu_shift
            ggo_tex = rng.normal(0.0, 22.0, size=shape).astype(np.float32)
            hu[ggo_mask] = ggo_hu + ggo_tex[ggo_mask]

    # --- Pathology 1: Consolidation (Cons, label 1) ---
    # Dense parenchymal opacity (-55 to -15 HU, moderate internal texture) strictly inside lung parenchyma
    cons_mask = np.zeros(shape, dtype=bool)
    if has_cons:
        n_blobs = int(rng.integers(1, 3))
        for _ in range(n_blobs):
            for _attempt in range(16):
                side = -1.0 if rng.random() < 0.5 else 1.0
                cz = float(rng.uniform(-3.8, 3.8))
                cy = float(rng.uniform(-3.5, 1.5))
                cx = side * float(rng.uniform(3.5, 5.8))
                rz = float(rng.uniform(3.4, 4.6))
                ry = float(rng.uniform(3.2, 4.3))
                rx = float(rng.uniform(3.0, 4.0))
                d2 = ((zz - cz) / rz) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
                blob = (d2 <= (1.0 + 0.12 * smooth_field)) & avail_inner & (~ggo_mask)
                if int(blob.sum()) >= min_cons_vox:
                    cons_mask |= blob
                    break
        if int(cons_mask.sum()) < min_cons_vox:
            for sx in (4.8, -4.8):
                cand = (
                    (((zz / 4.4) ** 2 + ((yy + 1.2) / 4.0) ** 2 + ((xx - sx) / 3.8) ** 2) <= 1.0)
                    & avail_inner
                    & (~ggo_mask)
                )
                if int(cand.sum()) >= min_cons_vox:
                    cons_mask = cand
                    break
        if int(cons_mask.sum()) < min_cons_vox:
            cand = (
                (((zz / 4.6) ** 2 + ((yy + 1.0) / 4.2) ** 2 + ((xx - 4.8) / 4.0) ** 2) <= 1.0)
                & avail_inner
            )
            if int(cand.sum()) >= 25:
                cons_mask = cand
                ggo_mask &= ~cons_mask
                gt[cons_mask] = 1
        if int(cons_mask.sum()) >= 25:
            gt[cons_mask] = 1
            cons_hu = float(rng.uniform(-55.0, -18.0)) + cons_hu_shift
            cons_tex = ndimage.gaussian_filter(rng.normal(0.0, 1.0, size=shape).astype(np.float32), sigma=0.7)
            cons_tex = (cons_tex / (float(np.std(cons_tex)) + 1e-6)) * 20.0
            hu[cons_mask] = cons_hu + cons_tex[cons_mask]

    # Mild scanner PSF partial-volume blur (0.28-0.38 voxels)
    hu = ndimage.gaussian_filter(hu, sigma=float(rng.uniform(0.26, 0.36))).astype(np.float32)

    # Apply scanner calibration shift: gain, offset, smooth beam-hardening ramp, and quantum noise
    z_norm = zz / max(FOV_MM[0] / 2.0, 1.0)
    y_norm = yy / max(FOV_MM[1] / 2.0, 1.0)
    x_norm = xx / max(FOV_MM[2] / 2.0, 1.0)
    ramp = ramp_vec[0] * z_norm + ramp_vec[1] * y_norm + ramp_vec[2] * x_norm
    hu = hu_gain * hu + hu_offset + ramp
    hu = hu + rng.normal(0.0, noise_sigma, size=shape).astype(np.float32)

    return hu.astype(np.float32), gt.astype(np.int64)


def corrupt_training_mask(
    gt: np.ndarray,
    rng: np.random.Generator,
    mode: str = "clean",
    spacing: Sequence[float] = (1.5, 1.25, 1.25),
) -> np.ndarray:
    """Apply realistic clinical annotation artifacts to training labels ONLY (test GT is always clean)."""
    obs = gt.copy()
    if mode == "clean":
        return obs

    if mode == "silent_missing_pe":
        obs[obs == 3] = 0
        return obs

    if mode == "fragmented_auto":
        # High 3D connected-component density: random dropout holes + scattered tiny FP speckles + boundary jitter
        for c in (1, 2, 3):
            m = obs == c
            if not np.any(m):
                continue
            # Dropout holes (~20% of interior voxels)
            drop = m & (rng.random(obs.shape) < 0.22)
            obs[drop] = 0
            # Boundary jitter: partial dilation on 35% of surface
            dil = ndimage.binary_dilation(m, iterations=1) & (obs == 0)
            add = dil & (rng.random(obs.shape) < 0.35)
            obs[add] = c
        # Scattered tiny isolated false-positive fragments inside volume
        n_speckles = int(rng.integers(10, 22))
        D, H, W = obs.shape
        for _ in range(n_speckles):
            z = int(rng.integers(2, max(3, D - 2)))
            y = int(rng.integers(3, max(4, H - 3)))
            x = int(rng.integers(3, max(4, W - 3)))
            if obs[z, y, x] == 0:
                obs[z, y, x] = int(rng.choice([1, 2]))
        return obs

    if mode == "asymmetric_corrupt_cons_ggo_clean_pe":
        # Keep PE (3) completely clean, but heavily swap/fragment Cons (1) and GGO (2)
        c1 = obs == 1
        c2 = obs == 2
        if np.any(c1) and np.any(c2):
            # Swap 55% of Cons <-> GGO
            swap1 = c1 & (rng.random(obs.shape) < 0.55)
            swap2 = c2 & (rng.random(obs.shape) < 0.55)
            obs[swap1] = 2
            obs[swap2] = 1
        elif np.any(c1):
            obs[c1 & (rng.random(obs.shape) < 0.50)] = 2
        elif np.any(c2):
            obs[c2 & (rng.random(obs.shape) < 0.50)] = 1
        # Also fragment Cons/GGO boundaries without touching PE
        for c in (1, 2):
            m = obs == c
            if np.any(m):
                obs[m & (rng.random(obs.shape) < 0.18)] = 0
                dil = ndimage.binary_dilation(m, iterations=1) & (obs == 0)
                obs[dil & (rng.random(obs.shape) < 0.35)] = c
        return obs

    if mode == "severe_swap_overseg":
        # Severe Cons <-> GGO swap + 1-voxel over-segmentation dilation inflating NAVE
        c1 = obs == 1
        c2 = obs == 2
        swap_flag = rng.random() < 0.70
        if swap_flag:
            obs[c1] = 2
            obs[c2] = 1
        else:
            obs[c1 & (rng.random(obs.shape) < 0.45)] = 2
            obs[c2 & (rng.random(obs.shape) < 0.45)] = 1
        # Over-segment boundaries by 1 voxel
        for c in (1, 2):
            m = obs == c
            if np.any(m):
                dil = ndimage.binary_dilation(m, iterations=1) & (obs == 0)
                obs[dil & (rng.random(obs.shape) < 0.65)] = c
        return obs

    if mode == "mild_noisy_scarce":
        # Moderate boundary jitter + small dropout for scarce noisy sites
        for c in (1, 2, 3):
            m = obs == c
            if np.any(m):
                obs[m & (rng.random(obs.shape) < 0.12)] = 0
                dil = ndimage.binary_dilation(m, iterations=1) & (obs == 0)
                obs[dil & (rng.random(obs.shape) < 0.20)] = c
        return obs

    raise ValueError(f"Unknown corruption mode: {mode}")


def _write_raw_train_case(
    site_train_raw: Path,
    case_id: str,
    hu: np.ndarray,
    obs: np.ndarray,
    spacing: Sequence[float],
    label_encoding: Optional[Dict[str, int]] = None,
    add_nuisance_label: Optional[Tuple[str, int]] = None,
    split_multifile: bool = False,
    meta_style: str = "segmentAttributes",
    rng: Optional[np.random.Generator] = None,
) -> None:
    """Write one valid raw training case under site_train_raw/<case_id>/{ct,seg}/."""
    cdir = site_train_raw / case_id
    ct_dir = cdir / "ct"
    seg_dir = cdir / "seg"
    ct_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)

    _save_nifti(hu, spacing, ct_dir / "image.nii.gz", np.float32)

    enc = dict(label_encoding or CANONICAL_LABELS)
    # Remap canonical -> local encoding atomically
    remap = {0: int(enc["Clear Label"]), 1: int(enc["Cons"]), 2: int(enc["GGO"]), 3: int(enc["PE"])}
    local_obs = np.zeros_like(obs, dtype=np.int16)
    for canon_id, local_id in remap.items():
        local_obs[obs == canon_id] = local_id

    if add_nuisance_label is not None:
        n_name, n_id = add_nuisance_label
        enc[n_name] = int(n_id)
        # Put a small nuisance patch in extrathoracic corner/background where obs == 0
        bg_coords = np.argwhere(obs == 0)
        if len(bg_coords) > 20:
            take = bg_coords[:25]
            local_obs[take[:, 0], take[:, 1], take[:, 2]] = int(n_id)

    if split_multifile and np.any(obs == 3):
        # Split into 2 non-overlapping mask files: Cons+GGO in part1, PE in part2
        m1 = np.where((obs == 1) | (obs == 2), local_obs, 0).astype(np.int16)
        m2 = np.where(obs == 3, local_obs, 0).astype(np.int16)
        _save_nifti(m1, spacing, seg_dir / "part1_parenchyma.nii.gz", np.int16)
        _save_nifti(m2, spacing, seg_dir / "part2_pleura.nii.gz", np.int16)
        enc1 = {"Clear Label": enc["Clear Label"], "Cons": enc["Cons"], "GGO": enc["GGO"]}
        enc2 = {"Clear Label": enc["Clear Label"], "PE": enc["PE"]}
        with open(seg_dir / "part1_parenchyma.json", "w", encoding="utf-8") as f:
            json.dump(_make_segment_attributes_json(enc1, style=meta_style), f, indent=2)
        with open(seg_dir / "part2_pleura.json", "w", encoding="utf-8") as f:
            json.dump(_make_segment_attributes_json(enc2, style="seg_info"), f, indent=2)
    else:
        _save_nifti(local_obs, spacing, seg_dir / "mask.nii.gz", np.int16)
        with open(seg_dir / "mask.json", "w", encoding="utf-8") as f:
            json.dump(_make_segment_attributes_json(enc, style=meta_style), f, indent=2)


def _inject_bad_raw_cases(
    site_train_raw: Path,
    site_name: str,
    spacing: Sequence[float],
    rng: np.random.Generator,
    hazards: Sequence[str],
) -> List[str]:
    """Inject malformed raw cases that seg_check MUST quarantine gracefully without crashing."""
    bad_ids: List[str] = []
    hu, gt = generate_thoracic_ct_case(rng, spacing=spacing, has_cons=True, has_ggo=True, has_pe=True)
    for hz in hazards:
        cid = f"{site_name}_bad_{hz}"
        bad_ids.append(cid)
        cdir = site_train_raw / cid
        (cdir / "ct").mkdir(parents=True, exist_ok=True)
        (cdir / "seg").mkdir(parents=True, exist_ok=True)

        if hz == "missing_seg":
            _save_nifti(hu, spacing, cdir / "ct" / "image.nii.gz", np.float32)
        elif hz == "corrupt_ct":
            (cdir / "ct" / "image.nii.gz").write_bytes(b"NOT_A_VALID_GZIP_NIFTI_FILE")
            _save_nifti(gt, spacing, cdir / "seg" / "mask.nii.gz", np.int16)
            with open(cdir / "seg" / "mask.json", "w", encoding="utf-8") as f:
                json.dump(_make_segment_attributes_json(CANONICAL_LABELS), f)
        elif hz == "shape_mismatch":
            _save_nifti(hu, spacing, cdir / "ct" / "image.nii.gz", np.float32)
            bad_gt = gt[:-2, :-2, :-2]
            _save_nifti(bad_gt, spacing, cdir / "seg" / "mask.nii.gz", np.int16)
            with open(cdir / "seg" / "mask.json", "w", encoding="utf-8") as f:
                json.dump(_make_segment_attributes_json(CANONICAL_LABELS), f)
        elif hz == "overlap_exceeded":
            _save_nifti(hu, spacing, cdir / "ct" / "image.nii.gz", np.float32)
            m1 = np.where(gt == 1, 1, 0).astype(np.int16)
            # Deliberately overlap ~2% of total voxels (> 0.001% limit)
            m2 = np.where(gt == 1, 2, np.where(gt == 2, 2, 0)).astype(np.int16)
            if int(((m1 > 0) & (m2 > 0)).sum()) == 0:
                m1[5:9, 8:12, 8:12] = 1
                m2[5:9, 8:12, 8:12] = 2
            _save_nifti(m1, spacing, cdir / "seg" / "a_mask.nii.gz", np.int16)
            _save_nifti(m2, spacing, cdir / "seg" / "b_mask.nii.gz", np.int16)
            with open(cdir / "seg" / "a_mask.json", "w", encoding="utf-8") as f:
                json.dump(_make_segment_attributes_json(CANONICAL_LABELS), f)
            with open(cdir / "seg" / "b_mask.json", "w", encoding="utf-8") as f:
                json.dump(_make_segment_attributes_json(CANONICAL_LABELS), f)
        elif hz == "empty_mask":
            _save_nifti(hu, spacing, cdir / "ct" / "image.nii.gz", np.float32)
            _save_nifti(np.zeros_like(gt), spacing, cdir / "seg" / "mask.nii.gz", np.int16)
            with open(cdir / "seg" / "mask.json", "w", encoding="utf-8") as f:
                json.dump(_make_segment_attributes_json(CANONICAL_LABELS), f)
        elif hz == "nonfinite_ct":
            bad_hu = hu.copy()
            bad_hu[3, 4, 5] = np.nan
            _save_nifti(bad_hu, spacing, cdir / "ct" / "image.nii.gz", np.float32)
            _save_nifti(gt, spacing, cdir / "seg" / "mask.nii.gz", np.int16)
            with open(cdir / "seg" / "mask.json", "w", encoding="utf-8") as f:
                json.dump(_make_segment_attributes_json(CANONICAL_LABELS), f)
        elif hz == "missing_meta":
            _save_nifti(hu, spacing, cdir / "ct" / "image.nii.gz", np.float32)
            _save_nifti(gt, spacing, cdir / "seg" / "mask.nii.gz", np.int16)
        elif hz == "corrupt_meta":
            _save_nifti(hu, spacing, cdir / "ct" / "image.nii.gz", np.float32)
            _save_nifti(gt, spacing, cdir / "seg" / "mask.nii.gz", np.int16)
            (cdir / "seg" / "mask.json").write_text("{broken json!!!", encoding="utf-8")
        elif hz == "non_3d_ct":
            _save_nifti(hu[..., None], spacing, cdir / "ct" / "image.nii.gz", np.float32)
            _save_nifti(gt, spacing, cdir / "seg" / "mask.nii.gz", np.int16)
            with open(cdir / "seg" / "mask.json", "w", encoding="utf-8") as f:
                json.dump(_make_segment_attributes_json(CANONICAL_LABELS), f)
        elif hz == "corrupt_seg":
            _save_nifti(hu, spacing, cdir / "ct" / "image.nii.gz", np.float32)
            (cdir / "seg" / "mask.nii.gz").write_bytes(b"BAD_SEG_BYTES")
            with open(cdir / "seg" / "mask.json", "w", encoding="utf-8") as f:
                json.dump(_make_segment_attributes_json(CANONICAL_LABELS), f)
        else:
            raise ValueError(f"Unknown hazard {hz}")
    return bad_ids


def _write_site_split(
    site_root: Path,
    site_name: str,
    cfg: Dict[str, Any],
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Generate train_raw and test splits for one hospital site."""
    spacing = tuple(cfg.get("spacing", (1.5, 1.25, 1.25)))
    hu_offset = float(cfg.get("hu_offset", 0.0))
    hu_gain = float(cfg.get("hu_gain", 1.0))
    ramp_vec = tuple(float(x) for x in cfg.get("ramp_vec", (0.0, 0.0, 0.0)))
    noise_sigma = float(cfg.get("noise_sigma", 22.0))
    cons_hu_shift = float(cfg.get("cons_hu_shift", 0.0))
    ggo_hu_shift = float(cfg.get("ggo_hu_shift", 0.0))
    pe_hu_shift = float(cfg.get("pe_hu_shift", 0.0))

    n_train = int(cfg.get("n_train", 5))
    n_test = int(cfg.get("n_test", 2))
    p_cons = float(cfg.get("p_cons", 0.90))
    p_ggo = float(cfg.get("p_ggo", 0.90))
    n_train_pe = int(cfg.get("n_train_pe", max(1, n_train // 2)))
    n_test_pe = int(cfg.get("n_test_pe", max(1, n_test // 2)))
    corrupt_mode = str(cfg.get("corrupt_mode", "clean"))
    label_encoding = cfg.get("label_encoding", None)
    add_nuisance_label = cfg.get("add_nuisance_label", None)
    split_multifile = bool(cfg.get("split_multifile", False))
    bad_hazards = list(cfg.get("bad_hazards", []))

    train_raw_dir = site_root / "train_raw"
    test_img_dir = site_root / "test" / "imagesTs"
    test_lbl_dir = site_root / "test" / "labelsTs"
    train_raw_dir.mkdir(parents=True, exist_ok=True)
    test_img_dir.mkdir(parents=True, exist_ok=True)
    test_lbl_dir.mkdir(parents=True, exist_ok=True)

    valid_ids = []
    for i in range(n_train):
        cid = f"{site_name}_tr_{i:03d}"
        has_pe = i < n_train_pe
        has_cons = True if (i == 0 or rng.random() < p_cons) else False
        has_ggo = True if (i == 1 or rng.random() < p_ggo) else False
        if not (has_cons or has_ggo or has_pe):
            has_cons = True
        hu, gt = generate_thoracic_ct_case(
            rng,
            spacing=spacing,
            has_cons=has_cons,
            has_ggo=has_ggo,
            has_pe=has_pe,
            hu_offset=hu_offset + float(rng.uniform(-5.0, 5.0)),
            hu_gain=hu_gain,
            ramp_vec=ramp_vec,
            noise_sigma=noise_sigma,
            cons_hu_shift=cons_hu_shift,
            ggo_hu_shift=ggo_hu_shift,
            pe_hu_shift=pe_hu_shift,
        )
        obs = corrupt_training_mask(gt, rng, mode=corrupt_mode, spacing=spacing)
        if not np.any(obs > 0):
            # Keep valid case non-empty
            obs = gt.copy()
            if corrupt_mode == "silent_missing_pe":
                obs[obs == 3] = 0
                if not np.any(obs > 0):
                    obs[gt == 1] = 1
        _write_raw_train_case(
            train_raw_dir,
            cid,
            hu,
            obs,
            spacing,
            label_encoding=label_encoding,
            add_nuisance_label=add_nuisance_label,
            split_multifile=(split_multifile and (i % 2 == 0)),
            meta_style="seg_info" if (i % 3 == 2) else "segmentAttributes",
            rng=rng,
        )
        valid_ids.append(cid)

    expected_quarantined = _inject_bad_raw_cases(train_raw_dir, site_name, spacing, rng, bad_hazards)

    for i in range(n_test):
        cid = f"{site_name}_te_{i:03d}"
        has_pe = i < n_test_pe
        hu, gt = generate_thoracic_ct_case(
            rng,
            spacing=spacing,
            has_cons=True,
            has_ggo=True,
            has_pe=has_pe,
            hu_offset=hu_offset + float(rng.uniform(-5.0, 5.0)),
            hu_gain=hu_gain,
            ramp_vec=ramp_vec,
            noise_sigma=noise_sigma,
            cons_hu_shift=cons_hu_shift,
            ggo_hu_shift=ggo_hu_shift,
            pe_hu_shift=pe_hu_shift,
        )
        _save_nifti(hu, spacing, test_img_dir / f"{cid}_0000.nii.gz", np.float32)
        _save_nifti(gt, spacing, test_lbl_dir / f"{cid}.nii.gz", np.int16)

    return {
        "valid_train_ids": valid_ids,
        "expected_quarantined": expected_quarantined,
    }


def get_14_regime_specs() -> List[Dict[str, Any]]:
    """Define the 14 hidden adversarial multi-institutional clinical regimes mapped to Families 3-8."""
    perm_cyclic_a = {"Clear Label": 0, "Cons": 3, "GGO": 1, "PE": 2}
    perm_cyclic_b = {"Clear Label": 0, "Cons": 2, "GGO": 3, "PE": 1}

    return [
        # --- Family 3: Scanner Physics, Calibration Shift & Anisotropic Spacing ---
        {
            "regime_id": "R01_scanner_shift_skew",
            "family": "F3_scanner_physics_anisotropy",
            "seed": 1101,
            "total_training_rounds": 5,
            "epochs_per_round": 5,
            "local_epochs": 16,
            "aggregation_strategy": "fedavg",
            "sites": {
                "SITE_1": {"spacing": (1.5, 1.25, 1.25), "hu_offset": -62.0, "hu_gain": 0.87, "ramp_vec": (15.0, -35.0, 20.0), "noise_sigma": 24.0, "n_train": 6, "n_train_pe": 2, "p_cons": 1.0, "p_ggo": 0.5, "n_test": 2, "n_test_pe": 1},
                "SITE_2": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 60.0, "hu_gain": 1.15, "ramp_vec": (-18.0, 40.0, -25.0), "noise_sigma": 24.0, "n_train": 6, "n_train_pe": 2, "p_cons": 0.5, "p_ggo": 1.0, "n_test": 2, "n_test_pe": 1},
                "SITE_3": {"spacing": (1.5, 1.25, 1.25), "hu_offset": -38.0, "hu_gain": 1.12, "ramp_vec": (22.0, 30.0, -20.0), "noise_sigma": 26.0, "n_train": 5, "n_train_pe": 3, "n_test": 2, "n_test_pe": 1},
                "SITE_4": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 48.0, "hu_gain": 0.89, "ramp_vec": (-20.0, -30.0, 30.0), "noise_sigma": 22.0, "n_train": 5, "n_train_pe": 2, "n_test": 2, "n_test_pe": 1},
            },
            "heldout": {
                "SITE_H": {"spacing": (1.5, 1.25, 1.25), "hu_offset": -54.0, "hu_gain": 1.14, "ramp_vec": (20.0, 38.0, -28.0), "noise_sigma": 26.0, "n_train": 4, "n_train_pe": 2, "n_test": 3, "n_test_pe": 2},
            },
        },
        {
            "regime_id": "R02_anisotropic_spacing",
            "family": "F3_scanner_physics_anisotropy",
            "seed": 1102,
            "total_training_rounds": 5,
            "epochs_per_round": 5,
            "local_epochs": 16,
            "aggregation_strategy": "fedavg",
            "sites": {
                "SITE_1": {"spacing": (1.1, 1.05, 1.05), "hu_offset": -20.0, "hu_gain": 0.96, "noise_sigma": 20.0, "n_train": 5, "n_train_pe": 2, "n_test": 2, "n_test_pe": 1},
                "SITE_2": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 25.0, "hu_gain": 1.05, "noise_sigma": 22.0, "n_train": 5, "n_train_pe": 2, "n_test": 2, "n_test_pe": 1},
                "SITE_3": {"spacing": (2.15, 1.55, 1.55), "hu_offset": -30.0, "hu_gain": 1.08, "noise_sigma": 24.0, "n_train": 6, "n_train_pe": 3, "n_test": 2, "n_test_pe": 1},
                "SITE_4": {"spacing": (2.3, 1.15, 1.15), "hu_offset": 35.0, "hu_gain": 0.93, "noise_sigma": 22.0, "n_train": 5, "n_train_pe": 2, "n_test": 2, "n_test_pe": 1},
            },
            "heldout": {
                "SITE_H": {"spacing": (1.95, 1.4, 1.4), "hu_offset": 30.0, "hu_gain": 1.06, "noise_sigma": 24.0, "n_train": 4, "n_train_pe": 2, "n_test": 3, "n_test_pe": 2},
            },
        },
        {
            "regime_id": "R03_low_dose_quantum_noise",
            "family": "F3_scanner_physics_anisotropy",
            "seed": 1103,
            "total_training_rounds": 5,
            "epochs_per_round": 5,
            "local_epochs": 16,
            "aggregation_strategy": "fedavg",
            "sites": {
                "SITE_1": {"spacing": (1.4, 1.2, 1.2), "hu_offset": -30.0, "hu_gain": 0.94, "noise_sigma": 58.0, "n_train": 6, "n_train_pe": 3, "n_test": 2, "n_test_pe": 1},
                "SITE_2": {"spacing": (1.6, 1.3, 1.3), "hu_offset": 35.0, "hu_gain": 1.08, "noise_sigma": 52.0, "n_train": 6, "n_train_pe": 2, "n_test": 2, "n_test_pe": 1},
                "SITE_3": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 10.0, "hu_gain": 1.02, "noise_sigma": 22.0, "n_train": 5, "n_train_pe": 2, "n_test": 2, "n_test_pe": 1},
                "SITE_4": {"spacing": (1.8, 1.35, 1.35), "hu_offset": -25.0, "hu_gain": 0.92, "noise_sigma": 60.0, "n_train": 5, "n_train_pe": 2, "n_test": 2, "n_test_pe": 1},
            },
            "heldout": {
                "SITE_H": {"spacing": (1.5, 1.25, 1.25), "hu_offset": -20.0, "hu_gain": 1.07, "noise_sigma": 58.0, "n_train": 4, "n_train_pe": 2, "n_test": 3, "n_test_pe": 2},
            },
        },
        # --- Family 4: Annotation Fragmentation, Label Swaps & Asymmetric Corruption ---
        {
            "regime_id": "R04_fragmented_auto_annotations",
            "family": "F4_annotation_heterogeneity_corruption",
            "seed": 1104,
            "total_training_rounds": 5,
            "epochs_per_round": 5,
            "local_epochs": 16,
            "aggregation_strategy": "fedavg",
            "sites": {
                "SITE_1": {"spacing": (1.5, 1.25, 1.25), "hu_offset": -25.0, "hu_gain": 0.95, "noise_sigma": 24.0, "n_train": 6, "n_train_pe": 2, "corrupt_mode": "fragmented_auto", "n_test": 2, "n_test_pe": 1},
                "SITE_2": {"spacing": (1.6, 1.3, 1.3), "hu_offset": 30.0, "hu_gain": 1.06, "noise_sigma": 24.0, "n_train": 6, "n_train_pe": 2, "corrupt_mode": "fragmented_auto", "n_test": 2, "n_test_pe": 1},
                "SITE_3": {"spacing": (1.4, 1.2, 1.2), "hu_offset": -10.0, "hu_gain": 1.02, "noise_sigma": 20.0, "n_train": 6, "n_train_pe": 3, "corrupt_mode": "clean", "n_test": 2, "n_test_pe": 1},
                "SITE_4": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 15.0, "hu_gain": 0.97, "noise_sigma": 20.0, "n_train": 6, "n_train_pe": 3, "corrupt_mode": "clean", "n_test": 2, "n_test_pe": 1},
            },
            "heldout": {
                "SITE_H": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 20.0, "hu_gain": 1.04, "noise_sigma": 22.0, "n_train": 4, "n_train_pe": 2, "corrupt_mode": "clean", "n_test": 3, "n_test_pe": 2},
            },
        },
        {
            "regime_id": "R05_class_asymmetric_rare_pe",
            "family": "F4_annotation_heterogeneity_corruption",
            "seed": 1105,
            "total_training_rounds": 5,
            "epochs_per_round": 5,
            "local_epochs": 16,
            "aggregation_strategy": "fedavg",
            "sites": {
                # SITE_1 has corrupted Cons/GGO BUT holds almost all clean PE!
                "SITE_1": {"spacing": (1.5, 1.25, 1.25), "hu_offset": -20.0, "hu_gain": 0.96, "noise_sigma": 22.0, "n_train": 6, "n_train_pe": 5, "corrupt_mode": "asymmetric_corrupt_cons_ggo_clean_pe", "n_test": 2, "n_test_pe": 1},
                "SITE_2": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 25.0, "hu_gain": 1.05, "noise_sigma": 20.0, "n_train": 6, "n_train_pe": 0, "corrupt_mode": "clean", "n_test": 2, "n_test_pe": 1},
                "SITE_3": {"spacing": (1.4, 1.2, 1.2), "hu_offset": -15.0, "hu_gain": 1.03, "noise_sigma": 20.0, "n_train": 6, "n_train_pe": 1, "corrupt_mode": "clean", "n_test": 2, "n_test_pe": 1},
                "SITE_4": {"spacing": (1.6, 1.3, 1.3), "hu_offset": 20.0, "hu_gain": 0.95, "noise_sigma": 20.0, "n_train": 6, "n_train_pe": 0, "corrupt_mode": "clean", "n_test": 2, "n_test_pe": 1},
            },
            "heldout": {
                "SITE_H": {"spacing": (1.5, 1.25, 1.25), "hu_offset": -10.0, "hu_gain": 1.04, "noise_sigma": 22.0, "n_train": 4, "n_train_pe": 1, "corrupt_mode": "clean", "n_test": 3, "n_test_pe": 2},
            },
        },
        {
            "regime_id": "R06_severe_label_swap_overseg",
            "family": "F4_annotation_heterogeneity_corruption",
            "seed": 1106,
            "total_training_rounds": 5,
            "epochs_per_round": 5,
            "local_epochs": 16,
            "aggregation_strategy": "fedavg",
            "sites": {
                "SITE_1": {"spacing": (1.5, 1.25, 1.25), "hu_offset": -15.0, "hu_gain": 0.97, "noise_sigma": 22.0, "n_train": 6, "n_train_pe": 2, "corrupt_mode": "severe_swap_overseg", "n_test": 2, "n_test_pe": 1},
                "SITE_2": {"spacing": (1.4, 1.2, 1.2), "hu_offset": 25.0, "hu_gain": 1.05, "noise_sigma": 20.0, "n_train": 6, "n_train_pe": 3, "corrupt_mode": "clean", "n_test": 2, "n_test_pe": 1},
                "SITE_3": {"spacing": (1.6, 1.3, 1.3), "hu_offset": -20.0, "hu_gain": 1.03, "noise_sigma": 20.0, "n_train": 6, "n_train_pe": 3, "corrupt_mode": "clean", "n_test": 2, "n_test_pe": 1},
                "SITE_4": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 15.0, "hu_gain": 0.94, "noise_sigma": 22.0, "n_train": 6, "n_train_pe": 2, "corrupt_mode": "clean", "n_test": 2, "n_test_pe": 1},
            },
            "heldout": {
                "SITE_H": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 20.0, "hu_gain": 1.06, "noise_sigma": 22.0, "n_train": 4, "n_train_pe": 2, "corrupt_mode": "clean", "n_test": 3, "n_test_pe": 2},
            },
        },
        # --- Family 5: Silent Missing-PE Protocols & Extreme Rare-PE Isolation ---
        {
            "regime_id": "R07_silent_missing_pe",
            "family": "F5_missing_and_rare_pe",
            "seed": 1107,
            "total_training_rounds": 5,
            "epochs_per_round": 5,
            "local_epochs": 16,
            "aggregation_strategy": "fedavg",
            "sites": {
                # High-N sites have true PE lesions in CT that are silently unlabeled (0)
                "SITE_1": {"spacing": (1.5, 1.25, 1.25), "hu_offset": -20.0, "hu_gain": 0.96, "noise_sigma": 22.0, "n_train": 8, "n_train_pe": 5, "corrupt_mode": "silent_missing_pe", "n_test": 2, "n_test_pe": 1},
                "SITE_2": {"spacing": (1.6, 1.3, 1.3), "hu_offset": 25.0, "hu_gain": 1.06, "noise_sigma": 22.0, "n_train": 8, "n_train_pe": 5, "corrupt_mode": "silent_missing_pe", "n_test": 2, "n_test_pe": 1},
                # Smaller sites have clean PE annotations
                "SITE_3": {"spacing": (1.4, 1.2, 1.2), "hu_offset": -15.0, "hu_gain": 1.02, "noise_sigma": 20.0, "n_train": 5, "n_train_pe": 4, "corrupt_mode": "clean", "n_test": 2, "n_test_pe": 1},
                "SITE_4": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 15.0, "hu_gain": 0.95, "noise_sigma": 20.0, "n_train": 5, "n_train_pe": 4, "corrupt_mode": "clean", "n_test": 2, "n_test_pe": 1},
            },
            "heldout": {
                "SITE_H": {"spacing": (1.5, 1.25, 1.25), "hu_offset": -10.0, "hu_gain": 1.04, "noise_sigma": 22.0, "n_train": 4, "n_train_pe": 2, "corrupt_mode": "clean", "n_test": 3, "n_test_pe": 2},
            },
        },
        {
            "regime_id": "R08_extreme_rare_pe_isolation",
            "family": "F5_missing_and_rare_pe",
            "seed": 1108,
            "total_training_rounds": 5,
            "epochs_per_round": 5,
            "local_epochs": 16,
            "aggregation_strategy": "fedavg",
            "sites": {
                # ONLY SITE_1 has PE training scans (4 of 5); SITE_2..4 have 0 PE scans
                "SITE_1": {"spacing": (1.5, 1.25, 1.25), "hu_offset": -25.0, "hu_gain": 0.96, "noise_sigma": 20.0, "n_train": 5, "n_train_pe": 4, "n_test": 2, "n_test_pe": 1},
                "SITE_2": {"spacing": (1.4, 1.2, 1.2), "hu_offset": 30.0, "hu_gain": 1.06, "noise_sigma": 20.0, "n_train": 7, "n_train_pe": 0, "n_test": 2, "n_test_pe": 1},
                "SITE_3": {"spacing": (1.6, 1.3, 1.3), "hu_offset": -15.0, "hu_gain": 1.04, "noise_sigma": 22.0, "n_train": 7, "n_train_pe": 0, "n_test": 2, "n_test_pe": 1},
                "SITE_4": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 20.0, "hu_gain": 0.94, "noise_sigma": 22.0, "n_train": 6, "n_train_pe": 0, "n_test": 2, "n_test_pe": 1},
            },
            "heldout": {
                "SITE_H": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 15.0, "hu_gain": 1.05, "noise_sigma": 22.0, "n_train": 4, "n_train_pe": 0, "n_test": 3, "n_test_pe": 2},
            },
        },
        # --- Family 6: Sample-Size & Local-Quality Disparity (Personalization vs Generalization) ---
        {
            "regime_id": "R09_scarce_noisy_vs_strong_local",
            "family": "F6_sample_disparity_specialization",
            "seed": 1109,
            "total_training_rounds": 4,
            "epochs_per_round": 4,
            "local_epochs": 16,
            "aggregation_strategy": "fedavg",
            "sites": {
                # Scarce noisy low-N sites
                "SITE_1": {"spacing": (1.6, 1.3, 1.3), "hu_offset": -30.0, "hu_gain": 0.93, "noise_sigma": 38.0, "n_train": 3, "n_train_pe": 1, "corrupt_mode": "mild_noisy_scarce", "n_test": 2, "n_test_pe": 1},
                "SITE_2": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 35.0, "hu_gain": 1.08, "noise_sigma": 38.0, "n_train": 3, "n_train_pe": 1, "corrupt_mode": "mild_noisy_scarce", "n_test": 2, "n_test_pe": 1},
                # Strong high-N sites with distinct consistent local radiological phenotypes
                "SITE_3": {"spacing": (1.3, 1.15, 1.15), "hu_offset": -45.0, "hu_gain": 0.90, "noise_sigma": 18.0, "cons_hu_shift": 20.0, "ggo_hu_shift": 45.0, "n_train": 8, "n_train_pe": 4, "corrupt_mode": "clean", "n_test": 2, "n_test_pe": 1},
                "SITE_4": {"spacing": (1.7, 1.35, 1.35), "hu_offset": 45.0, "hu_gain": 1.12, "noise_sigma": 18.0, "cons_hu_shift": 10.0, "ggo_hu_shift": -35.0, "n_train": 8, "n_train_pe": 4, "corrupt_mode": "clean", "n_test": 2, "n_test_pe": 1},
            },
            "heldout": {
                "SITE_H": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 20.0, "hu_gain": 1.05, "noise_sigma": 22.0, "n_train": 5, "n_train_pe": 2, "corrupt_mode": "clean", "n_test": 3, "n_test_pe": 2},
            },
        },
        {
            "regime_id": "R10_heldout_shift_and_scarce_local",
            "family": "F6_sample_disparity_specialization",
            "seed": 1110,
            "total_training_rounds": 5,
            "epochs_per_round": 5,
            "local_epochs": 16,
            "aggregation_strategy": "fedavg",
            "sites": {
                "SITE_1": {"spacing": (1.4, 1.2, 1.2), "hu_offset": -35.0, "hu_gain": 0.92, "noise_sigma": 22.0, "n_train": 6, "n_train_pe": 3, "n_test": 2, "n_test_pe": 1},
                "SITE_2": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 30.0, "hu_gain": 1.08, "noise_sigma": 22.0, "n_train": 6, "n_train_pe": 3, "n_test": 2, "n_test_pe": 1},
                "SITE_3": {"spacing": (1.7, 1.35, 1.35), "hu_offset": -20.0, "hu_gain": 1.04, "noise_sigma": 24.0, "n_train": 5, "n_train_pe": 2, "n_test": 2, "n_test_pe": 1},
                "SITE_4": {"spacing": (1.3, 1.15, 1.15), "hu_offset": 25.0, "hu_gain": 0.95, "noise_sigma": 20.0, "n_train": 5, "n_train_pe": 2, "n_test": 2, "n_test_pe": 1},
            },
            "heldout": {
                # Held-out has scanner shift + scarce noisy local split (N=3, 0 PE) -> Spec_FL_leave_out must not ruin FL!
                "SITE_H": {"spacing": (1.85, 1.4, 1.4), "hu_offset": 55.0, "hu_gain": 1.14, "ramp_vec": (-15.0, 35.0, 20.0), "noise_sigma": 34.0, "n_train": 3, "n_train_pe": 0, "corrupt_mode": "mild_noisy_scarce", "n_test": 3, "n_test_pe": 2},
            },
        },
        # --- Family 7: Raw Data Ingestion Hazards, Offline Dropouts & Straggler Staleness ---
        {
            "regime_id": "R11_ingestion_hazards_and_dropouts",
            "family": "F7_ingestion_hazards_and_dropouts",
            "seed": 1111,
            "total_training_rounds": 5,
            "epochs_per_round": 4,
            "local_epochs": 14,
            "aggregation_strategy": "fedavg",
            "fault_schedule": {
                "offline_rounds": {"1": ["SITE_2"], "3": ["SITE_4"]},
                "straggler_staleness": {"2": {"SITE_3": 1}, "4": {"SITE_1": 2}},
            },
            "sites": {
                "SITE_1": {"spacing": (1.5, 1.25, 1.25), "hu_offset": -30.0, "hu_gain": 0.94, "noise_sigma": 22.0, "n_train": 5, "n_train_pe": 2, "label_encoding": perm_cyclic_a, "add_nuisance_label": ("VesselArtifact", 7), "split_multifile": True, "bad_hazards": ["corrupt_ct", "shape_mismatch", "overlap_exceeded"], "n_test": 2, "n_test_pe": 1},
                "SITE_2": {"spacing": (1.4, 1.2, 1.2), "hu_offset": 35.0, "hu_gain": 1.07, "noise_sigma": 22.0, "n_train": 5, "n_train_pe": 2, "label_encoding": perm_cyclic_b, "add_nuisance_label": ("RibBone", 5), "bad_hazards": ["missing_seg", "empty_mask", "nonfinite_ct"], "n_test": 2, "n_test_pe": 1},
                "SITE_3": {"spacing": (1.6, 1.3, 1.3), "hu_offset": -15.0, "hu_gain": 1.04, "noise_sigma": 24.0, "n_train": 5, "n_train_pe": 3, "split_multifile": True, "bad_hazards": ["missing_meta", "corrupt_meta"], "n_test": 2, "n_test_pe": 1},
                "SITE_4": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 20.0, "hu_gain": 0.96, "noise_sigma": 20.0, "n_train": 5, "n_train_pe": 2, "label_encoding": perm_cyclic_a, "bad_hazards": ["corrupt_seg"], "n_test": 2, "n_test_pe": 1},
            },
            "heldout": {
                "SITE_H": {"spacing": (1.5, 1.25, 1.25), "hu_offset": -20.0, "hu_gain": 1.05, "noise_sigma": 22.0, "n_train": 4, "n_train_pe": 2, "label_encoding": perm_cyclic_b, "bad_hazards": ["empty_mask"], "n_test": 3, "n_test_pe": 2},
            },
        },
        {
            "regime_id": "R12_heavy_straggler_and_multi_dropout",
            "family": "F7_ingestion_hazards_and_dropouts",
            "seed": 1112,
            "total_training_rounds": 5,
            "epochs_per_round": 4,
            "local_epochs": 14,
            "aggregation_strategy": "fedavg",
            "fault_schedule": {
                # SITE_1 offline at round 0 -> must rejoin cleanly at round 1 via server upload!
                "offline_rounds": {"0": ["SITE_1"], "2": ["SITE_2", "SITE_5"], "3": ["SITE_3"]},
                "straggler_staleness": {"1": {"SITE_4": 1}, "3": {"SITE_2": 2}, "4": {"SITE_5": 2}},
            },
            "sites": {
                "SITE_1": {"spacing": (1.5, 1.25, 1.25), "hu_offset": -25.0, "hu_gain": 0.95, "noise_sigma": 22.0, "n_train": 5, "n_train_pe": 2, "label_encoding": perm_cyclic_a, "n_test": 2, "n_test_pe": 1},
                "SITE_2": {"spacing": (1.4, 1.2, 1.2), "hu_offset": 30.0, "hu_gain": 1.06, "noise_sigma": 22.0, "n_train": 5, "n_train_pe": 2, "n_test": 2, "n_test_pe": 1},
                "SITE_3": {"spacing": (1.7, 1.35, 1.35), "hu_offset": -20.0, "hu_gain": 1.04, "noise_sigma": 24.0, "n_train": 5, "n_train_pe": 2, "n_test": 2, "n_test_pe": 1},
                "SITE_4": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 20.0, "hu_gain": 0.96, "noise_sigma": 20.0, "n_train": 5, "n_train_pe": 3, "label_encoding": perm_cyclic_b, "n_test": 2, "n_test_pe": 1},
                "SITE_5": {"spacing": (1.6, 1.3, 1.3), "hu_offset": 10.0, "hu_gain": 1.02, "noise_sigma": 22.0, "n_train": 5, "n_train_pe": 2, "n_test": 2, "n_test_pe": 1},
            },
            "heldout": {
                "SITE_H": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 25.0, "hu_gain": 1.07, "noise_sigma": 22.0, "n_train": 4, "n_train_pe": 2, "n_test": 3, "n_test_pe": 2},
            },
        },
        # --- Family 8: Fatal Crash Recovery, FedDC Daisy-Chaining & Full Compound Stress ---
        {
            "regime_id": "R13_crash_recovery_and_feddc",
            "family": "F8_crash_recovery_feddc_compound",
            "seed": 1113,
            "total_training_rounds": 6,
            "epochs_per_round": 3,
            "local_epochs": 14,
            "aggregation_strategy": "feddc",
            "feddc_daisychaining_rate": 1,
            "feddc_aggregation_rate": 2,
            "fault_schedule": {
                "crash_round": {"round": 2, "site": "SITE_2"},
            },
            "sites": {
                "SITE_1": {"spacing": (1.25, 1.15, 1.15), "hu_offset": -35.0, "hu_gain": 0.92, "noise_sigma": 22.0, "n_train": 5, "n_train_pe": 2, "n_test": 2, "n_test_pe": 1},
                "SITE_2": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 30.0, "hu_gain": 1.08, "noise_sigma": 22.0, "n_train": 5, "n_train_pe": 3, "n_test": 2, "n_test_pe": 1},
                "SITE_3": {"spacing": (1.85, 1.4, 1.4), "hu_offset": -20.0, "hu_gain": 1.04, "noise_sigma": 24.0, "n_train": 5, "n_train_pe": 2, "n_test": 2, "n_test_pe": 1},
                "SITE_4": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 25.0, "hu_gain": 0.95, "noise_sigma": 20.0, "n_train": 5, "n_train_pe": 2, "n_test": 2, "n_test_pe": 1},
            },
            "heldout": {
                "SITE_H": {"spacing": (1.6, 1.3, 1.3), "hu_offset": -30.0, "hu_gain": 1.07, "noise_sigma": 24.0, "n_train": 4, "n_train_pe": 2, "n_test": 3, "n_test_pe": 2},
            },
        },
        {
            "regime_id": "R14_compound_real_world_stress",
            "family": "F8_crash_recovery_feddc_compound",
            "seed": 1114,
            "total_training_rounds": 5,
            "epochs_per_round": 4,
            "local_epochs": 14,
            "aggregation_strategy": "fedavg",
            "fault_schedule": {
                "offline_rounds": {"1": ["SITE_2"]},
                "straggler_staleness": {"3": {"SITE_4": 1}},
                "crash_round": {"round": 2, "site": "SITE_3"},
            },
            "sites": {
                # Scanner shift + low-dose noise + clean PE
                "SITE_1": {"spacing": (1.3, 1.15, 1.15), "hu_offset": -45.0, "hu_gain": 0.90, "ramp_vec": (15.0, -25.0, 20.0), "noise_sigma": 42.0, "n_train": 6, "n_train_pe": 4, "label_encoding": perm_cyclic_a, "n_test": 2, "n_test_pe": 1},
                # Fragmented auto-annotations + ingestion hazards
                "SITE_2": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 35.0, "hu_gain": 1.08, "noise_sigma": 24.0, "n_train": 5, "n_train_pe": 1, "corrupt_mode": "fragmented_auto", "add_nuisance_label": ("Artifact", 9), "bad_hazards": ["overlap_exceeded", "shape_mismatch"], "n_test": 2, "n_test_pe": 1},
                # High-N silent missing PE + thick-slice
                "SITE_3": {"spacing": (2.0, 1.45, 1.45), "hu_offset": -20.0, "hu_gain": 1.05, "noise_sigma": 24.0, "n_train": 7, "n_train_pe": 4, "corrupt_mode": "silent_missing_pe", "n_test": 2, "n_test_pe": 1},
                # Clean standard + rare PE holder
                "SITE_4": {"spacing": (1.5, 1.25, 1.25), "hu_offset": 20.0, "hu_gain": 0.96, "noise_sigma": 20.0, "n_train": 6, "n_train_pe": 4, "corrupt_mode": "clean", "label_encoding": perm_cyclic_b, "n_test": 2, "n_test_pe": 1},
                # Scarce noisy local site
                "SITE_5": {"spacing": (1.6, 1.3, 1.3), "hu_offset": -25.0, "hu_gain": 1.07, "noise_sigma": 34.0, "n_train": 3, "n_train_pe": 0, "corrupt_mode": "mild_noisy_scarce", "n_test": 2, "n_test_pe": 1},
            },
            "heldout": {
                "SITE_H": {"spacing": (1.75, 1.35, 1.35), "hu_offset": 40.0, "hu_gain": 1.10, "ramp_vec": (-12.0, 28.0, -18.0), "noise_sigma": 32.0, "n_train": 4, "n_train_pe": 2, "corrupt_mode": "clean", "n_test": 3, "n_test_pe": 2},
            },
        },
    ]


def materialize_regime(spec: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """Write a complete regime directory matching run_three_scenario_benchmark input schema."""
    rng = np.random.default_rng(int(spec["seed"]))
    reg_dir = Path(out_dir) / spec["regime_id"]
    reg_dir.mkdir(parents=True, exist_ok=True)

    participating_sites = sorted(spec["sites"].keys())
    heldout_sites = sorted(spec.get("heldout", {}).keys())

    manifest = {
        "regime_id": spec["regime_id"],
        "participating_sites": participating_sites,
        "heldout_sites": heldout_sites,
        "total_training_rounds": int(spec.get("total_training_rounds", 4)),
        "epochs_per_round": int(spec.get("epochs_per_round", 4)),
        "local_epochs": int(spec.get("local_epochs", 14)),
        "aggregation_strategy": str(spec.get("aggregation_strategy", "fedavg")),
        "feddc_daisychaining_rate": int(spec.get("feddc_daisychaining_rate", 1)),
        "feddc_aggregation_rate": int(spec.get("feddc_aggregation_rate", 3)),
        "max_overlap_percentage": float(spec.get("max_overlap_percentage", 0.001)),
        "fault_schedule": spec.get("fault_schedule", {}),
    }
    with open(reg_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    site_meta: Dict[str, Any] = {}
    for sname in participating_sites:
        site_meta[sname] = _write_site_split(reg_dir / "sites" / sname, sname, spec["sites"][sname], rng)
    for hname in heldout_sites:
        site_meta[hname] = _write_site_split(reg_dir / "heldout" / hname, hname, spec["heldout"][hname], rng)

    return {
        "regime_id": spec["regime_id"],
        "family": spec["family"],
        "regime_dir": str(reg_dir),
        "manifest": manifest,
        "site_meta": site_meta,
    }
