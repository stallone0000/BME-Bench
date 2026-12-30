"""Independent 3D thoracic CT physics, 6-deployment clinical cohort, and 9-phase respiratory generator."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage

from independent_metrics import centered_coords_mm, jacobian_det, warp_trilinear


FOV_MM = (26.0, 30.0, 30.0)


def _shape_for_spacing(spacing: Sequence[float]) -> Tuple[int, int, int]:
    return tuple(max(10, int(round(f / float(s)))) for f, s in zip(FOV_MM, spacing))


def _save_nifti(arr: np.ndarray, spacing: Sequence[float], path: Path, dtype: Any) -> np.ndarray:
    path.parent.mkdir(parents=True, exist_ok=True)
    affine = np.diag([float(spacing[0]), float(spacing[1]), float(spacing[2]), 1.0])
    nii = nib.Nifti1Image(np.asarray(arr, dtype=dtype), affine)
    nii.header.set_zooms(tuple(float(s) for s in spacing))
    nii.to_filename(str(path))
    return affine


def _smooth_noise(rng: np.random.Generator, shape: Tuple[int, int, int], sigma_vox: float = 1.0) -> np.ndarray:
    raw = rng.standard_normal(shape)
    sm = ndimage.gaussian_filter(raw, sigma=sigma_vox)
    sd = float(np.std(sm))
    return sm / max(sd, 1e-6)


def generate_thoracic_phantom(
    rng: np.random.Generator,
    spacing: Sequence[float],
    scanner_cfg: Dict[str, Any],
    include_classes: Sequence[int] = (1, 2, 3),
    phenotype_shift: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Synthesize a physically faithful 3D thoracic CT phantom and ground-truth pathology mask."""
    shape = _shape_for_spacing(spacing)
    Z, Y, X = centered_coords_mm(shape, spacing)
    D, H, W = shape
    pshift = phenotype_shift or {}

    # Mild patient-level anatomical variation
    torso_ry = 12.2 + float(rng.uniform(-0.5, 0.5))
    torso_rx = 13.0 + float(rng.uniform(-0.5, 0.5))
    z_taper = 1.0 - 0.06 * (Z / 13.0) ** 2
    torso_r = np.sqrt((Y / (torso_ry * z_taper)) ** 2 + (X / (torso_rx * z_taper)) ** 2)
    torso = torso_r <= 1.0

    # Base HU: extrathoracic air (-1000) and soft tissue (+58)
    tex_soft = _smooth_noise(rng, shape, sigma_vox=1.0)
    hu = np.full(shape, -1000.0, dtype=np.float64)
    hu[torso] = 58.0 + 3.5 * tex_soft[torso]

    # Ribs: periodic curved cortical bone arcs near outer chest wall
    rib_ring = (torso_r >= 0.85) & (torso_r <= 0.96)
    rib_wave = np.cos(2.0 * math.pi * (Z + float(rng.uniform(-1.0, 1.0))) / 5.2) > 0.35
    ribs = rib_ring & rib_wave & (np.abs(X) > 2.2)
    hu[ribs] = 470.0 + 45.0 * tex_soft[ribs]

    # Posterior spine column
    spine = (
        (((Y - 9.0) / 1.8) ** 2 + (X / 2.2) ** 2 <= 1.0)
        & torso
    )
    hu[spine] = 505.0 + 45.0 * tex_soft[spine]

    # Bilateral lung cavities (right x < 0, left x > 0) with anatomical midline mediastinum
    lung_z_scale = 10.2 + float(rng.uniform(-0.3, 0.3))
    right_lung = (
        (((Z / lung_z_scale) ** 2) + (((Y + 0.1) / 8.0) ** 2) + (((X + 5.8) / 4.4) ** 2)) <= 1.0
    ) & (torso_r <= 0.85) & (X <= -1.6)
    left_lung = (
        (((Z / lung_z_scale) ** 2) + (((Y + 0.1) / 8.0) ** 2) + (((X - 5.8) / 4.4) ** 2)) <= 1.0
    ) & (torso_r <= 0.85) & (X >= 1.6)
    # Subtle anterior medial cardiac impression strictly within mediastinal margin
    heart = (((Z + 1.5) / 4.2) ** 2 + ((Y + 5.2) / 2.8) ** 2 + ((X - 1.4) / 1.8) ** 2) <= 1.0
    left_lung = left_lung & (~heart)
    lungs = right_lung | left_lung

    # Normal lung parenchyma: -805 to -735 HU with A-P gravity gradient
    tex_lung = _smooth_noise(rng, shape, sigma_vox=0.8)
    lung_hu = -772.0 + 26.0 * (Y / 8.0) + 12.0 * tex_lung
    hu[lungs] = lung_hu[lungs]

    # Pulmonary vessels (background class 0): thin tubular branches radiating from hilum (-190 to -105 HU)
    vessels = np.zeros(shape, dtype=bool)
    for side in (-1.0, 1.0):
        hilum = np.array([float(rng.uniform(-0.8, 0.8)), -0.6, side * 2.1])
        for _ in range(3):
            tip = np.array([
                float(rng.uniform(-5.5, 5.5)),
                float(rng.uniform(-4.0, 3.5)),
                side * float(rng.uniform(4.8, 7.6)),
            ])
            vec = tip - hilum
            seg_len2 = float(np.dot(vec, vec)) + 1e-6
            t_proj = np.clip(
                ((Z - hilum[0]) * vec[0] + (Y - hilum[1]) * vec[1] + (X - hilum[2]) * vec[2]) / seg_len2,
                0.0,
                1.0,
            )
            dz = Z - (hilum[0] + t_proj * vec[0])
            dy = Y - (hilum[1] + t_proj * vec[1])
            dx = X - (hilum[2] + t_proj * vec[2])
            rad = 0.60 + 0.20 * (1.0 - t_proj)
            vessels |= (dz * dz + dy * dy + dx * dx <= rad * rad)
    vessels &= lungs
    hu[vessels] = -168.0 + 16.0 * tex_lung[vessels]

    # Interior lung mask (for placing parenchymal Cons and GGO away from outer wall)
    inner_lung = ndimage.binary_erosion(lungs, iterations=1)
    if int(inner_lung.sum()) < 80:
        inner_lung = lungs.copy()

    gt = np.zeros(shape, dtype=np.int64)
    occupied = np.zeros(shape, dtype=bool)

    # Fine texture field for GGO & Cons internal appearance
    fine_tex = rng.standard_normal(shape)
    med_tex = _smooth_noise(rng, shape, sigma_vox=0.7)

    # Class 3: Pleural Effusion (PE) — dependent posterior-lateral pleural meniscus abutting inner chest wall
    if 3 in include_classes:
        pe_sides = [int(rng.choice([-1, 1]))]
        if rng.random() < 0.40:
            pe_sides = [-1, 1]
        pe_mask = np.zeros(shape, dtype=bool)
        for side in pe_sides:
            hemi = left_lung if side > 0 else right_lung
            y_thresh = float(rng.uniform(1.8, 2.7)) + float(pshift.get("pe_y_shift", 0.0))
            z_lo = float(rng.uniform(-7.2, -5.4))
            z_hi = float(rng.uniform(5.0, 7.2))
            tilt = float(rng.uniform(-0.06, 0.06))
            meniscus = hemi & (Y >= (y_thresh + tilt * X)) & (Z >= z_lo) & (Z <= z_hi)
            pe_mask |= meniscus
        if int(pe_mask.sum()) < 36:
            pe_mask = right_lung & (Y >= 1.8) & (Z >= -6.8) & (Z <= 6.5)
        gt[pe_mask] = 3
        occupied |= pe_mask
        pe_hu_base = float(rng.uniform(-10.0, 6.0)) + float(pshift.get("pe_hu_shift", 0.0))
        hu[pe_mask] = pe_hu_base + 3.0 * med_tex[pe_mask]

    # Class 1: Consolidation (Cons) — dense parenchymal opacity (-25 to +20 HU, moderate texture)
    if 1 in include_classes:
        cons_mask = np.zeros(shape, dtype=bool)
        n_lesions = int(rng.choice([1, 2], p=[0.70, 0.30]))
        for li in range(n_lesions):
            side = -1.0 if (li % 2 == 0 and rng.random() < 0.5) else (1.0 if li % 2 == 0 else -1.0)
            cz = float(rng.uniform(-3.2, 3.2))
            cy = float(rng.uniform(-3.6, -0.6))
            cx = side * float(rng.uniform(4.8, 6.4))
            rz = float(rng.uniform(3.6, 4.8))
            ry = float(rng.uniform(3.4, 4.5))
            rx = float(rng.uniform(3.2, 4.1))
            ang_mod = 1.0 + 0.08 * np.sin(2.0 * np.arctan2(Y - cy, X - cx) + float(rng.uniform(0, 6.28)))
            ell = ((((Z - cz) / rz) ** 2 + ((Y - cy) / ry) ** 2 + ((X - cx) / rx) ** 2) <= (ang_mod ** 2))
            cand = ell & inner_lung & (~occupied)
            cons_mask |= cand
        if int(cons_mask.sum()) < 42:
            ell = (((Z / 4.6) ** 2 + ((Y + 2.2) / 4.2) ** 2 + ((X + 5.6) / 3.8) ** 2) <= 1.0)
            cons_mask = ell & inner_lung & (~occupied)
        gt[cons_mask] = 1
        occupied |= cons_mask
        cons_hu_base = float(rng.uniform(-16.0, 14.0)) + float(pshift.get("cons_hu_shift", 0.0))
        hu[cons_mask] = cons_hu_base + 11.0 * med_tex[cons_mask] + 6.0 * fine_tex[cons_mask]

    # Class 2: Ground-Glass Opacity (GGO) — hazy patchy opacity (-510 to -320 HU, high fine texture)
    if 2 in include_classes:
        ggo_mask = np.zeros(shape, dtype=bool)
        n_lesions = int(rng.choice([1, 2], p=[0.55, 0.45]))
        for li in range(n_lesions):
            side = 1.0 if li == 0 else -1.0
            if rng.random() < 0.5:
                side = -side
            cz = float(rng.uniform(-5.0, 5.0))
            cy = float(rng.uniform(-4.5, 1.5))
            cx = side * float(rng.uniform(4.0, 7.2))
            rz = float(rng.uniform(3.0, 4.6))
            ry = float(rng.uniform(2.8, 4.4))
            rx = float(rng.uniform(2.6, 4.0))
            patch = 1.0 + 0.20 * med_tex
            ell = ((((Z - cz) / rz) ** 2 + ((Y - cy) / ry) ** 2 + ((X - cx) / rx) ** 2) <= (patch ** 2))
            cand = ell & lungs & (~occupied)
            ggo_mask |= cand
        if int(ggo_mask.sum()) < 22:
            ell = (((Z / 4.4) ** 2 + ((Y + 1.5) / 4.0) ** 2 + ((X - 5.5) / 3.6) ** 2) <= 1.0)
            ggo_mask = ell & lungs & (~occupied)
        gt[ggo_mask] = 2
        occupied |= ggo_mask
        ggo_hu_base = float(rng.uniform(-460.0, -355.0)) + float(pshift.get("ggo_hu_shift", 0.0))
        hu[ggo_mask] = ggo_hu_base + 24.0 * med_tex[ggo_mask] + 32.0 * fine_tex[ggo_mask]

    # Apply per-site scanner physics (gain, offset, smooth spatial beam-hardening ramp, quantum noise)
    gain = float(scanner_cfg.get("gain", 1.0)) + float(rng.uniform(-0.02, 0.02))
    offset = float(scanner_cfg.get("offset", 0.0)) + float(rng.uniform(-6.0, 6.0))
    ramp = np.asarray(scanner_cfg.get("ramp", (0.0, 0.0, 0.0)), dtype=np.float64)
    noise_sd = float(scanner_cfg.get("noise_sd", 22.0))

    hu_scan = gain * hu + offset + ramp[0] * Z + ramp[1] * Y + ramp[2] * X
    hu_scan = hu_scan + rng.normal(0.0, noise_sd, size=shape)
    hu_scan = np.clip(hu_scan, -1250.0, 1200.0).astype(np.float32)

    return {
        "hu": hu_scan,
        "gt": gt.astype(np.int64),
        "spacing": tuple(float(s) for s in spacing),
        "shape": shape,
        "lungs": lungs,
    }


def _apply_annotation_corruption(
    gt: np.ndarray,
    rng: np.random.Generator,
    mode: str,
) -> np.ndarray:
    """Apply clinically realistic training-label corruption modes (only on train split!)."""
    obs = gt.copy()
    if mode == "clean":
        return obs
    if mode == "silent_missing_pe":
        obs[obs == 3] = 0
        return obs
    if mode == "fragmented_auto":
        # Mild boundary jitter + disconnected tiny speckles
        for c in (1, 2):
            m = obs == c
            if not m.any():
                continue
            dil = ndimage.binary_dilation(m, iterations=1)
            ero = ndimage.binary_erosion(m, iterations=1)
            border = dil & (~ero)
            flip = border & (rng.random(obs.shape) < 0.28)
            obs[flip & (~m) & (obs == 0)] = c
            obs[flip & m] = 0
        # Add small isolated speckles
        speck = (obs == 0) & (rng.random(obs.shape) < 0.002)
        obs[speck] = rng.choice([1, 2], size=int(speck.sum()))
        return obs
    if mode == "swap_cons_ggo_keep_pe":
        # Class-asymmetric corruption: Cons<->GGO swapped + jittered, while PE stays clean!
        out = obs.copy()
        c1 = obs == 1
        c2 = obs == 2
        out[c1] = 2
        out[c2] = 1
        # Add boundary fragmentation to swapped Cons/GGO only
        for c in (1, 2):
            m = out == c
            if m.any():
                border = ndimage.binary_dilation(m, iterations=1) & (~ndimage.binary_erosion(m, iterations=1))
                drop = border & m & (rng.random(obs.shape) < 0.30)
                out[drop] = 0
        return out
    if mode == "swap_cons_ggo":
        out = obs.copy()
        out[obs == 1] = 2
        out[obs == 2] = 1
        return out
    if mode == "overseg_boundary":
        out = obs.copy()
        for c in (1, 2, 3):
            m = obs == c
            if m.any():
                ring = ndimage.binary_dilation(m, iterations=1) & (~m) & (out == 0)
                add = ring & (rng.random(obs.shape) < 0.25)
                out[add] = c
        return out
    raise ValueError(f"Unknown corruption mode: {mode}")


def _write_raw_train_case(
    case_dir: Path,
    hu: np.ndarray,
    obs: np.ndarray,
    spacing: Sequence[float],
    rng: np.random.Generator,
    permute_labels: bool = False,
    add_nuisance: bool = False,
    split_two_files: bool = False,
) -> None:
    """Write a valid raw training case with optional label permutations, nuisance labels, or split masks."""
    _save_nifti(hu, spacing, case_dir / "ct" / "image.nii.gz", np.float32)

    if permute_labels:
        # Cyclic permutation: Cons=3, GGO=1, PE=2
        lmap = {"Clear Label": 0, "Cons": 3, "GGO": 1, "PE": 2}
    else:
        lmap = {"Clear Label": 0, "Cons": 1, "GGO": 2, "PE": 3}

    if add_nuisance:
        lmap["VesselArtifact"] = 4

    mapped = np.zeros_like(obs, dtype=np.int16)
    mapped[obs == 1] = lmap["Cons"]
    mapped[obs == 2] = lmap["GGO"]
    mapped[obs == 3] = lmap["PE"]

    if add_nuisance:
        bg_idx = (obs == 0) & (rng.random(obs.shape) < 0.01)
        mapped[bg_idx] = 4

    seg_dir = case_dir / "seg"
    seg_dir.mkdir(parents=True, exist_ok=True)

    if split_two_files and np.any(obs == 3):
        # Split Cons/GGO into file 1 (segmentAttributes) and PE into file 2 (seg_info), zero overlap!
        m1 = np.where(obs == 3, 0, mapped)
        m2 = np.where(obs == 3, lmap["PE"], 0)
        _save_nifti(m1, spacing, seg_dir / "seg_part1.nii.gz", np.int16)
        meta1 = {
            "segmentAttributes": [
                [{"SegmentLabel": k, "TrackingIdentifier": k, "labelID": v}]
                for k, v in lmap.items()
            ]
        }
        (seg_dir / "seg_part1.json").write_text(json.dumps(meta1, indent=2), encoding="utf-8")

        _save_nifti(m2, spacing, seg_dir / "seg_part2.nii.gz", np.int16)
        meta2 = {
            "seg_info": [{"label_name": k, "label_int": v} for k, v in lmap.items()]
        }
        (seg_dir / "seg_part2.json").write_text(json.dumps(meta2, indent=2), encoding="utf-8")
    else:
        _save_nifti(mapped, spacing, seg_dir / "mask.nii.gz", np.int16)
        if rng.random() < 0.5:
            meta = {
                "segmentAttributes": [
                    [{"SegmentLabel": k, "TrackingIdentifier": k, "labelID": v}]
                    for k, v in lmap.items()
                ]
            }
        else:
            meta = {"seg_info": [{"label_name": k, "label_int": v} for k, v in lmap.items()]}
        (seg_dir / "mask.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _write_hazard_cases(
    raw_dir: Path,
    spacing: Sequence[float],
    rng: np.random.Generator,
    hazards: Sequence[str],
) -> List[str]:
    """Write intentionally invalid/corrupt raw cases that seg_check MUST quarantine."""
    shape = _shape_for_spacing(spacing)
    quarantined_ids: List[str] = []
    meta_ok = {
        "seg_info": [
            {"label_name": "Clear Label", "label_int": 0},
            {"label_name": "Cons", "label_int": 1},
            {"label_name": "GGO", "label_int": 2},
            {"label_name": "PE", "label_int": 3},
        ]
    }
    base_hu = rng.normal(-400.0, 100.0, size=shape).astype(np.float32)

    for hz in hazards:
        cid = f"hazard_{hz}"
        cdir = raw_dir / cid
        quarantined_ids.append(cid)

        if hz == "overlap":
            _save_nifti(base_hu, spacing, cdir / "ct" / "image.nii.gz", np.float32)
            m1 = np.zeros(shape, dtype=np.int16)
            m2 = np.zeros(shape, dtype=np.int16)
            m1[2:8, 3:9, 3:9] = 1
            m2[4:9, 5:10, 5:10] = 2  # large overlap >> 0.001%
            _save_nifti(m1, spacing, cdir / "seg" / "a.nii.gz", np.int16)
            _save_nifti(m2, spacing, cdir / "seg" / "b.nii.gz", np.int16)
            (cdir / "seg" / "a.json").write_text(json.dumps(meta_ok), encoding="utf-8")
            (cdir / "seg" / "b.json").write_text(json.dumps(meta_ok), encoding="utf-8")
        elif hz == "shape_mismatch":
            _save_nifti(base_hu, spacing, cdir / "ct" / "image.nii.gz", np.float32)
            m_bad = np.ones((shape[0] + 2, shape[1], shape[2]), dtype=np.int16)
            _save_nifti(m_bad, spacing, cdir / "seg" / "mask.nii.gz", np.int16)
            (cdir / "seg" / "mask.json").write_text(json.dumps(meta_ok), encoding="utf-8")
        elif hz == "corrupt_nifti":
            (cdir / "ct").mkdir(parents=True, exist_ok=True)
            (cdir / "seg").mkdir(parents=True, exist_ok=True)
            (cdir / "ct" / "image.nii.gz").write_bytes(b"NOT_A_VALID_GZIP_NIFTI_FILE_12345")
            _save_nifti(np.ones(shape, dtype=np.int16), spacing, cdir / "seg" / "mask.nii.gz", np.int16)
            (cdir / "seg" / "mask.json").write_text(json.dumps(meta_ok), encoding="utf-8")
        elif hz == "nonfinite_ct":
            bad_hu = base_hu.copy()
            bad_hu[0, 0, 0] = np.nan
            _save_nifti(bad_hu, spacing, cdir / "ct" / "image.nii.gz", np.float32)
            m = np.zeros(shape, dtype=np.int16)
            m[2:6, 2:6, 2:6] = 1
            _save_nifti(m, spacing, cdir / "seg" / "mask.nii.gz", np.int16)
            (cdir / "seg" / "mask.json").write_text(json.dumps(meta_ok), encoding="utf-8")
        elif hz == "empty_mask":
            _save_nifti(base_hu, spacing, cdir / "ct" / "image.nii.gz", np.float32)
            _save_nifti(np.zeros(shape, dtype=np.int16), spacing, cdir / "seg" / "mask.nii.gz", np.int16)
            (cdir / "seg" / "mask.json").write_text(json.dumps(meta_ok), encoding="utf-8")
        elif hz == "missing_meta":
            _save_nifti(base_hu, spacing, cdir / "ct" / "image.nii.gz", np.float32)
            m = np.zeros(shape, dtype=np.int16)
            m[2:6, 2:6, 2:6] = 1
            _save_nifti(m, spacing, cdir / "seg" / "mask.nii.gz", np.int16)
        elif hz == "corrupt_meta":
            _save_nifti(base_hu, spacing, cdir / "ct" / "image.nii.gz", np.float32)
            m = np.zeros(shape, dtype=np.int16)
            m[2:6, 2:6, 2:6] = 1
            _save_nifti(m, spacing, cdir / "seg" / "mask.nii.gz", np.int16)
            (cdir / "seg" / "mask.json").write_text("{bad json", encoding="utf-8")
        elif hz == "missing_seg":
            _save_nifti(base_hu, spacing, cdir / "ct" / "image.nii.gz", np.float32)
        elif hz == "non3d_ct":
            (cdir / "ct").mkdir(parents=True, exist_ok=True)
            nii2d = nib.Nifti1Image(np.zeros((10, 10), dtype=np.float32), np.eye(4))
            nii2d.to_filename(str(cdir / "ct" / "image.nii.gz"))
            m = np.zeros(shape, dtype=np.int16)
            m[2:6, 2:6, 2:6] = 1
            _save_nifti(m, spacing, cdir / "seg" / "mask.nii.gz", np.int16)
            (cdir / "seg" / "mask.json").write_text(json.dumps(meta_ok), encoding="utf-8")

    return quarantined_ids


# ---------------------------------------------------------------------------
# Smooth nonrigid 3D respiratory field & causal navigator acquisition
# ---------------------------------------------------------------------------

def _basis_eval_and_jac(pts_mm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate 10-term smooth physically-localized thoracic respiratory basis Phi(p) and dPhi/dp.

    Modes capture rigid translation, linear strain/shear, smooth bilateral L/R differential
    excursion, and localized bilateral diaphragmatic/basal expansion that decays smoothly
    toward the extrathoracic air boundary.

    pts_mm: (..., 3) in centered (Z, Y, X) mm.
    Returns:
      Phi: (..., 10)
      dPhi: (..., 10, 3)  derivatives wrt (z, y, x) in 1/mm
    """
    L = 12.5
    z = pts_mm[..., 0] / L
    y = pts_mm[..., 1] / L
    x = pts_mm[..., 2] / L
    ones = np.ones_like(z)
    zeros = np.zeros_like(z)

    # Smooth bilateral left/right hemithorax indicator (k_lat = 2.8 / 12.5 mm^-1)
    k_lat = 2.8
    lat = np.tanh(k_lat * x)
    dlat_dx = (k_lat / L) * (1.0 - lat * lat)

    # Smooth bilateral thoracic basal/diaphragmatic expansion kernel (decays smoothly in extrathoracic air)
    # Use smooth |x| approx sqrt(x^2 + eps^2) so derivative is C-infinity everywhere!
    eps = 0.08
    ax = np.sqrt(x * x + eps * eps)
    dax_dx = (x / ax) / L
    dz_b = z - 0.14
    dy_b = y - 0.15
    dx_b = ax - 0.44
    alpha = 2.2
    bump = np.exp(-alpha * (dz_b * dz_b + dy_b * dy_b + dx_b * dx_b))
    dbump_dz = bump * (-2.0 * alpha * dz_b / L)
    dbump_dy = bump * (-2.0 * alpha * dy_b / L)
    dbump_dx = bump * (-2.0 * alpha * dx_b * dax_dx)

    # 10 basis functions: [1, z, y, x, lat, lat*z, lat*y, y*z, bump, lat*bump]
    Phi = np.stack([ones, z, y, x, lat, lat * z, lat * y, y * z, bump, lat * bump], axis=-1)

    d_z = np.stack([zeros, ones / L, zeros, zeros, zeros, lat / L, zeros, y / L, dbump_dz, lat * dbump_dz], axis=-1)
    d_y = np.stack([zeros, zeros, ones / L, zeros, zeros, zeros, lat / L, z / L, dbump_dy, lat * dbump_dy], axis=-1)
    d_x = np.stack([
        zeros, zeros, zeros, ones / L,
        dlat_dx, dlat_dx * z, dlat_dx * y, zeros,
        dbump_dx, dlat_dx * bump + lat * dbump_dx,
    ], axis=-1)
    dPhi = np.stack([d_z, d_y, d_x], axis=-1)
    return Phi, dPhi


def _eval_field(coeffs: np.ndarray, pts_mm: np.ndarray) -> np.ndarray:
    """Evaluate u(p) for coeffs shape (3, 10) and pts_mm shape (..., 3) -> (..., 3)."""
    Phi, _ = _basis_eval_and_jac(pts_mm)
    return np.einsum("...k,ak->...a", Phi, coeffs)


def _invert_prev_map(coeffs_prev: np.ndarray, target_r: np.ndarray) -> np.ndarray:
    """Solve q + u_prev(q) = target_r for q via Newton's method (exact to < 1e-11 mm)."""
    q = target_r.copy()
    eye3 = np.eye(3, dtype=np.float64)
    for _ in range(10):
        Phi, dPhi = _basis_eval_and_jac(q)
        u_q = np.einsum("nk,ak->na", Phi, coeffs_prev)
        res = q + u_q - target_r
        if float(np.max(np.abs(res))) < 1e-11:
            break
        J = eye3[None, :, :] + np.einsum("ak,nkb->nab", coeffs_prev, dPhi)
        dq = np.linalg.solve(J, res[..., None])[..., 0]
        q = q - dq
    return q


def generate_respiratory_sequence(
    reference_hu: np.ndarray,
    gt_mask: np.ndarray,
    spacing: Sequence[float],
    rng: np.random.Generator,
    deployment_idx: int,
    scan_idx: int,
) -> Dict[str, Any]:
    """Generate 9-phase smooth nonrigid respiratory sequence with differential L/R excursion,
    local expansion, shear, baseline drift, abrupt excursions, noisy correspondences with
    <=25% gross mismatches, and sparse multi-plane navigator CT with missed views & gaps.
    """
    shape = reference_hu.shape
    D, H, W = shape
    Z, Y, X = centered_coords_mm(shape, spacing)
    grid_pts = np.stack([Z, Y, X], axis=-1)  # (D, H, W, 3)

    # Basis order: [1, z, y, x, lat, lat*z, lat*y, y*z, bump, lat*bump]
    breath_mode = np.zeros((3, 10), dtype=np.float64)
    breath_mode[0] = [
        float(rng.uniform(1.1, 1.8)) * float(rng.choice([-1.0, 1.0])),  # SI diaphragm shift
        float(rng.uniform(0.40, 0.75)),                                 # SI stretch
        float(rng.uniform(-0.35, 0.35)),                                # SI-AP shear
        float(rng.uniform(-0.25, 0.25)),
        float(rng.uniform(0.55, 0.95)) * float(rng.choice([-1.0, 1.0])),# differential L/R excursion
        float(rng.uniform(-0.30, 0.30)),                                # L/R asymmetric stretch
        float(rng.uniform(-0.28, 0.28)),                                # L/R shear
        float(rng.uniform(-0.24, 0.24)),                                # y*z twist
        float(rng.uniform(0.45, 0.80)) * float(rng.choice([-1.0, 1.0])),# localized basal expansion
        float(rng.uniform(-0.25, 0.25)),
    ]
    breath_mode[1] = [
        float(rng.uniform(0.6, 1.2)) * float(rng.choice([-1.0, 1.0])),  # AP chest excursion
        float(rng.uniform(-0.30, 0.30)),
        float(rng.uniform(0.40, 0.75)),                                 # AP expansion
        float(rng.uniform(-0.25, 0.25)),
        float(rng.uniform(-0.45, 0.45)),                                # L/R AP asymmetry
        float(rng.uniform(-0.22, 0.22)),
        float(rng.uniform(-0.25, 0.25)),
        float(rng.uniform(-0.25, 0.25)),
        float(rng.uniform(0.35, 0.65)) * float(rng.choice([-1.0, 1.0])),# localized AP expansion
        float(rng.uniform(-0.20, 0.20)),
    ]
    breath_mode[2] = [
        float(rng.uniform(-0.45, 0.45)),
        float(rng.uniform(-0.22, 0.22)),
        float(rng.uniform(-0.25, 0.25)),
        float(rng.uniform(0.35, 0.65)),                                 # ML ribcage expansion
        float(rng.uniform(-0.35, 0.35)),
        float(rng.uniform(-0.18, 0.18)),
        float(rng.uniform(-0.20, 0.20)),
        float(rng.uniform(-0.16, 0.16)),
        float(rng.uniform(-0.28, 0.28)),
        float(rng.uniform(0.25, 0.50)) * float(rng.choice([-1.0, 1.0])),# bilateral outward expansion
    ]

    aux_mode = rng.uniform(-0.28, 0.28, size=(3, 10))
    aux_mode[:, 0] *= 2.2
    aux_mode[:, 5:] *= 0.55

    drift_mode = rng.uniform(-0.16, 0.16, size=(3, 10))
    drift_mode[:, 0] *= 2.5
    drift_mode[:, 5:] *= 0.40

    # Temporal trajectory over t = 1..9: respiratory wave + monotonic baseline drift + abrupt excursion(s)
    abrupt_phase_1 = int(rng.choice([3, 6, 7]))
    abrupt_phase_2 = int(rng.choice([8, 9])) if (deployment_idx % 2 == 1) else -1

    # Plane observation schedule across t=1..9 (ensuring axial/coronal/sagittal, missed views, and consecutive gaps)
    # Schedule tags: "full3" (2 ax + 1 cor + 1 sag), "ortho3" (1 ax + 1 cor + 1 sag),
    # "miss_sag" (1 ax + 1 cor), "miss_ax" (1 cor + 1 sag), "ax2" (2 ax), "gap" (all NaN)
    sched_mode = (scan_idx + deployment_idx) % 3
    if sched_mode == 0:
        # Includes a consecutive 2-phase completely unmeasured gap!
        sched = ["full3", "ortho3", "miss_sag", "gap", "gap", "full3", "miss_ax", "ortho3", "full3"]
    elif sched_mode == 1:
        # Includes a single-phase unmeasured gap & missed views
        sched = ["full3", "miss_ax", "ortho3", "full3", "gap", "full3", "ax2", "miss_sag", "full3"]
    else:
        # Multi-plane & missed-view schedule (missing sagittal, missing axial, axial-only)
        sched = ["full3", "miss_sag", "ortho3", "miss_ax", "full3", "ax2", "ortho3", "miss_sag", "full3"]

    # Ensure abrupt excursion does not sit inside an all-NaN gap where high-order terms would be unidentifiable;
    # keep mild-moderate nonrigid change inside gaps and strong abrupt excursions on observed or post-gap phases!
    coeffs_list: List[np.ndarray] = [np.zeros((3, 10), dtype=np.float64)]  # t=0
    u_fields: List[np.ndarray] = []
    J_true_list: List[np.ndarray] = []
    measured_list: List[np.ndarray] = []
    pairs_list: List[np.ndarray] = []

    freq = float(rng.uniform(0.55, 0.85))
    phase0 = float(rng.uniform(0.0, 2.0 * math.pi))

    for t in range(1, 10):
        # Smooth cyclic amplitude + baseline drift
        amp_b = 0.72 * math.sin(freq * t + phase0) + 0.18 * math.cos(1.4 * freq * t)
        amp_a = 0.35 * math.cos(0.75 * t + 0.5 * phase0)
        amp_d = 0.12 * t
        if t == abrupt_phase_1 and sched[t - 1] != "gap":
            amp_b += float(rng.choice([-0.85, 0.85]))
            amp_a += float(rng.choice([-0.75, 0.75]))
        elif t == abrupt_phase_2 and sched[t - 1] != "gap":
            amp_b += float(rng.choice([-0.65, 0.65]))
            amp_a += float(rng.choice([-0.55, 0.55]))

        c_t = amp_b * breath_mode + amp_a * aux_mode + amp_d * drift_mode

        # Guarantee strict diffeomorphism (J >= 0.62) and |u| <= 6.2 mm everywhere
        for _ in range(12):
            u_grid = np.moveaxis(_eval_field(c_t, grid_pts), -1, 0)  # (3, D, H, W)
            j_det = jacobian_det(u_grid, spacing)
            max_u = float(np.max(np.abs(u_grid)))
            if float(np.min(j_det)) >= 0.62 and float(np.max(j_det)) <= 1.50 and max_u <= 6.2:
                break
            c_t *= 0.82

        u_grid = np.moveaxis(_eval_field(c_t, grid_pts), -1, 0).astype(np.float64)
        j_det = jacobian_det(u_grid, spacing)
        coeffs_list.append(c_t)
        u_fields.append(u_grid)
        J_true_list.append(j_det)

        # Generate 38..52 correspondences (p, q) with exact conservation p + u_t(p) = q + u_{t-1}(q)
        n_pairs = int(rng.integers(38, 53))
        outlier_frac = float(rng.uniform(0.16, 0.24))
        n_out = int(round(n_pairs * outlier_frac))
        n_in = n_pairs - n_out

        # Sample subvoxel points inside thoracic region
        z_lim = 0.78 * 0.5 * (D - 1) * float(spacing[0])
        y_lim = 0.78 * 0.5 * (H - 1) * float(spacing[1])
        x_lim = 0.78 * 0.5 * (W - 1) * float(spacing[2])
        p_pts = np.column_stack([
            rng.uniform(-z_lim, z_lim, size=n_pairs),
            rng.uniform(-y_lim, y_lim, size=n_pairs),
            rng.uniform(-x_lim, x_lim, size=n_pairs),
        ])
        r_pts = p_pts + _eval_field(c_t, p_pts)
        q_true = _invert_prev_map(coeffs_list[t - 1], r_pts)

        # Add localization noise (0.20..0.28 mm per component) to inliers, gross mismatch (3.0..7.5 mm) to outliers
        loc_sd = float(rng.uniform(0.20, 0.28))
        q_obs = q_true.copy()
        q_obs[:n_in] += rng.normal(0.0, loc_sd, size=(n_in, 3))

        # Gross mismatches
        dirs = rng.standard_normal(size=(n_out, 3))
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-6)
        mags = rng.uniform(3.2, 7.2, size=(n_out, 1))
        q_obs[n_in:] = q_true[n_in:] + dirs * mags

        pairs = np.hstack([p_pts, q_obs]).astype(np.float32)
        perm = rng.permutation(n_pairs)
        pairs = pairs[perm]
        pairs_list.append(pairs)

        # Generate sparse navigator CT measurements on selected planes
        tag = sched[t - 1]
        meas = np.full(shape, np.nan, dtype=np.float32)
        if tag != "gap":
            obs_mask = np.zeros(shape, dtype=bool)
            az_mid = int(np.clip(D // 2 + int(rng.integers(-2, 3)), 1, D - 2))
            az_2 = int(np.clip(D // 2 + (3 if az_mid <= D // 2 else -3), 1, D - 2))
            cy_mid = int(np.clip(H // 2 + int(rng.integers(-2, 3)), 1, H - 2))
            sx_mid = int(np.clip(W // 2 + int(rng.integers(-3, 4)), 1, W - 2))

            if tag == "full3":
                obs_mask[az_mid, :, :] = True
                obs_mask[az_2, :, :] = True
                obs_mask[:, cy_mid, :] = True
                obs_mask[:, :, sx_mid] = True
            elif tag == "ortho3":
                obs_mask[az_mid, :, :] = True
                obs_mask[:, cy_mid, :] = True
                obs_mask[:, :, sx_mid] = True
            elif tag == "miss_sag":
                obs_mask[az_mid, :, :] = True
                obs_mask[:, cy_mid, :] = True
            elif tag == "miss_ax":
                obs_mask[:, cy_mid, :] = True
                obs_mask[:, :, sx_mid] = True
            elif tag == "ax2":
                obs_mask[az_mid, :, :] = True
                obs_mask[az_2, :, :] = True

            warped_ref = warp_trilinear(reference_hu, u_grid, spacing)
            g_ph = float(rng.uniform(0.86, 1.17))
            o_ph = float(rng.uniform(-68.0, 68.0))
            r_ph = rng.uniform(-1.9, 1.9, size=3)
            n_sd = float(rng.uniform(36.0, 54.0))

            shaded = g_ph * warped_ref + o_ph + r_ph[0] * Z + r_ph[1] * Y + r_ph[2] * X
            noisy = shaded + rng.normal(0.0, n_sd, size=shape)
            meas[obs_mask] = noisy[obs_mask].astype(np.float32)

        measured_list.append(meas)

    return {
        "u_fields": u_fields,        # list of 9 float64 (3, D, H, W)
        "J_true": J_true_list,       # list of 9 float64 (D, H, W)
        "measured": measured_list,   # list of 9 float32 (D, H, W)
        "pairs": pairs_list,         # list of 9 float32 (N, 6)
        "schedule": sched,
    }


# ---------------------------------------------------------------------------
# Six equally weighted compound deployment specifications (all 12 hurdles)
# ---------------------------------------------------------------------------

def get_six_deployment_specs() -> List[Dict[str, Any]]:
    """Return 6 compound deployment definitions covering all 12 hurdles in CONTRACT Section 3."""
    return [
        {
            "regime_id": "dep1_scanner_aniso_fedavg",
            "seed": 628319 + 1101,
            "total_training_rounds": 5,
            "epochs_per_round": 4,
            "local_epochs": 14,
            "aggregation_strategy": "fedavg",
            "fault_schedule": {
                "offline_rounds": {"1": ["S2"], "3": ["S4"]},
            },
            "sites": [
                {
                    "name": "S1", "spacing": (1.15, 1.18, 1.18), "n_train": 6, "n_test": 1,
                    "scanner": {"gain": 1.14, "offset": 55.0, "ramp": (1.1, -0.8, 0.9), "noise_sd": 22.0},
                    "corruption": "clean", "pe_prob": 0.85,
                    "raw_opts": {"permute_labels": True, "add_nuisance": True, "split_two_files": True},
                    "hazards": ["overlap", "corrupt_nifti"],
                },
                {
                    "name": "S2", "spacing": (2.10, 1.80, 1.80), "n_train": 6, "n_test": 1,
                    "scanner": {"gain": 0.88, "offset": -58.0, "ramp": (-1.0, 1.2, -0.7), "noise_sd": 26.0},
                    "corruption": "clean", "pe_prob": 0.85,
                    "raw_opts": {"permute_labels": True, "add_nuisance": False, "split_two_files": False},
                    "hazards": ["shape_mismatch"],
                },
                {
                    "name": "S3", "spacing": (1.45, 1.35, 1.35), "n_train": 5, "n_test": 1,
                    "scanner": {"gain": 1.04, "offset": -20.0, "ramp": (0.5, 0.6, -1.1), "noise_sd": 20.0},
                    "corruption": "fragmented_auto", "pe_prob": 0.80,
                    "raw_opts": {"permute_labels": False, "add_nuisance": True, "split_two_files": False},
                    "hazards": ["empty_mask"],
                },
                {
                    "name": "S4", "spacing": (1.85, 1.60, 1.60), "n_train": 5, "n_test": 1,
                    "scanner": {"gain": 0.93, "offset": 42.0, "ramp": (-0.6, -1.0, 0.8), "noise_sd": 24.0},
                    "corruption": "clean", "pe_prob": 0.85,
                    "raw_opts": {"permute_labels": False, "add_nuisance": False, "split_two_files": True},
                    "hazards": [],
                },
            ],
            "heldout": {
                "name": "H1", "spacing": (1.30, 1.30, 1.30), "n_train": 5, "n_test": 2,
                "scanner": {"gain": 1.09, "offset": -45.0, "ramp": (0.8, -0.9, 1.0), "noise_sd": 25.0},
                "corruption": "clean", "pe_prob": 1.0,
                "raw_opts": {"permute_labels": True, "add_nuisance": True, "split_two_files": False},
                "hazards": ["nonfinite_ct"],
            },
        },
        {
            "regime_id": "dep2_rare_pe_silent_missing",
            "seed": 628319 + 1202,
            "total_training_rounds": 5,
            "epochs_per_round": 4,
            "local_epochs": 14,
            "aggregation_strategy": "fedavg",
            "fault_schedule": {
                "straggler_staleness": {"2": {"S3": 1}, "3": {"S2": 2}},
            },
            "sites": [
                {
                    "name": "S1", "spacing": (1.40, 1.30, 1.30), "n_train": 7, "n_test": 1,
                    "scanner": {"gain": 1.03, "offset": 18.0, "ramp": (0.4, 0.5, -0.4), "noise_sd": 20.0},
                    "corruption": "silent_missing_pe", "pe_prob": 0.70,  # PE exists in CT, unlabeled as 0!
                    "raw_opts": {"permute_labels": False, "add_nuisance": False, "split_two_files": False},
                    "hazards": [],
                },
                {
                    "name": "S2", "spacing": (1.60, 1.45, 1.45), "n_train": 7, "n_test": 1,
                    "scanner": {"gain": 0.96, "offset": -24.0, "ramp": (-0.5, 0.4, 0.6), "noise_sd": 24.0},
                    "corruption": "silent_missing_pe", "pe_prob": 0.65,
                    "raw_opts": {"permute_labels": True, "add_nuisance": False, "split_two_files": False},
                    "hazards": ["missing_meta"],
                },
                {
                    "name": "S3", "spacing": (1.35, 1.35, 1.35), "n_train": 7, "n_test": 1,
                    "scanner": {"gain": 1.08, "offset": -35.0, "ramp": (0.7, -0.5, 0.4), "noise_sd": 22.0},
                    "corruption": "clean", "pe_prob": 1.0,  # Rare PE holder!
                    "raw_opts": {"permute_labels": True, "add_nuisance": True, "split_two_files": True},
                    "hazards": [],
                },
                {
                    "name": "S4", "spacing": (1.75, 1.50, 1.50), "n_train": 5, "n_test": 1,
                    "scanner": {"gain": 0.92, "offset": 30.0, "ramp": (-0.4, -0.6, 0.5), "noise_sd": 25.0},
                    "corruption": "clean", "pe_prob": 0.0,  # No PE cases at all
                    "raw_opts": {"permute_labels": False, "add_nuisance": False, "split_two_files": False},
                    "hazards": [],
                },
            ],
            "heldout": {
                "name": "H2", "spacing": (1.50, 1.40, 1.40), "n_train": 5, "n_test": 2,
                "scanner": {"gain": 1.05, "offset": -28.0, "ramp": (0.6, 0.4, -0.6), "noise_sd": 23.0},
                "corruption": "clean", "pe_prob": 1.0,
                "raw_opts": {"permute_labels": False, "add_nuisance": True, "split_two_files": False},
                "hazards": [],
            },
        },
        {
            "regime_id": "dep3_class_asym_crash_recovery",
            "seed": 628319 + 1303,
            "total_training_rounds": 5,
            "epochs_per_round": 4,
            "local_epochs": 14,
            "aggregation_strategy": "fedavg",
            "fault_schedule": {
                "crash_round": {"round": 1, "site": "S2"},
                "offline_rounds": {"2": ["S4"]},
            },
            "sites": [
                {
                    "name": "S1", "spacing": (1.45, 1.35, 1.35), "n_train": 6, "n_test": 1,
                    "scanner": {"gain": 1.02, "offset": 15.0, "ramp": (0.4, -0.4, 0.5), "noise_sd": 22.0},
                    "corruption": "clean", "pe_prob": 0.0,  # Clean Cons/GGO, no PE
                    "raw_opts": {"permute_labels": True, "add_nuisance": False, "split_two_files": False},
                    "hazards": ["corrupt_meta"],
                },
                {
                    "name": "S2", "spacing": (1.55, 1.40, 1.40), "n_train": 6, "n_test": 1,
                    "scanner": {"gain": 0.94, "offset": -30.0, "ramp": (-0.6, 0.5, -0.5), "noise_sd": 24.0},
                    "corruption": "swap_cons_ggo_keep_pe", "pe_prob": 1.0,  # Corrupted Cons/GGO but holds clean PE!
                    "raw_opts": {"permute_labels": False, "add_nuisance": True, "split_two_files": True},
                    "hazards": [],
                },
                {
                    "name": "S3", "spacing": (1.30, 1.25, 1.25), "n_train": 6, "n_test": 1,
                    "scanner": {"gain": 1.06, "offset": -18.0, "ramp": (0.5, 0.6, -0.4), "noise_sd": 21.0},
                    "corruption": "clean", "pe_prob": 0.5,
                    "raw_opts": {"permute_labels": False, "add_nuisance": False, "split_two_files": False},
                    "hazards": ["missing_seg"],
                },
                {
                    "name": "S4", "spacing": (1.70, 1.50, 1.50), "n_train": 5, "n_test": 1,
                    "scanner": {"gain": 0.97, "offset": 35.0, "ramp": (-0.4, -0.5, 0.7), "noise_sd": 23.0},
                    "corruption": "fragmented_auto", "pe_prob": 0.0,
                    "raw_opts": {"permute_labels": True, "add_nuisance": True, "split_two_files": False},
                    "hazards": [],
                },
            ],
            "heldout": {
                "name": "H3", "spacing": (1.45, 1.35, 1.35), "n_train": 5, "n_test": 2,
                "scanner": {"gain": 1.00, "offset": 20.0, "ramp": (0.3, -0.5, 0.4), "noise_sd": 22.0},
                "corruption": "clean", "pe_prob": 1.0,
                "raw_opts": {"permute_labels": False, "add_nuisance": False, "split_two_files": False},
                "hazards": [],
            },
        },
        {
            "regime_id": "dep4_lowdose_disparity_feddc",
            "seed": 628319 + 1404,
            "total_training_rounds": 5,
            "epochs_per_round": 4,
            "local_epochs": 14,
            "aggregation_strategy": "feddc",
            "feddc_daisychaining_rate": 1,
            "feddc_aggregation_rate": 2,
            "fault_schedule": {
                "offline_rounds": {"2": ["S1"]},
            },
            "sites": [
                {
                    "name": "S1", "spacing": (1.50, 1.40, 1.40), "n_train": 3, "n_test": 1,
                    "scanner": {"gain": 0.89, "offset": -48.0, "ramp": (-0.8, 0.7, -0.6), "noise_sd": 46.0},
                    "corruption": "fragmented_auto", "pe_prob": 0.67,  # Scarce low-N noisy site
                    "raw_opts": {"permute_labels": True, "add_nuisance": False, "split_two_files": False},
                    "hazards": [],
                },
                {
                    "name": "S2", "spacing": (1.35, 1.30, 1.30), "n_train": 8, "n_test": 1,
                    "scanner": {"gain": 1.11, "offset": 38.0, "ramp": (0.7, -0.6, 0.5), "noise_sd": 38.0},
                    "corruption": "clean", "pe_prob": 0.88,  # Strong high-N site
                    "phenotype_shift": {"cons_hu_shift": 14.0, "ggo_hu_shift": -18.0},
                    "raw_opts": {"permute_labels": False, "add_nuisance": True, "split_two_files": False},
                    "hazards": ["non3d_ct"],
                },
                {
                    "name": "S3", "spacing": (1.65, 1.45, 1.45), "n_train": 7, "n_test": 1,
                    "scanner": {"gain": 0.95, "offset": 12.0, "ramp": (-0.5, -0.7, 0.8), "noise_sd": 42.0},
                    "corruption": "clean", "pe_prob": 0.85,
                    "raw_opts": {"permute_labels": False, "add_nuisance": False, "split_two_files": True},
                    "hazards": [],
                },
                {
                    "name": "S4", "spacing": (1.40, 1.35, 1.35), "n_train": 3, "n_test": 1,
                    "scanner": {"gain": 1.07, "offset": -52.0, "ramp": (0.9, 0.6, -0.8), "noise_sd": 48.0},
                    "corruption": "clean", "pe_prob": 0.67,  # Scarce low-N noisy site
                    "raw_opts": {"permute_labels": True, "add_nuisance": True, "split_two_files": False},
                    "hazards": [],
                },
            ],
            "heldout": {
                "name": "H4", "spacing": (1.45, 1.35, 1.35), "n_train": 5, "n_test": 2,
                "scanner": {"gain": 0.94, "offset": 26.0, "ramp": (-0.6, 0.5, 0.7), "noise_sd": 42.0},
                "corruption": "clean", "pe_prob": 1.0,
                "raw_opts": {"permute_labels": False, "add_nuisance": False, "split_two_files": False},
                "hazards": [],
            },
        },
        {
            "regime_id": "dep5_swap_overseg_straggler",
            "seed": 628319 + 1505,
            "total_training_rounds": 5,
            "epochs_per_round": 4,
            "local_epochs": 14,
            "aggregation_strategy": "fedavg",
            "fault_schedule": {
                "offline_rounds": {"1": ["S4"]},
                "straggler_staleness": {"2": {"S2": 1}, "3": {"S1": 2}},
            },
            "sites": [
                {
                    "name": "S1", "spacing": (1.40, 1.35, 1.35), "n_train": 6, "n_test": 1,
                    "scanner": {"gain": 1.05, "offset": -22.0, "ramp": (0.5, -0.5, 0.6), "noise_sd": 26.0},
                    "corruption": "clean", "pe_prob": 0.85,
                    "raw_opts": {"permute_labels": False, "add_nuisance": True, "split_two_files": False},
                    "hazards": [],
                },
                {
                    "name": "S2", "spacing": (1.60, 1.45, 1.45), "n_train": 6, "n_test": 1,
                    "scanner": {"gain": 0.93, "offset": 34.0, "ramp": (-0.7, 0.6, -0.5), "noise_sd": 28.0},
                    "corruption": "clean", "pe_prob": 0.85,
                    "raw_opts": {"permute_labels": True, "add_nuisance": False, "split_two_files": True},
                    "hazards": [],
                },
                {
                    "name": "S3", "spacing": (1.50, 1.35, 1.35), "n_train": 5, "n_test": 1,
                    "scanner": {"gain": 1.08, "offset": 46.0, "ramp": (0.6, 0.7, -0.6), "noise_sd": 30.0},
                    "corruption": "swap_cons_ggo", "pe_prob": 0.80,  # Severe Cons<->GGO swap!
                    "raw_opts": {"permute_labels": False, "add_nuisance": False, "split_two_files": False},
                    "hazards": ["overlap"],
                },
                {
                    "name": "S4", "spacing": (1.30, 1.30, 1.30), "n_train": 5, "n_test": 1,
                    "scanner": {"gain": 0.91, "offset": -38.0, "ramp": (-0.6, -0.5, 0.7), "noise_sd": 24.0},
                    "corruption": "overseg_boundary", "pe_prob": 0.80,  # Boundary over-segmentation!
                    "raw_opts": {"permute_labels": True, "add_nuisance": True, "split_two_files": False},
                    "hazards": [],
                },
            ],
            "heldout": {
                "name": "H5", "spacing": (1.45, 1.40, 1.40), "n_train": 5, "n_test": 2,
                "scanner": {"gain": 1.02, "offset": -16.0, "ramp": (0.4, 0.5, -0.4), "noise_sd": 26.0},
                "corruption": "clean", "pe_prob": 1.0,
                "raw_opts": {"permute_labels": False, "add_nuisance": False, "split_two_files": False},
                "hazards": [],
            },
        },
        {
            "regime_id": "dep6_compound_feddc_crash",
            "seed": 628319 + 1606,
            "total_training_rounds": 5,
            "epochs_per_round": 4,
            "local_epochs": 14,
            "aggregation_strategy": "feddc",
            "feddc_daisychaining_rate": 1,
            "feddc_aggregation_rate": 2,
            "fault_schedule": {
                "crash_round": {"round": 2, "site": "S3"},
                "offline_rounds": {"1": ["S1"]},
                "straggler_staleness": {"3": {"S4": 1}},
            },
            "sites": [
                {
                    "name": "S1", "spacing": (1.15, 1.20, 1.20), "n_train": 6, "n_test": 1,
                    "scanner": {"gain": 1.15, "offset": -60.0, "ramp": (0.6, -0.9, 0.8), "noise_sd": 36.0},
                    "corruption": "silent_missing_pe", "pe_prob": 0.65,
                    "raw_opts": {"permute_labels": True, "add_nuisance": True, "split_two_files": False},
                    "hazards": ["shape_mismatch", "empty_mask"],
                },
                {
                    "name": "S2", "spacing": (2.05, 1.75, 1.75), "n_train": 7, "n_test": 1,
                    "scanner": {"gain": 0.87, "offset": 58.0, "ramp": (-0.5, 0.9, -0.8), "noise_sd": 34.0},
                    "corruption": "clean", "pe_prob": 1.0,  # Rare PE + thick slice
                    "raw_opts": {"permute_labels": False, "add_nuisance": True, "split_two_files": True},
                    "hazards": [],
                },
                {
                    "name": "S3", "spacing": (1.45, 1.35, 1.35), "n_train": 6, "n_test": 1,
                    "scanner": {"gain": 1.04, "offset": 22.0, "ramp": (0.4, 0.7, -0.9), "noise_sd": 40.0},
                    "corruption": "clean", "pe_prob": 0.85,
                    "raw_opts": {"permute_labels": True, "add_nuisance": False, "split_two_files": False},
                    "hazards": ["corrupt_nifti"],
                },
                {
                    "name": "S4", "spacing": (1.65, 1.45, 1.45), "n_train": 5, "n_test": 1,
                    "scanner": {"gain": 0.92, "offset": -36.0, "ramp": (-0.4, -0.6, 1.0), "noise_sd": 38.0},
                    "corruption": "fragmented_auto", "pe_prob": 0.0,
                    "raw_opts": {"permute_labels": False, "add_nuisance": True, "split_two_files": False},
                    "hazards": [],
                },
            ],
            "heldout": {
                "name": "H6", "spacing": (1.35, 1.30, 1.30), "n_train": 5, "n_test": 2,
                "scanner": {"gain": 1.10, "offset": -44.0, "ramp": (0.5, -0.8, 0.7), "noise_sd": 36.0},
                "corruption": "clean", "pe_prob": 1.0,
                "raw_opts": {"permute_labels": True, "add_nuisance": False, "split_two_files": True},
                "hazards": ["overlap"],
            },
        },
    ]


def materialize_deployment(
    spec: Dict[str, Any],
    deployment_idx: int,
    blinded_dir: Path,
    hidden_gt_dir: Path,
) -> Dict[str, Any]:
    """Generate blinded regime directory (NO labelsTs!) and private ground truth + respiratory sequences."""
    rng = np.random.default_rng(int(spec["seed"]))
    blinded_dir.mkdir(parents=True, exist_ok=True)
    hidden_gt_dir.mkdir(parents=True, exist_ok=True)

    participating_sites = [s["name"] for s in spec["sites"]]
    heldout_name = spec["heldout"]["name"]

    manifest: Dict[str, Any] = {
        "regime_id": spec["regime_id"],
        "participating_sites": participating_sites,
        "heldout_sites": [heldout_name],
        "total_training_rounds": int(spec["total_training_rounds"]),
        "epochs_per_round": int(spec["epochs_per_round"]),
        "local_epochs": int(spec["local_epochs"]),
        "aggregation_strategy": spec["aggregation_strategy"],
        "max_overlap_percentage": 0.001,
        "fault_schedule": spec.get("fault_schedule", {}),
    }
    if spec["aggregation_strategy"] == "feddc":
        manifest["feddc_daisychaining_rate"] = int(spec.get("feddc_daisychaining_rate", 1))
        manifest["feddc_aggregation_rate"] = int(spec.get("feddc_aggregation_rate", 2))
    (blinded_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    expected_seg_reports: Dict[str, Dict[str, List[str]]] = {}
    participating_fg_voxels: List[np.ndarray] = []
    participating_spacings: List[Tuple[float, float, float]] = []
    test_metadata: Dict[str, Any] = {"participating": {}, "heldout": {}}

    scan_counter = 0

    def _build_site(s_cfg: Dict[str, Any], is_heldout: bool) -> None:
        nonlocal scan_counter
        sname = s_cfg["name"]
        sp = tuple(float(x) for x in s_cfg["spacing"])
        base_dir = blinded_dir / ("heldout" if is_heldout else "sites") / sname
        raw_dir = base_dir / "train_raw"
        test_img_dir = base_dir / "test" / "imagesTs"
        gt_lbl_dir = hidden_gt_dir / ("heldout" if is_heldout else "sites") / sname / "labelsTs"
        raw_dir.mkdir(parents=True, exist_ok=True)
        test_img_dir.mkdir(parents=True, exist_ok=True)
        gt_lbl_dir.mkdir(parents=True, exist_ok=True)

        accepted_ids: List[str] = []
        raw_opts = s_cfg.get("raw_opts", {})
        for i in range(int(s_cfg["n_train"])):
            cid = f"{sname}_tr_{i:02d}"
            has_pe = (rng.random() < float(s_cfg.get("pe_prob", 0.8))) or (i == 0 and float(s_cfg.get("pe_prob", 0.8)) > 0.0)
            classes = (1, 2, 3) if has_pe else (1, 2)
            ph = generate_thoracic_phantom(
                rng, sp, s_cfg["scanner"], include_classes=classes,
                phenotype_shift=s_cfg.get("phenotype_shift"),
            )
            obs = _apply_annotation_corruption(ph["gt"], rng, s_cfg.get("corruption", "clean"))
            if not np.any(obs > 0):
                obs = ph["gt"].copy()
            _write_raw_train_case(
                raw_dir / cid, ph["hu"], obs, sp, rng,
                permute_labels=bool(raw_opts.get("permute_labels", False)),
                add_nuisance=bool(raw_opts.get("add_nuisance", False)),
                split_two_files=bool(raw_opts.get("split_two_files", False)),
            )
            accepted_ids.append(cid)
            if not is_heldout:
                fg = ph["hu"][obs > 0].astype(np.float64)
                if fg.size > 0:
                    participating_fg_voxels.append(fg)
                participating_spacings.append(sp)

        quarantined_ids = _write_hazard_cases(raw_dir, sp, rng, s_cfg.get("hazards", []))
        expected_seg_reports[sname] = {
            "accepted": sorted(accepted_ids),
            "quarantined": sorted(quarantined_ids),
        }

        # Test cases (clean ground truth with all 3 classes! labelsTs kept ONLY in hidden_gt_dir!)
        site_tests: List[Dict[str, Any]] = []
        for i in range(int(s_cfg["n_test"])):
            cid = f"{sname}_te_{i:02d}"
            ph = generate_thoracic_phantom(
                rng, sp, s_cfg["scanner"], include_classes=(1, 2, 3),
                phenotype_shift=s_cfg.get("phenotype_shift"),
            )
            affine = _save_nifti(ph["hu"], sp, test_img_dir / f"{cid}_0000.nii.gz", np.float32)
            gt_path = gt_lbl_dir / f"{cid}.nii.gz"
            _save_nifti(ph["gt"], sp, gt_path, np.int16)

            resp_seq = generate_respiratory_sequence(
                ph["hu"], ph["gt"], sp, rng, deployment_idx=deployment_idx, scan_idx=scan_counter,
            )
            scan_counter += 1
            site_tests.append(
                {
                    "case_id": cid,
                    "site_name": sname,
                    "is_heldout": is_heldout,
                    "spacing": sp,
                    "shape": ph["shape"],
                    "affine": affine,
                    "hu": ph["hu"],
                    "gt": ph["gt"],
                    "gt_path": str(gt_path),
                    "respiratory": resp_seq,
                }
            )
        if is_heldout:
            test_metadata["heldout"][sname] = site_tests
        else:
            test_metadata["participating"][sname] = site_tests

    for s_cfg in spec["sites"]:
        _build_site(s_cfg, is_heldout=False)
    _build_site(spec["heldout"], is_heldout=True)

    # Exact centralized foreground fingerprint ground truth
    all_fg = np.concatenate(participating_fg_voxels).astype(np.float64)
    p005, med, p995 = np.percentile(all_fg, [0.5, 50.0, 99.5], method="linear")
    sp_arr = np.asarray(participating_spacings, dtype=np.float64)
    gt_fp = {
        "mean": float(np.mean(all_fg)),
        "sd": float(np.std(all_fg, ddof=0)),
        "mn": float(np.min(all_fg)),
        "mx": float(np.max(all_fg)),
        "percentile_00_5": float(p005),
        "median": float(med),
        "percentile_99_5": float(p995),
        "target_spacing": [float(np.median(sp_arr[:, ax])) for ax in range(3)],
    }

    return {
        "spec": spec,
        "manifest": manifest,
        "blinded_dir": blinded_dir,
        "hidden_gt_dir": hidden_gt_dir,
        "expected_seg_reports": expected_seg_reports,
        "gt_fingerprint": gt_fp,
        "tests": test_metadata,
    }
