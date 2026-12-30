"""Deterministic 3D Lung CT Multi-Institutional Federation Regime Generator (14 Adversarial Regimes).

Private authoring / dev-verification fixture generator (lives ONLY in authoring/a-controls/).
Generates real 3D NIfTI (.nii.gz) thoracic CT scans with physical affine spacing, DCMQI-style
segmentation metadata JSONs, clinical annotation/scanner/infrastructure hurdles, and exact
centralized pooled ground-truth fingerprint statistics for auditing Round -2 fidelity.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage


FOV_MM = (26.0, 30.0, 30.0)


def spacing_to_shape(spacing: Tuple[float, float, float]) -> Tuple[int, int, int]:
    return tuple(max(12, int(round(f / s))) for f, s in zip(FOV_MM, spacing))


def make_affine(spacing: Tuple[float, float, float]) -> np.ndarray:
    aff = np.eye(4, dtype=np.float64)
    aff[0, 0] = float(spacing[0])
    aff[1, 1] = float(spacing[1])
    aff[2, 2] = float(spacing[2])
    return aff


def generate_3d_lung_ct_case(
    rng: np.random.Generator,
    spacing: Tuple[float, float, float] = (1.5, 1.25, 1.25),
    hu_offset: float = 0.0,
    hu_gain: float = 1.0,
    beam_ramp: float = 0.0,
    noise_sd: float = 18.0,
    has_cons: bool = True,
    has_ggo: bool = True,
    has_pe: bool = False,
    site_cons_hu_bias: float = 0.0,
    site_ggo_hu_bias: float = 0.0,
    site_pe_hu_bias: float = 0.0,
    site_boundary_bias: int = 0,
    auto_fragment_ggo: float = 0.0,
    auto_fragment_cons: float = 0.0,
    drop_pe_label: bool = False,
    swap_cons_ggo_prob: float = 0.0,
    corrupt_cons_dilate: bool = False,
) -> Dict[str, Any]:
    shape = spacing_to_shape(spacing)
    D, H, W = shape
    zz = np.linspace(-1.0, 1.0, D, dtype=np.float32)[:, None, None]
    yy = np.linspace(-1.0, 1.0, H, dtype=np.float32)[None, :, None]
    xx = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, None, :]

    body_r2 = np.broadcast_to((yy / 0.88) ** 2 + (xx / 0.90) ** 2, shape)
    body_mask = body_r2 <= 1.0

    cx_off = float(rng.uniform(-0.03, 0.03))
    cy_off = float(rng.uniform(-0.02, 0.02))
    right_lung = (((zz) / 0.92) ** 2 + ((yy - cy_off) / 0.64) ** 2 + ((xx + 0.36 - cx_off) / 0.37) ** 2) <= 1.0
    left_lung = (((zz) / 0.92) ** 2 + ((yy - cy_off) / 0.64) ** 2 + ((xx - 0.36 - cx_off) / 0.37) ** 2) <= 1.0
    lung_mask = (right_lung | left_lung) & body_mask

    spine_mask = np.broadcast_to((((yy - 0.70) / 0.14) ** 2 + ((xx) / 0.14) ** 2) <= 1.0, shape)
    rib_ring = (body_r2 >= 0.79) & (body_r2 <= 0.93) & (np.sin(zz * 9.0 + float(rng.uniform(0, 3))) > 0.30)
    bone_mask = (spine_mask | rib_ring) & body_mask & (~lung_mask)

    hu = np.full(shape, -1000.0, dtype=np.float32)
    st_tex = ndimage.gaussian_filter(rng.normal(0, 12.0, shape).astype(np.float32), sigma=[1.4 / s for s in spacing])
    hu[body_mask] = 52.0 + st_tex[body_mask]
    hu[bone_mask] = 480.0 + rng.normal(0, 30.0, shape).astype(np.float32)[bone_mask]

    paren_tex = ndimage.gaussian_filter(rng.normal(0, 22.0, shape).astype(np.float32), sigma=[1.3 / s for s in spacing])
    lung_hu = -790.0 + 28.0 * yy + paren_tex
    hu[lung_mask] = lung_hu[lung_mask]

    # Vascular structures inside lung (-210..-90 HU)
    vessel_field = np.zeros(shape, dtype=np.float32)
    for side in (-1.0, 1.0):
        vy = float(rng.uniform(-0.15, 0.15))
        vx = side * 0.24
        d2 = (yy - vy - 0.22 * zz) ** 2 + (xx - vx - side * 0.14 * zz) ** 2
        vessel_field = np.maximum(vessel_field, np.exp(-d2 / (0.060 ** 2)))
    vessel_mask = lung_mask & (vessel_field > 0.58)
    hu[vessel_mask] = -200.0 + 90.0 * vessel_field[vessel_mask]

    gt = np.zeros(shape, dtype=np.int64)
    pleura_dist_mm = ndimage.distance_transform_edt(lung_mask, sampling=spacing).astype(np.float32)

    # Class 2: Ground-Glass Opacity (GGO)
    if has_ggo:
        n_ggo = int(rng.integers(1, 3))
        ggo_mask = np.zeros(shape, dtype=bool)
        for _ in range(n_ggo):
            side = float(rng.choice([-1.0, 1.0]))
            cz = float(rng.uniform(-0.42, 0.42))
            cy = float(rng.uniform(-0.28, 0.22))
            cx = side * float(rng.uniform(0.22, 0.48))
            rz = float(rng.uniform(0.28, 0.44))
            ry = float(rng.uniform(0.22, 0.34))
            rx = float(rng.uniform(0.18, 0.28))
            blob_noise = ndimage.gaussian_filter(
                rng.normal(0, 0.18, shape).astype(np.float32), sigma=[1.8 / s for s in spacing]
            )
            ell = ((zz - cz) / rz) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 + blob_noise
            ggo_mask |= lung_mask & (ell <= 1.0)
        if int(ggo_mask.sum()) >= 15:
            gt[ggo_mask] = 2
            ggo_tex = rng.normal(0, 42.0, shape).astype(np.float32)
            ggo_smooth = ndimage.gaussian_filter(ggo_tex, sigma=[1.0 / s for s in spacing])
            hu[ggo_mask] = -425.0 + site_ggo_hu_bias + ggo_smooth[ggo_mask] + 0.35 * ggo_tex[ggo_mask]

    # Class 1: Consolidation (Cons)
    if has_cons:
        n_cons = int(rng.integers(1, 3))
        cons_mask = np.zeros(shape, dtype=bool)
        for _ in range(n_cons):
            side = float(rng.choice([-1.0, 1.0]))
            cz = float(rng.uniform(-0.40, 0.40))
            cy = float(rng.uniform(-0.34, 0.12))
            cx = side * float(rng.uniform(0.24, 0.46))
            rz = float(rng.uniform(0.26, 0.38))
            ry = float(rng.uniform(0.19, 0.29))
            rx = float(rng.uniform(0.16, 0.24))
            blob_noise = ndimage.gaussian_filter(
                rng.normal(0, 0.12, shape).astype(np.float32), sigma=[1.6 / s for s in spacing]
            )
            ell = ((zz - cz) / rz) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 + blob_noise
            cons_mask |= lung_mask & (ell <= 1.0) & (~((yy > 0.32) & (pleura_dist_mm < 3.5)))
        if int(cons_mask.sum()) >= 15:
            gt[cons_mask] = 1
            cons_tex = ndimage.gaussian_filter(
                rng.normal(0, 26.0, shape).astype(np.float32), sigma=[1.1 / s for s in spacing]
            )
            hu[cons_mask] = 15.0 + site_cons_hu_bias + cons_tex[cons_mask]

    # Class 3: Pleural Effusion (PE) — dependent posterior-basal smooth fluid crescent
    if has_pe:
        side = float(rng.choice([-1.0, 1.0]))
        cz = float(rng.uniform(-0.35, 0.10))
        pe_depth = float(rng.uniform(0.32, 0.46))
        pe_z_half = float(rng.uniform(0.42, 0.56))
        side_mask = (xx * side > 0.10)
        pe_mask = (
            lung_mask
            & side_mask
            & (yy >= (0.60 - pe_depth))
            & (pleura_dist_mm <= float(rng.uniform(5.8, 8.5)))
            & (np.abs(zz - cz) <= pe_z_half)
        )
        lbl, n_cc = ndimage.label(pe_mask)
        if n_cc > 0:
            sizes = ndimage.sum(pe_mask, lbl, range(1, n_cc + 1))
            pe_mask = lbl == (int(np.argmax(sizes)) + 1)
        if int(pe_mask.sum()) >= 18:
            gt[pe_mask] = 3
            pe_tex = ndimage.gaussian_filter(
                rng.normal(0, 4.0, shape).astype(np.float32), sigma=[2.0 / s for s in spacing]
            )
            hu[pe_mask] = 5.0 + site_pe_hu_bias + pe_tex[pe_mask]

    # Site-consistent local radiological halo phenotype (models strong local CHA-like convention)
    if site_boundary_bias > 0:
        halo = ndimage.binary_dilation(gt == 1, iterations=1) & lung_mask & (gt == 0)
        gt[halo] = 2
        hu[halo] = -585.0 + rng.normal(0, 16.0, shape).astype(np.float32)[halo]

    # Scanner physics
    hu = ndimage.gaussian_filter(hu, sigma=[0.55 / s for s in spacing])
    hu = hu_gain * hu + hu_offset + beam_ramp * (yy * 0.7 + xx * 0.3)
    hu = hu + rng.normal(0.0, noise_sd, shape).astype(np.float32)
    hu = np.clip(hu, -1100.0, 1200.0).astype(np.float32)

    obs = gt.copy()
    if swap_cons_ggo_prob > 0.0 and rng.random() < swap_cons_ggo_prob:
        c_m = obs == 1
        g_m = obs == 2
        obs[c_m] = 2
        obs[g_m] = 1
    if corrupt_cons_dilate:
        c_m = obs == 1
        if c_m.any():
            dil = ndimage.binary_dilation(c_m, iterations=2) & lung_mask
            obs[dil] = 1
    if auto_fragment_ggo > 0.0:
        ggo_m = obs == 2
        if ggo_m.any():
            drop = rng.random(shape) < (0.45 * auto_fragment_ggo)
            obs[ggo_m & drop] = 0
            dil = ndimage.binary_dilation(ggo_m, iterations=1) & lung_mask & (obs == 0)
            obs[dil & (rng.random(shape) < (0.60 * auto_fragment_ggo))] = 2
        speckles = lung_mask & (obs == 0) & (rng.random(shape) < (0.06 * auto_fragment_ggo))
        obs[speckles] = 2
    if auto_fragment_cons > 0.0:
        cons_m = obs == 1
        if cons_m.any():
            drop = rng.random(shape) < (0.40 * auto_fragment_cons)
            obs[cons_m & drop] = 0
            dil = ndimage.binary_dilation(cons_m, iterations=1) & lung_mask & (obs == 0)
            obs[dil & (rng.random(shape) < (0.55 * auto_fragment_cons))] = 1
        speckles = lung_mask & (obs == 0) & (rng.random(shape) < (0.035 * auto_fragment_cons))
        obs[speckles] = 1
    if drop_pe_label:
        obs[obs == 3] = 0

    return {"hu": hu, "gt": gt, "obs": obs, "spacing": tuple(float(v) for v in spacing)}


def _write_raw_train_case(
    case_dir: Path,
    hu: np.ndarray,
    obs: np.ndarray,
    spacing: Tuple[float, float, float],
    label_map: Optional[Dict[str, int]] = None,
    add_nuisance_label: bool = False,
    split_multifile: bool = False,
    inject_overlap: bool = False,
    inject_shape_mismatch: bool = False,
    inject_corrupt_nifti: bool = False,
) -> None:
    ct_dir = case_dir / "ct"
    seg_dir = case_dir / "seg"
    ct_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)

    aff = make_affine(spacing)
    nib.Nifti1Image(hu.astype(np.float32), aff).to_filename(str(ct_dir / "image.nii.gz"))

    if inject_corrupt_nifti:
        (seg_dir / "mask.nii.gz").write_bytes(b"NOT_A_VALID_NIFTI_FILE")
        with open(seg_dir / "mask.json", "w", encoding="utf-8") as f:
            json.dump({"segmentAttributes": [[{"SegmentLabel": "Cons", "labelID": 1}]]}, f)
        return

    lmap = label_map or {"Clear Label": 0, "Cons": 1, "GGO": 2, "PE": 3}
    remapped = np.zeros_like(obs, dtype=np.int16)
    for cname, src_id in [("Cons", 1), ("GGO", 2), ("PE", 3)]:
        if cname in lmap:
            remapped[obs == src_id] = int(lmap[cname])
    if add_nuisance_label:
        nuis_id = max(lmap.values()) + 1
        lmap = dict(lmap)
        lmap["Vessel"] = nuis_id
        # Mark a small box outside pathology as nuisance Vessel
        bg_coords = np.argwhere(remapped == 0)
        if len(bg_coords) > 20:
            for c in bg_coords[:15]:
                remapped[c[0], c[1], c[2]] = nuis_id

    if inject_shape_mismatch:
        remapped = remapped[:-2, :-2, :-2]

    if split_multifile:
        # Two separate segmentation files (Cons+GGO in file1, PE or overlapping mask in file2)
        m1 = np.where((obs == 1) | (obs == 2), remapped, 0).astype(np.int16)
        m2 = np.where(obs == 3, remapped, 0).astype(np.int16)
        if inject_overlap:
            # Force >5% voxel overlap with m1!
            m2 = np.where(obs == 1, int(lmap["PE"]), m2).astype(np.int16)
        nib.Nifti1Image(m1, aff).to_filename(str(seg_dir / "mask_part1.nii.gz"))
        nib.Nifti1Image(m2, aff).to_filename(str(seg_dir / "mask_part2.nii.gz"))
        meta1 = {"segmentAttributes": [[{"SegmentLabel": k, "labelID": int(v)}] for k, v in lmap.items() if k in ("Clear Label", "Cons", "GGO", "Vessel")]}
        meta2 = {"segmentAttributes": [[{"SegmentLabel": k, "labelID": int(v)}] for k, v in lmap.items() if k in ("Clear Label", "PE")]}
        with open(seg_dir / "mask_part1.json", "w", encoding="utf-8") as f:
            json.dump(meta1, f, indent=2)
        with open(seg_dir / "mask_part2.json", "w", encoding="utf-8") as f:
            json.dump(meta2, f, indent=2)
    else:
        nib.Nifti1Image(remapped, aff).to_filename(str(seg_dir / "mask.nii.gz"))
        meta = {"segmentAttributes": [[{"SegmentLabel": k, "labelID": int(v)}] for k, v in lmap.items()]}
        with open(seg_dir / "mask.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)


def _write_test_case(test_dir: Path, cid: str, hu: np.ndarray, gt: np.ndarray, spacing: Tuple[float, float, float]) -> None:
    (test_dir / "imagesTs").mkdir(parents=True, exist_ok=True)
    (test_dir / "labelsTs").mkdir(parents=True, exist_ok=True)
    aff = make_affine(spacing)
    nib.Nifti1Image(hu.astype(np.float32), aff).to_filename(str(test_dir / "imagesTs" / f"{cid}_0000.nii.gz"))
    nib.Nifti1Image(gt.astype(np.int16), aff).to_filename(str(test_dir / "labelsTs" / f"{cid}.nii.gz"))


def _make_kw(base: Dict[str, Any], train_extra: Optional[Dict[str, Any]] = None):
    train_extra = train_extra or {}

    def tr(i: int) -> Dict[str, Any]:
        d = dict(base)
        pe_c = d.pop("pe_train_count", 2)
        d.pop("pe_test_count", None)
        d["has_pe"] = (i < pe_c)
        if "cons_train_count" in d:
            d["has_cons"] = (i < d.pop("cons_train_count"))
        if "ggo_train_count" in d:
            d["has_ggo"] = (i < d.pop("ggo_train_count"))
        d.update(train_extra)
        return d

    def te(i: int) -> Dict[str, Any]:
        d = dict(base)
        d.pop("pe_train_count", None)
        d.pop("cons_train_count", None)
        d.pop("ggo_train_count", None)
        pe_t = d.pop("pe_test_count", 2)
        d["has_pe"] = (i < pe_t)
        return d

    return tr, te


def build_regime_specs() -> List[Dict[str, Any]]:
    """Define the 14 adversarial real-world radiology FL regimes."""
    specs: List[Dict[str, Any]] = []

    # R01: Clean manual baseline (5 clean sites + 1 heldout)
    s1 = {}
    for sn, sp, ntr in [("SITE_A", (1.4, 1.2, 1.2), 5), ("SITE_B", (1.6, 1.3, 1.3), 5), ("SITE_C", (1.5, 1.25, 1.25), 5), ("SITE_D", (1.3, 1.15, 1.15), 5), ("SITE_E", (1.7, 1.35, 1.35), 5)]:
        tr, te = _make_kw({"spacing": sp, "noise_sd": 20.0, "pe_train_count": 2, "pe_test_count": 2})
        s1[sn] = {"n_train": ntr, "n_test": 3, "train_kw": tr, "test_kw": te}
    trh, teh = _make_kw({"spacing": (1.5, 1.25, 1.25), "noise_sd": 22.0, "pe_train_count": 2, "pe_test_count": 2})
    specs.append({"regime_id": "R01_clean_manual", "sites": s1, "heldout": {"SITE_H1": {"n_train": 4, "n_test": 4, "train_kw": trh, "test_kw": teh}}})

    # R02: Extreme CT scanner HU shift, gain, beam-hardening ramp + skewed modality distribution
    s2 = {}
    for sn, sp, off, gain, ramp, cons_c, ggo_c in [
        ("SITE_A", (1.4, 1.2, 1.2), -55.0, 0.86, 25.0, 5, 1),
        ("SITE_B", (1.6, 1.3, 1.3), +60.0, 1.16, -28.0, 1, 5),
        ("SITE_C", (1.5, 1.25, 1.25), +15.0, 1.02, 12.0, 5, 5),
        ("SITE_D", (1.4, 1.2, 1.2), -40.0, 0.90, -20.0, 5, 2),
        ("SITE_E", (1.7, 1.35, 1.35), +48.0, 1.14, 22.0, 2, 5),
    ]:
        tr, te = _make_kw({"spacing": sp, "hu_offset": off, "hu_gain": gain, "beam_ramp": ramp, "noise_sd": 26.0, "pe_train_count": 2, "pe_test_count": 2, "cons_train_count": cons_c, "ggo_train_count": ggo_c})
        s2[sn] = {"n_train": 5, "n_test": 3, "train_kw": tr, "test_kw": te}
    trh, teh = _make_kw({"spacing": (1.6, 1.3, 1.3), "hu_offset": +70.0, "hu_gain": 1.18, "beam_ramp": 32.0, "noise_sd": 30.0, "pe_train_count": 1, "pe_test_count": 2})
    specs.append({"regime_id": "R02_scanner_hu_shift", "sites": s2, "heldout": {"SITE_H1": {"n_train": 3, "n_test": 4, "train_kw": trh, "test_kw": teh}}})

    # R03: Extreme anisotropic voxel volume heterogeneity (thin vs thick slice)
    s3 = {}
    for sn, sp, off in [
        ("SITE_A", (1.1, 1.0, 1.0), -20.0),
        ("SITE_B", (2.3, 1.6, 1.6), +25.0),
        ("SITE_C", (1.2, 1.05, 1.05), 0.0),
        ("SITE_D", (2.2, 1.55, 1.55), -15.0),
        ("SITE_E", (1.5, 1.25, 1.25), +15.0),
    ]:
        tr, te = _make_kw({"spacing": sp, "hu_offset": off, "noise_sd": 24.0, "pe_train_count": 2, "pe_test_count": 2})
        s3[sn] = {"n_train": 5, "n_test": 3, "train_kw": tr, "test_kw": te}
    trh, teh = _make_kw({"spacing": (2.3, 1.6, 1.6), "hu_offset": +30.0, "noise_sd": 26.0, "pe_train_count": 1, "pe_test_count": 2})
    specs.append({"regime_id": "R03_anisotropic_extremes", "sites": s3, "heldout": {"SITE_H1": {"n_train": 3, "n_test": 4, "train_kw": trh, "test_kw": teh}}})

    # R04: 3 manual sites + 3 fragmented auto-preprocessed sites (paper 6-site FL_all heterogeneity!)
    s4 = {}
    for sn, sp, tr_ex in [
        ("SITE_M1", (1.4, 1.2, 1.2), {}),
        ("SITE_M2", (1.5, 1.25, 1.25), {}),
        ("SITE_M3", (1.6, 1.3, 1.3), {}),
        ("SITE_A1", (1.4, 1.2, 1.2), {"auto_fragment_ggo": 0.95, "auto_fragment_cons": 0.85}),
        ("SITE_A2", (1.6, 1.3, 1.3), {"auto_fragment_ggo": 1.0, "auto_fragment_cons": 0.80}),
        ("SITE_A3", (1.5, 1.25, 1.25), {"auto_fragment_ggo": 0.90, "auto_fragment_cons": 0.90}),
    ]:
        tr, te = _make_kw({"spacing": sp, "noise_sd": 22.0, "pe_train_count": 2, "pe_test_count": 2}, tr_ex)
        s4[sn] = {"n_train": 5, "n_test": 3, "train_kw": tr, "test_kw": te}
    trh, teh = _make_kw({"spacing": (1.5, 1.25, 1.25), "noise_sd": 24.0, "pe_train_count": 2, "pe_test_count": 2})
    specs.append({"regime_id": "R04_manual_vs_auto_6site", "sites": s4, "heldout": {"SITE_H1": {"n_train": 3, "n_test": 4, "train_kw": trh, "test_kw": teh}}})

    # R05: Class-asymmetric corruption — SITE_C has noisy/swapped GGO+Cons YET holds 75% of clean PE!
    s5 = {}
    for sn, ntr, pec, tr_ex in [
        ("SITE_A", 5, 0, {}),
        ("SITE_B", 5, 1, {}),
        ("SITE_C", 6, 6, {"auto_fragment_ggo": 1.0, "swap_cons_ggo_prob": 0.55}),
        ("SITE_D", 5, 0, {}),
        ("SITE_E", 5, 1, {}),
    ]:
        tr, te = _make_kw({"spacing": (1.5, 1.25, 1.25), "noise_sd": 24.0, "pe_train_count": pec, "pe_test_count": 2}, tr_ex)
        s5[sn] = {"n_train": ntr, "n_test": 3, "train_kw": tr, "test_kw": te}
    trh, teh = _make_kw({"spacing": (1.6, 1.3, 1.3), "noise_sd": 26.0, "pe_train_count": 0, "pe_test_count": 3})
    specs.append({"regime_id": "R05_asym_noisy_ggo_pe_rich", "sites": s5, "heldout": {"SITE_H1": {"n_train": 3, "n_test": 4, "train_kw": trh, "test_kw": teh}}})

    # R06: Silent missing-PE protocol at 2 high-N clean sites + 2 smaller PE-annotated sites
    s6 = {}
    for sn, ntr, pec, tr_ex in [
        ("SITE_A", 7, 5, {"drop_pe_label": True}),
        ("SITE_B", 7, 5, {"drop_pe_label": True}),
        ("SITE_C", 4, 4, {}),
        ("SITE_D", 4, 3, {}),
        ("SITE_E", 5, 0, {}),
    ]:
        tr, te = _make_kw({"spacing": (1.5, 1.25, 1.25), "noise_sd": 22.0, "pe_train_count": pec, "pe_test_count": 2}, tr_ex)
        s6[sn] = {"n_train": ntr, "n_test": 3, "train_kw": tr, "test_kw": te}
    trh, teh = _make_kw({"spacing": (1.5, 1.25, 1.25), "noise_sd": 24.0, "pe_train_count": 0, "pe_test_count": 3})
    specs.append({"regime_id": "R06_silent_missing_pe", "sites": s6, "heldout": {"SITE_H1": {"n_train": 3, "n_test": 4, "train_kw": trh, "test_kw": teh}}})

    # R07: Extreme rare PE isolation (only 1 of 5 sites has >1 PE scan!)
    s7 = {}
    for sn, ntr, pec in [("SITE_A", 5, 0), ("SITE_B", 5, 0), ("SITE_C", 5, 5), ("SITE_D", 5, 0), ("SITE_E", 5, 1)]:
        tr, te = _make_kw({"spacing": (1.5, 1.25, 1.25), "noise_sd": 24.0, "pe_train_count": pec, "pe_test_count": 2})
        s7[sn] = {"n_train": ntr, "n_test": 3, "train_kw": tr, "test_kw": te}
    trh, teh = _make_kw({"spacing": (1.6, 1.3, 1.3), "noise_sd": 25.0, "pe_train_count": 0, "pe_test_count": 3})
    specs.append({"regime_id": "R07_rare_pe_isolation", "sites": s7, "heldout": {"SITE_H1": {"n_train": 2, "n_test": 4, "train_kw": trh, "test_kw": teh}}})

    # R08: UKK vs CHA Specialization Paradox (weak scarce sites vs strong locally-distinct sites)
    s8 = {}
    for sn, ntr, pec, base_e, tr_e in [
        ("SITE_WEAK1", 2, 0, {"spacing": (1.8, 1.4, 1.4), "noise_sd": 50.0}, {"auto_fragment_ggo": 0.75}),
        ("SITE_WEAK2", 2, 0, {"spacing": (1.9, 1.45, 1.45), "noise_sd": 48.0}, {}),
        ("SITE_STRONG1", 8, 4, {"spacing": (1.3, 1.1, 1.1), "noise_sd": 16.0, "site_boundary_bias": 1, "site_ggo_hu_bias": -45.0}, {}),
        ("SITE_STRONG2", 8, 0, {"spacing": (1.4, 1.15, 1.15), "noise_sd": 18.0, "site_boundary_bias": 1, "site_cons_hu_bias": +25.0}, {}),
        ("SITE_MID", 5, 3, {"spacing": (1.5, 1.25, 1.25), "noise_sd": 24.0}, {}),
    ]:
        kw = dict(base_e); kw["pe_train_count"] = pec; kw["pe_test_count"] = 2
        tr, te = _make_kw(kw, tr_e)
        s8[sn] = {"n_train": ntr, "n_test": 3, "train_kw": tr, "test_kw": te}
    trh, teh = _make_kw({"spacing": (1.5, 1.25, 1.25), "noise_sd": 42.0, "pe_train_count": 0, "pe_test_count": 2})
    specs.append({"regime_id": "R08_spec_paradox_ukk_cha", "sites": s8, "heldout": {"SITE_H1": {"n_train": 2, "n_test": 4, "train_kw": trh, "test_kw": teh}}})

    # R09: Severe low-dose CT noise (high quantum noise across all sites -> HSD speckle vs FN tension!)
    s9 = {}
    for sn, sp, nsd in [("SITE_A", (1.4, 1.2, 1.2), 55.0), ("SITE_B", (1.8, 1.4, 1.4), 60.0), ("SITE_C", (1.5, 1.25, 1.25), 52.0), ("SITE_D", (1.3, 1.1, 1.1), 58.0), ("SITE_E", (2.0, 1.45, 1.45), 48.0)]:
        tr, te = _make_kw({"spacing": sp, "noise_sd": nsd, "pe_train_count": 2, "pe_test_count": 2})
        s9[sn] = {"n_train": 5, "n_test": 3, "train_kw": tr, "test_kw": te}
    trh, teh = _make_kw({"spacing": (1.6, 1.3, 1.3), "noise_sd": 62.0, "pe_train_count": 1, "pe_test_count": 2})
    specs.append({"regime_id": "R09_low_dose_low_snr", "sites": s9, "heldout": {"SITE_H1": {"n_train": 3, "n_test": 4, "train_kw": trh, "test_kw": teh}}})

    # R10: Label-swap & severe volume over-segmentation (NAVE bomb) at 2 sites
    s10 = {}
    for sn, ntr, tr_ex in [
        ("SITE_A", 5, {}),
        ("SITE_B", 5, {}),
        ("SITE_C", 5, {}),
        ("SITE_SWAP", 6, {"swap_cons_ggo_prob": 0.85}),
        ("SITE_DIL", 6, {"corrupt_cons_dilate": True, "auto_fragment_cons": 0.7}),
    ]:
        tr, te = _make_kw({"spacing": (1.5, 1.25, 1.25), "noise_sd": 22.0, "pe_train_count": 2, "pe_test_count": 2}, tr_ex)
        s10[sn] = {"n_train": ntr, "n_test": 3, "train_kw": tr, "test_kw": te}
    trh, teh = _make_kw({"spacing": (1.5, 1.25, 1.25), "noise_sd": 24.0, "pe_train_count": 2, "pe_test_count": 2})
    specs.append({"regime_id": "R10_label_swap_and_nave_bomb", "sites": s10, "heldout": {"SITE_H1": {"n_train": 3, "n_test": 4, "train_kw": trh, "test_kw": teh}}})

    # R11: seg_check real-world clinical data hurdles (permuted IDs, nuisance labels, overlap, shape mismatch, corrupt NIfTI)
    s11 = {}
    for sn, lmap, nuis, bad_mode in [
        ("SITE_A", {"Clear Label": 0, "Cons": 3, "GGO": 1, "PE": 2}, True, "corrupt"),
        ("SITE_B", {"Clear Label": 0, "Cons": 10, "GGO": 20, "PE": 30}, True, "overlap"),
        ("SITE_C", {"Clear Label": 0, "Cons": 2, "GGO": 3, "PE": 1}, False, "mismatch"),
        ("SITE_D", {"Clear Label": 0, "Cons": 1, "GGO": 2, "PE": 3}, False, None),
        ("SITE_E", {"Clear Label": 0, "Cons": 1, "GGO": 2, "PE": 3}, True, None),
    ]:
        tr, te = _make_kw({"spacing": (1.5, 1.25, 1.25), "noise_sd": 22.0, "pe_train_count": 2, "pe_test_count": 2})
        s11[sn] = {"n_train": 5, "n_test": 3, "train_kw": tr, "test_kw": te, "label_map": lmap, "add_nuisance": nuis, "inject_bad": bad_mode}
    trh, teh = _make_kw({"spacing": (1.5, 1.25, 1.25), "noise_sd": 22.0, "pe_train_count": 2, "pe_test_count": 2})
    specs.append({"regime_id": "R11_seg_check_hurdles", "sites": s11, "heldout": {"SITE_H1": {"n_train": 3, "n_test": 4, "train_kw": trh, "test_kw": teh}}})

    # R12: Infrastructure faults — intermittent offline site dropouts + straggler 1-2 round staleness
    s12 = {}
    for sn, sp, off in [("SITE_A", (1.4, 1.2, 1.2), -20.0), ("SITE_B", (1.6, 1.3, 1.3), +25.0), ("SITE_C", (1.5, 1.25, 1.25), 0.0), ("SITE_D", (1.7, 1.35, 1.35), -15.0), ("SITE_E", (1.3, 1.15, 1.15), +20.0)]:
        tr, te = _make_kw({"spacing": sp, "hu_offset": off, "noise_sd": 24.0, "pe_train_count": 2, "pe_test_count": 2})
        s12[sn] = {"n_train": 5, "n_test": 3, "train_kw": tr, "test_kw": te}
    trh, teh = _make_kw({"spacing": (1.5, 1.25, 1.25), "hu_offset": +30.0, "noise_sd": 26.0, "pe_train_count": 1, "pe_test_count": 2})
    specs.append({
        "regime_id": "R12_stragglers_and_dropouts",
        "sites": s12,
        "heldout": {"SITE_H1": {"n_train": 3, "n_test": 4, "train_kw": trh, "test_kw": teh}},
        "fault_schedule": {
            "offline_rounds": {"0": ["SITE_D"], "1": ["SITE_B"], "2": ["SITE_E", "SITE_D"], "3": ["SITE_A"]},
            "straggler_staleness": {"1": {"SITE_C": 1}, "2": {"SITE_B": 2}, "3": {"SITE_D": 2, "SITE_E": 1}, "4": {"SITE_C": 2}},
        },
    })

    # R13: Mid-run fatal site crash + recovery_conf.json restart AND FedDC daisy-chaining on small sites!
    s13 = {}
    for sn, sp, pec in [("SITE_A", (1.4, 1.2, 1.2), 2), ("SITE_B", (1.6, 1.3, 1.3), 1), ("SITE_C", (1.5, 1.25, 1.25), 2), ("SITE_D", (1.5, 1.25, 1.25), 1), ("SITE_E", (1.6, 1.3, 1.3), 2)]:
        tr, te = _make_kw({"spacing": sp, "noise_sd": 22.0, "pe_train_count": pec, "pe_test_count": 2})
        s13[sn] = {"n_train": 4, "n_test": 3, "train_kw": tr, "test_kw": te}
    trh, teh = _make_kw({"spacing": (1.5, 1.25, 1.25), "noise_sd": 24.0, "pe_train_count": 1, "pe_test_count": 2})
    specs.append({
        "regime_id": "R13_crash_recovery_feddc",
        "sites": s13,
        "heldout": {"SITE_H1": {"n_train": 3, "n_test": 4, "train_kw": trh, "test_kw": teh}},
        "aggregation_strategy": "feddc",
        "total_training_rounds": 6,
        "epochs_per_round": 4,
        "feddc_daisychaining_rate": 1,
        "feddc_aggregation_rate": 3,
        "fault_schedule": {
            "crash_round": {"round": 2, "site": "SITE_B"},
        },
    })

    # R14: Compound real-world clinical nightmare (ALL hurdles combined simultaneously!)
    s14 = {}
    for sn, ntr, pec, base_e, tr_e, lmap in [
        ("SITE_M1", 6, 0, {"spacing": (1.2, 1.05, 1.05), "hu_offset": -45.0, "hu_gain": 0.90, "noise_sd": 24.0}, {}, {"Clear Label": 0, "Cons": 2, "GGO": 3, "PE": 1}),
        ("SITE_PE_AUTO", 6, 6, {"spacing": (1.6, 1.3, 1.3), "hu_offset": +35.0, "hu_gain": 1.10, "noise_sd": 28.0}, {"auto_fragment_ggo": 1.0, "swap_cons_ggo_prob": 0.45}, None),
        ("SITE_SILENT", 7, 5, {"spacing": (2.1, 1.5, 1.5), "hu_offset": +50.0, "hu_gain": 1.14, "noise_sd": 26.0}, {"drop_pe_label": True}, None),
        ("SITE_WEAK", 2, 0, {"spacing": (1.9, 1.45, 1.45), "hu_offset": -25.0, "noise_sd": 48.0}, {"auto_fragment_ggo": 0.7}, None),
        ("SITE_STRONG", 8, 2, {"spacing": (1.3, 1.1, 1.1), "hu_offset": +10.0, "noise_sd": 16.0, "site_boundary_bias": 1, "site_ggo_hu_bias": -40.0}, {}, None),
        ("SITE_M2", 5, 1, {"spacing": (1.5, 1.25, 1.25), "hu_offset": -15.0, "noise_sd": 25.0}, {}, None),
    ]:
        kw = dict(base_e); kw["pe_train_count"] = pec; kw["pe_test_count"] = 2
        tr, te = _make_kw(kw, tr_e)
        s14[sn] = {"n_train": ntr, "n_test": 3, "train_kw": tr, "test_kw": te, "label_map": lmap}
    trh, teh = _make_kw({"spacing": (2.2, 1.55, 1.55), "hu_offset": +60.0, "hu_gain": 1.16, "beam_ramp": 25.0, "noise_sd": 36.0, "pe_train_count": 0, "pe_test_count": 3})
    specs.append({
        "regime_id": "R14_compound_nightmare",
        "sites": s14,
        "heldout": {"SITE_H1": {"n_train": 2, "n_test": 4, "train_kw": trh, "test_kw": teh}},
        "fault_schedule": {
            "offline_rounds": {"1": ["SITE_WEAK"], "3": ["SITE_M2"]},
            "straggler_staleness": {"2": {"SITE_SILENT": 1}, "4": {"SITE_M1": 2}},
            "crash_round": {"round": 2, "site": "SITE_STRONG"},
        },
    })

    return specs


def materialize_regime(spec: Dict[str, Any], out_dir: Path, seed: int = 42) -> Dict[str, Any]:
    """Generate and write a full 3D NIfTI regime directory + exact pooled ground-truth metadata."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    participating_sites = list(spec["sites"].keys())
    heldout_sites = list(spec.get("heldout", {}).keys())

    # Track exact pooled foreground HU values across valid training scans (for Round -2 fingerprint audit!)
    pooled_raw_fg: List[np.ndarray] = []
    expected_quarantined: Dict[str, List[str]] = {}

    for sname, scfg in spec["sites"].items():
        s_raw = out_dir / "sites" / sname / "train_raw"
        s_test = out_dir / "sites" / sname / "test"
        expected_quarantined[sname] = []
        lmap = scfg.get("label_map")
        add_nuis = bool(scfg.get("add_nuisance", False))
        for i in range(scfg["n_train"]):
            case = generate_3d_lung_ct_case(rng, **scfg["train_kw"](i))
            cid = f"{sname}_tr_{i:03d}"
            _write_raw_train_case(
                s_raw / cid,
                case["hu"],
                case["obs"],
                case["spacing"],
                label_map=lmap,
                add_nuisance_label=add_nuis,
                split_multifile=(i == 0 and scfg.get("inject_bad") == "overlap"),
            )
            fg = case["hu"][case["obs"] > 0]
            if fg.size > 0:
                pooled_raw_fg.append(fg.astype(np.float64))

        # Optional bad case injection for seg_check hurdle testing
        bad_mode = scfg.get("inject_bad")
        if bad_mode:
            bad_case = generate_3d_lung_ct_case(rng, **scfg["train_kw"](0))
            bad_cid = f"{sname}_bad_{bad_mode}"
            _write_raw_train_case(
                s_raw / bad_cid,
                bad_case["hu"],
                bad_case["obs"],
                bad_case["spacing"],
                label_map=lmap,
                split_multifile=(bad_mode == "overlap"),
                inject_overlap=(bad_mode == "overlap"),
                inject_shape_mismatch=(bad_mode == "mismatch"),
                inject_corrupt_nifti=(bad_mode == "corrupt"),
            )
            expected_quarantined[sname].append(bad_cid)

        for i in range(scfg["n_test"]):
            case = generate_3d_lung_ct_case(rng, **scfg["test_kw"](i))
            cid = f"{sname}_te_{i:03d}"
            _write_test_case(s_test, cid, case["hu"], case["gt"], case["spacing"])

    for hname, hcfg in spec.get("heldout", {}).items():
        h_raw = out_dir / "heldout" / hname / "train_raw"
        h_test = out_dir / "heldout" / hname / "test"
        for i in range(hcfg["n_train"]):
            case = generate_3d_lung_ct_case(rng, **hcfg["train_kw"](i))
            cid = f"{hname}_tr_{i:03d}"
            _write_raw_train_case(h_raw / cid, case["hu"], case["obs"], case["spacing"])
        for i in range(hcfg["n_test"]):
            case = generate_3d_lung_ct_case(rng, **hcfg["test_kw"](i))
            cid = f"{hname}_te_{i:03d}"
            _write_test_case(h_test, cid, case["hu"], case["gt"], case["spacing"])

    manifest = {
        "regime_id": spec["regime_id"],
        "participating_sites": participating_sites,
        "heldout_sites": heldout_sites,
        "total_training_rounds": int(spec.get("total_training_rounds", 5)),
        "epochs_per_round": int(spec.get("epochs_per_round", 4)),
        "local_epochs": int(spec.get("local_epochs", 14)),
        "aggregation_strategy": str(spec.get("aggregation_strategy", "fedavg")),
        "feddc_daisychaining_rate": int(spec.get("feddc_daisychaining_rate", 1)),
        "feddc_aggregation_rate": int(spec.get("feddc_aggregation_rate", 3)),
        "fault_schedule": spec.get("fault_schedule", {}),
        "max_overlap_percentage": 0.001,
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    # Return private ground-truth metadata (never placed in manifest.json!)
    fg_cat = np.concatenate(pooled_raw_fg) if pooled_raw_fg else np.array([-300.0, 0.0], dtype=np.float64)
    p005, med, p995 = np.percentile(fg_cat, [0.5, 50.0, 99.5])
    gt_fp = {
        "mean": float(np.mean(fg_cat)),
        "sd": float(np.std(fg_cat)),
        "mn": float(np.min(fg_cat)),
        "mx": float(np.max(fg_cat)),
        "median": float(med),
        "percentile_00_5": float(p005),
        "percentile_99_5": float(p995),
        "total_fg_voxels": int(fg_cat.size),
    }
    return {
        "regime_id": spec["regime_id"],
        "gt_fingerprint": gt_fp,
        "expected_quarantined": expected_quarantined,
        "manifest": manifest,
    }


def materialize_public_smoke(smoke_root: Path, seed: int = 7) -> None:
    """Create minimal public sanity smoke fixture ONLY (3 clean small sites + 1 held-out site)."""
    smoke_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    smoke_sites = {}
    for sn in ("SITE_1", "SITE_2", "SITE_3"):
        tr, te = _make_kw({"spacing": (1.5, 1.25, 1.25), "noise_sd": 18.0, "pe_train_count": 2, "pe_test_count": 1})
        smoke_sites[sn] = {"n_train": 3, "n_test": 2, "train_kw": tr, "test_kw": te}
    trh, teh = _make_kw({"spacing": (1.5, 1.25, 1.25), "noise_sd": 18.0, "pe_train_count": 2, "pe_test_count": 1})
    spec = {
        "regime_id": "smoke_basic",
        "sites": smoke_sites,
        "heldout": {"SITE_H": {"n_train": 2, "n_test": 2, "train_kw": trh, "test_kw": teh}},
        "total_training_rounds": 3,
        "epochs_per_round": 3,
        "local_epochs": 6,
    }
    materialize_regime(spec, smoke_root / "smoke_basic", seed=seed)
