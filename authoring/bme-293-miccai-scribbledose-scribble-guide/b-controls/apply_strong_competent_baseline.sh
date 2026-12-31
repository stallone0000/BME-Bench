#!/usr/bin/env bash
set -euo pipefail
# Control 4: strong-competent-baseline — solid 3D bias-corrected seeded segmentation + strong analytical/morphological/2-step heuristic dose planner
python3 - <<'PY'
import pathlib

proto_path = pathlib.Path("/workspace/prototype.py")
proto_hdr = proto_path.read_text().split("# Editable extension")[0] + "# Editable extension\n"
proto_body = '''import numpy as np
from scipy.ndimage import gaussian_filter, label as cc_label


def _seg_masks(ct, marks, spacing):
    sp = np.array(spacing, dtype=np.float64)
    ct_f = ct.astype(np.float64)
    w = np.ones_like(ct_f)
    for _ in range(3):
        bg = gaussian_filter(ct_f * w, sigma=14.0 / sp) / (gaussian_filter(w, sigma=14.0 / sp) + 1e-8)
        res = ct_f - bg
        mad = np.median(np.abs(res)) * 1.4826 + 1e-3
        w = np.exp(-0.5 * (res / (2.0 * max(mad, 8.0))) ** 2)
    s = gaussian_filter(ct_f - bg, sigma=1.6 / sp)
    mu_T = float(np.median(s[marks == 1]))
    mu_O = float(np.median(s[marks == 2]))
    b_vals = s[marks == 3]
    b_soft = b_vals[np.abs(b_vals) < max(abs(mu_T), abs(mu_O)) * 0.7]
    mu_B = float(np.median(b_soft)) if len(b_soft) > 0 else 0.0

    cand_T = ((s >= 0.48 * mu_T + 0.52 * mu_B) & (s <= mu_T + 1.6 * max(mu_T - mu_B, 15.0))) | (marks == 1)
    lbl_T, _ = cc_label(cand_T)
    t_ids = np.unique(lbl_T[marks == 1])
    mT = np.isin(lbl_T, t_ids[t_ids > 0])

    cand_O = ((s <= 0.48 * mu_O + 0.52 * mu_B) & (s >= mu_O - 2.0 * max(mu_B - mu_O, 15.0)) & (~mT)) | (marks == 2)
    lbl_O, _ = cc_label(cand_O)
    o_ids = np.unique(lbl_O[marks == 2])
    mO = np.isin(lbl_O, o_ids[o_ids > 0])
    return mT, mO


def encode(ct, marks, spacing, boundary):
    mT, mO = _seg_masks(ct, marks, spacing)
    mB = ~(mT | mO)
    return np.stack([mT.astype(np.float32), mO.astype(np.float32), mB.astype(np.float32)], axis=0)


def refine(ct, marks, spacing, boundary, logits, edge):
    mT, mO = _seg_masks(ct, marks, spacing)
    mB = ~(mT | mO)
    delta = np.stack([
        np.where(mT, 4.0, -4.0),
        np.where(mO, 4.0, -4.0),
        np.where(mB, 4.0, -4.0),
    ], axis=0).astype(np.float32)
    delta[0, marks == 1] = 4.0; delta[1, marks == 1] = -4.0; delta[2, marks == 1] = -4.0
    delta[1, marks == 2] = 4.0; delta[0, marks == 2] = -4.0; delta[2, marks == 2] = -4.0
    delta[2, marks == 3] = 4.0; delta[0, marks == 3] = -4.0; delta[1, marks == 3] = -4.0
    return np.clip(delta, -4.0, 4.0).astype(np.float32)
'''
proto_path.write_text(proto_hdr + proto_body)

guid_path = pathlib.Path("/workspace/guidance.py")
guid_hdr = guid_path.read_text().split("# Editable extension")[0] + "# Editable extension\n"
guid_body = '''import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter


def decode(ct, marks, spacing, probabilities):
    shape = ct.shape
    small = tuple(n // 2 for n in shape)
    pT = probabilities[0].astype(np.float64)
    pO = probabilities[1].astype(np.float64)
    dT_out = distance_transform_edt(pT < 0.5, sampling=spacing)
    dO_out = distance_transform_edt(pO < 0.5, sampling=spacing)
    alpha = np.log1p(np.exp(1.5))
    beta = np.log1p(np.exp(2.0))
    att = 2.0 / (1.0 + np.exp(-(1.0 + alpha * pT - beta * pO)))
    att_w = F.interpolate(
        torch.from_numpy(att.astype(np.float32))[None, None],
        size=small,
        mode="trilinear",
        align_corners=True,
    )[0, 0].numpy().astype(np.float64)

    # Strong classical analytical + morphological rim + OAR guard + 3-step myopic residual refinement
    rim = np.exp(-0.5 * (dT_out / 1.55) ** 2)
    oar_guard = np.clip((dO_out - 0.5) / 2.2, 0.0, 1.0)
    fine = np.clip(rim * oar_guard * (0.98 / (att + 1e-6)), 0.0, 1.0)
    wide_full = np.clip(np.exp(-0.5 * (dT_out / 1.2) ** 2) * oar_guard * (0.72 / (att + 1e-6)), 0.0, 1.0)
    wide = F.interpolate(
        torch.from_numpy(wide_full.astype(np.float32))[None, None],
        size=small,
        mode="trilinear",
        align_corners=True,
    )[0, 0].numpy().astype(np.float64)

    sp = np.array(spacing, dtype=np.float64)
    for _ in range(3):
        w_up = F.interpolate(
            torch.from_numpy((wide * att_w).astype(np.float32))[None, None],
            size=shape,
            mode="trilinear",
            align_corners=True,
        )[0, 0].numpy().astype(np.float64)
        d_cur = (
            0.52 * gaussian_filter(fine * att, 1.85 / sp, mode="constant", truncate=3.0)
            + 0.45 * gaussian_filter(w_up, 3.6 / sp, mode="constant", truncate=3.0)
        )
        err = (1.0 - d_cur) * (dT_out <= 1.5) * oar_guard
        fine = np.clip(fine + 0.75 * err / (0.52 * att + 1e-6), 0.0, 1.0)
        err_w = F.interpolate(
            torch.from_numpy(err.astype(np.float32))[None, None],
            size=small,
            mode="trilinear",
            align_corners=True,
        )[0, 0].numpy().astype(np.float64)
        wide = np.clip(wide + 0.35 * err_w / (0.45 * att_w + 1e-6), 0.0, 1.0)

    return fine.astype(np.float32), wide.astype(np.float32)
'''
guid_path.write_text(guid_hdr + guid_body)
PY
