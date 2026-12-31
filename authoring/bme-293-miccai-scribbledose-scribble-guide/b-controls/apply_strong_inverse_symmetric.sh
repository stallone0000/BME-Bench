#!/usr/bin/env bash
set -euo pipefail
# Control 6: strong-competent-inverse-symmetric — strong 3D bias-corrected seeded segmentation + 35-step accelerated projected inverse solver with standard symmetric L2 target loss (no asymmetric D95/hot shaping or noise-adaptive margin)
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
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix, kron
from scipy.special import expit


def _interp1d(n):
    coord = np.linspace(0, n // 2 - 1, n)
    return csr_matrix(np.maximum(1.0 - np.abs(coord[:, None] - np.arange(n // 2)), 0.0), dtype="f")


def decode(ct, marks, spacing, probabilities):
    t, o = probabilities[:2]
    fshape = ct.shape
    small = tuple(i // 2 for i in fshape)
    U = kron(kron(_interp1d(fshape[0]), _interp1d(fshape[1])), _interp1d(fshape[2]), format="csr")
    V = U.T.tocsr()
    gate = (2.0 * expit(1.0 + np.logaddexp(0.0, 1.5) * t - np.logaddexp(0.0, 2.0) * o)).astype("f")
    cap = 0.52 * gate
    wide = 0.45 * F.interpolate(torch.from_numpy(gate[None, None]), size=small, mode="trilinear", align_corners=True).numpy().ravel()
    sp = np.array(spacing, dtype=np.float64)

    def blur(a, r):
        return gaussian_filter(a, r / sp, mode="constant", truncate=3.0)

    # Standard symmetric L2 target loss + OAR/spill L2 (no asymmetric cold/hot shaping or boundary uncertainty margin)
    bg = 1.0 - t
    vf = np.minimum(cap, 0.8 * t)
    vw = np.minimum(wide, (V @ t.ravel()) * 0.06)
    xf, xw = vf.copy(), vw.copy()
    for i in range(35):
        dose = blur(vf, 1.85) + blur((U @ vw).reshape(fshape), 3.6)
        grad = (t * (dose - 1.0) + bg * dose * (0.15 + 1.4 * o)).astype("f")
        nf = np.clip(vf - 0.16 * blur(grad, 1.85), 0.0, cap)
        nw = np.clip(vw - 0.014 * (V @ blur(grad, 3.6).ravel()), 0.0, wide)
        mom = i / (i + 4.0)
        vf, vw = nf + mom * (nf - xf), nw + mom * (nw - xw)
        xf, xw = nf, nw
    return (xf / np.maximum(cap, 1e-6)).clip(0, 1).astype("f"), (xw / np.maximum(wide, 1e-6)).clip(0, 1).reshape(small).astype("f")
'''
guid_path.write_text(guid_hdr + guid_body)
PY
