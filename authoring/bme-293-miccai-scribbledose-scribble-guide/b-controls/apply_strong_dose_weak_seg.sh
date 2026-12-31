#!/usr/bin/env bash
set -euo pipefail
# Control 5: strong-dose-weak-seg — coupled inverse dose optimizer with naive intensity-only prototype seg (no bias/distractor handling)
python3 - <<'PY'
import pathlib

proto_path = pathlib.Path("/workspace/prototype.py")
proto_hdr = proto_path.read_text().split("# Editable extension")[0] + "# Editable extension\n"
proto_body = '''import numpy as np
from scipy.ndimage import gaussian_filter


def encode(ct, marks, spacing, boundary):
    sp = np.array(spacing, dtype=np.float64)
    s1 = gaussian_filter(ct.astype(np.float64), sigma=1.6 / sp)
    mu = float(np.median(s1))
    sd = float(np.std(s1)) + 1e-6
    feats = np.stack([(s1 - mu) / sd, ((s1 - mu) / sd) ** 2, boundary.astype(np.float64)], axis=0)
    return np.clip(feats, -100.0, 100.0).astype(np.float32)


def refine(ct, marks, spacing, boundary, logits, edge):
    delta = np.zeros_like(logits, dtype=np.float32)
    delta[0, marks == 1] = 4.0; delta[1, marks == 1] = -4.0; delta[2, marks == 1] = -4.0
    delta[1, marks == 2] = 4.0; delta[0, marks == 2] = -4.0; delta[2, marks == 2] = -4.0
    delta[2, marks == 3] = 4.0; delta[0, marks == 3] = -4.0; delta[1, marks == 3] = -4.0
    return np.clip(delta, -4.0, 4.0).astype(np.float32)
'''
proto_path.write_text(proto_hdr + proto_body)

guid_path = pathlib.Path("/workspace/guidance.py")
guid_hdr = guid_path.read_text().split("# Editable extension")[0] + "# Editable extension\n"
guid_body = '''import numpy as np


def _make_1d_gauss(sigma):
    r = int(3.0 * sigma + 0.5)
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    return torch.tensor(k, dtype=torch.float32)


def _blur_torch(t, spacing, width):
    out = t
    for axis, sp in enumerate(spacing):
        k = _make_1d_gauss(width / sp)
        r = len(k) // 2
        if axis == 0:
            out = F.conv3d(out, k.view(1, 1, -1, 1, 1), padding=(r, 0, 0))
        elif axis == 1:
            out = F.conv3d(out, k.view(1, 1, 1, -1, 1), padding=(0, r, 0))
        else:
            out = F.conv3d(out, k.view(1, 1, 1, 1, -1), padding=(0, 0, r))
    return out


def decode(ct, marks, spacing, probabilities):
    shape = ct.shape
    small = tuple(n // 2 for n in shape)
    g = Guidance()
    p_t = torch.from_numpy(probabilities.astype(np.float32))[None]
    alpha = F.softplus(g.alpha_raw)
    beta = F.softplus(g.beta_raw)
    att_fine = 2.0 * torch.sigmoid(1.0 + alpha * p_t[:, 0:1] - beta * p_t[:, 1:2])
    att_wide = F.interpolate(att_fine, size=small, mode="trilinear", align_corners=True)
    pT = p_t[0, 0]
    pO = p_t[0, 1]
    pB = p_t[0, 2]
    nT = pT.sum().clamp(min=1.0)
    nO = pO.sum().clamp(min=1.0)

    xf = (pT[None, None] * 0.65).clone().detach().requires_grad_(True)
    xw = (F.interpolate(pT[None, None], size=small, mode="trilinear", align_corners=True) * 0.45).clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([xf, xw], lr=0.08)
    with torch.enable_grad():
        for _ in range(25):
            opt.zero_grad()
            w_att = F.interpolate(xw * att_wide, size=shape, mode="trilinear", align_corners=True)
            d = (0.52 * _blur_torch(xf * att_fine, spacing, 1.85) + 0.45 * _blur_torch(w_att, spacing, 3.6))[0, 0]
            loss = (
                260.0 * (pT * F.relu(1.0 - d) ** 2).sum() / nT
                + 260.0 * (pT * F.relu(d - 1.0) ** 2).sum() / nT
                + 10.0 * (pO * d).sum() / nO
                + 40.0 * (pO * F.relu(d - 0.12) ** 2).sum() / nO
                + (pB * d ** 2).sum() / nT
            )
            loss.backward()
            opt.step()
            with torch.no_grad():
                xf.clamp_(0.0, 1.0)
                xw.clamp_(0.0, 1.0)
    return xf[0, 0].detach().numpy().astype(np.float32), xw[0, 0].detach().numpy().astype(np.float32)
'''
guid_path.write_text(guid_hdr + guid_body)
PY
