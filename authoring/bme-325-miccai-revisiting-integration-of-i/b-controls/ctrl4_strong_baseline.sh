#!/usr/bin/env bash
# Control 4: strong-competent-baseline (bug-free robust median + exam-EM + time-offset + exact 24-perm + Bayes rounded-Gaussian header inference, missing coupled spatial chain & contiguous header HMM)
set -euo pipefail
python3 - <<'PY'
from pathlib import Path

helper = r'''"""Strong competent per-station + exam-EM baseline solver (no spatial chain, no contiguous HMM)."""
import itertools
from math import sqrt
import numpy as np
import torch

LANDMARKS = np.array([
    [-0.06, -0.06, 0.30, 0.22],
    [ 1.34,  0.41, 0.44, 0.94],
    [ 0.81,  1.05, 0.64, 0.78],
    [ 0.49,  0.58, 0.54, 0.55],
], dtype=np.float64)

PERMS = np.array(list(itertools.permutations(range(4))), dtype=np.int64)
PERM_MATS = np.zeros((24, 4, 4), dtype=np.float64)
for _i, _p in enumerate(PERMS):
    for _ph in range(4):
        PERM_MATS[_i, _ph, _p[_ph]] = 1.0


def _lse(a, axis=-1, keepdims=False):
    m = np.max(a, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return res if keepdims else np.squeeze(res, axis=axis)


def _norm_cdf(x):
    return 0.5 * (1.0 + torch.erf(torch.from_numpy(x / sqrt(2.0))).numpy())


def _exact_station_post(ll_pc):
    ps = np.einsum("bspc,kpc->bsk", ll_pc, PERM_MATS)
    ps -= _lse(ps, axis=-1, keepdims=True)
    w = np.exp(ps)
    return np.einsum("bsk,kpc->bspc", w, PERM_MATS)


def solve_strong_baseline(pixels, tags, frame_logits):
    B, S = pixels.shape[:2]
    log_p = np.log(np.maximum(pixels.astype(np.float64), 1.0))
    # Robust row-median then trimmed column mean (defeats row streaks & localized attenuation)
    row_med = np.median(log_p, axis=-2)
    col_sorted = np.sort(row_med, axis=-1)
    robust_log = np.mean(col_sorted[..., 1:4], axis=-1)
    lr = robust_log[..., 1:] - robust_log[..., :1]

    # Initial population-landmark image log-likelihood
    img_pc = np.transpose(
        -0.5 * np.sum(((lr[:, :, :, None, :] - LANDMARKS[None, None, None, :, :]) / 0.28) ** 2, axis=-1),
        (0, 1, 3, 2),
    )
    assign = _exact_station_post(img_pc)

    # 2 iterations of exam-level EM prototype adaptation with anatomic z-trend centering
    for _ in range(2):
        w_sum = np.sum(assign, axis=(1, 3))
        lr_sum = np.einsum("bspc,bscf->bpf", assign, lr)
        mu_exam = (lr_sum + 2.5 * LANDMARKS[None, :, :]) / (w_sum[:, :, None] + 2.5)
        lr_c = lr - np.mean(lr, axis=2, keepdims=True)
        mu_c = mu_exam - np.mean(mu_exam, axis=1, keepdims=True)
        img_pc = np.transpose(
            -0.5 * np.sum(((lr_c[:, :, :, None, :] - mu_c[:, None, None, :, :]) / 0.20) ** 2, axis=-1),
            (0, 1, 3, 2),
        )
        assign = _exact_station_post(img_pc)

    obs = ~np.isnan(tags)
    has_obs = np.any(obs, axis=-1)
    t_val = tags.astype(np.float64)
    q_grid = np.arange(4, dtype=np.float64)[None, None, None, :]

    def indep_header(assign_cur):
        o0, o1 = obs[..., 0], obs[..., 1]
        t0, t1 = t_val[..., 0], t_val[..., 1]
        best_p = np.argmax(np.transpose(assign_cur, (0, 1, 3, 2)), axis=-1)
        res0 = t0 - best_p
        good = o0 & ((~o1) | (np.rint(t1) == best_p)) & (np.abs(res0) < 1.3)
        time_off = np.zeros(B, dtype=np.float64)
        for b in range(B):
            vals = res0[b][good[b]]
            if vals.size >= 4:
                time_off[b] = (vals.size / (vals.size + 3.1)) * float(np.median(vals))

        d0 = np.where(obs[..., 0:1], t_val[..., 0:1] - time_off[:, None, None, None] - q_grid, 0.0)
        ll0 = np.where(obs[..., 0:1], -0.5 * (d0 / 0.62) ** 2, 0.0)
        k1 = np.where(obs[..., 1:2], np.rint(t_val[..., 1:2]), 0.0)
        p1 = _norm_cdf((k1 + 0.5 - q_grid) / 0.255) - _norm_cdf((k1 - 0.5 - q_grid) / 0.255)
        ll1 = np.where(obs[..., 1:2], np.log(np.clip(p1, 1e-6, 1.0)), 0.0)
        d2 = np.where(obs[..., 2:3], t_val[..., 2:3] - q_grid, 0.0)
        ll2 = np.where(obs[..., 2:3], -0.5 * (d2 / 0.72) ** 2, 0.0)
        tag_ll = ll0 + ll1 + ll2

        log_pi = np.full((4, 4), np.log(0.25 / 3.0))
        np.fill_diagonal(log_pi, np.log(0.75))
        log_j = log_pi[None, None, :, None, :] + tag_ll[:, :, None, :, :]
        log_norm = _lse(log_j, axis=-1)
        p_idx = np.arange(4)
        log_auth = np.moveaxis(log_j[:, :, p_idx, :, p_idx], 0, 2)
        p_auth = np.exp(log_auth - log_norm)
        trust = np.sum(assign_cur * p_auth, axis=2)
        return np.where(has_obs, np.clip(trust, 0.0, 1.0), 0.0), log_norm

    for _ in range(2):
        trust, tag_pc = indep_header(assign)
        assign = _exact_station_post(img_pc + 0.85 * tag_pc * has_obs[:, :, None, :])
    trust, _ = indep_header(assign)
    return trust.astype(np.float64), assign.astype(np.float64)
'''
Path("/workspace/_strong_ctrl.py").write_text(helper)

marker = "# Extension boundary\n"
dict_p = Path("/workspace/dictionary.py")
prefix_d = dict_p.read_text().split(marker)[0] + marker
dict_p.write_text(prefix_d + '''    def evidence(self, pixels, tags, frame_logits):
        """Strong competent per-station + exam-EM baseline (no chain/HMM)."""
        from _strong_ctrl import solve_strong_baseline
        trust, assign = solve_strong_baseline(pixels, tags, frame_logits)
        return trust, {"assign": assign}
''')

fus_p = Path("/workspace/fusion.py")
prefix_f = fus_p.read_text().split(marker)[0] + marker
fus_p.write_text(prefix_f + '''    def assemble(self, pixels, tags, frame_logits, trust, context):
        """Return precomputed doubly stochastic assignment from context."""
        return context["assign"]
''')
PY
echo "Control 4 (strong-competent-baseline) applied"
