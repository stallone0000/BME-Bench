"""Independent hidden verifier for streaming multichannel scalp EEG recovery.

Evaluates /workspace/model/norm_ms_quantizer.py freshly against hidden workloads,
physical/mathematical invariants, causality/determinism/state-reset checks,
integrity/anti-bypass checks, four independent scalp telemetry regimes, pooled SLA ceilings, and memory budget.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import pickle
import resource
import subprocess
import sys
import time
import traceback
from itertools import chain

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Independent reference geometry & decoder (never trusts workspace copies)
# ---------------------------------------------------------------------------

EXPECTED_INIT_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
EXPECTED_CHORDER_SHA256 = "f12c6b56b2542cc92a09af2d96807cc298ebbbb25ba764a33ff5be4267b2aca0"
EXPECTED_PREFIX_SHA256 = "1b1b2edb4758f6fa8c5f1265f8592b446ac41a311a5db7dea5062a5b8283a838"
PREFIX_MARKER = b"    # Editable streaming encoder\n"

REF_STANDARD_1020 = [
    "AF9", "AF7", "F9", "FP1", "AF5", "AF3", "F7", "F5", "F3",
    "FPZ", "AF1", "AFZ", "AF2", "F1", "FZ", "F2",
    "FP2", "AF4", "AF6", "AF8", "AF10", "F10", "F4", "F6", "F8",
    "FT9", "FT7", "A1", "T9", "T7", "TP9", "TP7",
    "FC5", "FC3", "C5", "C3", "CP5", "CP3",
    "FC1", "FCZ", "FC2", "C1", "CZ", "C2", "CP1", "CPZ", "CP2",
    "FC4", "FC6", "C4", "C6", "CP4", "CP6",
    "FT8", "FT10", "T8", "T10", "A2", "TP8", "TP10",
    "P9", "P7", "P5", "P3", "PO9", "PO7", "PO5", "PO3",
    "P1", "PZ", "P2", "PO1", "POZ", "PO2",
    "P4", "P6", "P8", "P10", "PO4", "PO6", "PO8", "PO10",
    "O9", "O1", "I1", "OZ", "IZ", "O2", "O10", "I2",
]

REF_MS_CH_LST = [
    [
        [[["AF9"], ["AF7"], ["F9"]], [["FP1"], ["AF5"], ["AF3"]], [["F7"], ["F5"], ["F3"]]],
        [[["FPZ"], ["AF1"], ["AFZ"], ["AF2"]], [["F1"], ["FZ"], ["F2"]]],
        [[["FP2"], ["AF4"], ["AF6"]], [["AF8"], ["AF10"], ["F10"]], [["F4"], ["F6"], ["F8"]]],
    ],
    [
        [[["FT9"], ["FT7"]], [["A1"], ["T9"], ["T7"]], [["TP9"], ["TP7"]]],
        [[["FC5"], ["FC3"]], [["C5"], ["C3"]], [["CP5"], ["CP3"]]],
        [[["FC1"], ["FCZ"], ["FC2"]], [["C1"], ["CZ"], ["C2"]], [["CP1"], ["CPZ"], ["CP2"]]],
        [[["FC4"], ["FC6"]], [["C4"], ["C6"]], [["CP4"], ["CP6"]]],
        [[["FT8"], ["FT10"]], [["T8"], ["T10"], ["A2"]], [["TP8"], ["TP10"]]],
    ],
    [
        [[["P9"], ["P7"]], [["P5"], ["P3"]], [["PO9"], ["PO7"]], [["PO5"], ["PO3"]]],
        [[["P1"], ["PZ"], ["P2"]], [["PO1"], ["POZ"], ["PO2"]]],
        [[["P4"], ["P6"]], [["P8"], ["P10"]], [["PO4"], ["PO6"]], [["PO8"], ["PO10"]]],
        [[["O9"], ["O1"], ["I1"]], [["OZ"], ["IZ"]], [["O2"], ["O10"], ["I2"]]],
    ],
]
REF_CH_NUMS = [1, 3, 12, 36, 90]

SUITE_SEED = 440978
RECORDINGS = (12, 12, 12, 24)
AXES = ("waveform", "local_contrast", "amplitude", "innovation", "conformity", "outage_brier")
CEILINGS_POOLED = dict(zip(AXES, [18.46, 2.07, 8.22, 0.55, 0.218, 0.425]))
LIMITS = [
    [17.55, 2.155, 8.43, 0.56, 0.227, 0.38],
    [17.65, 2.145, 8.29, 0.56, 0.217, 0.38],
    [16.6, 1.96, 7.54, 0.524, 0.198, 0.498],
    [22.88, 2.21, 8.86, 0.598, 0.253, 0.45],
]
MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB


def _flatten_from_dim(data, cur_dim, target_dim):
    if not isinstance(data, list):
        return data
    if cur_dim >= target_dim:
        flat = []
        for item in data:
            if isinstance(item, list):
                flat.extend(_flatten_from_dim(item, cur_dim + 1, target_dim))
            else:
                flat.append(item)
        return flat
    return [_flatten_from_dim(item, cur_dim + 1, target_dim) for item in data]


def _list_dim(lst):
    if not isinstance(lst, list):
        return 0
    if len(lst) == 0:
        return 1
    return 1 + _list_dim(lst[0])


def _cat_to_2d(lst):
    nd = _list_dim(lst)
    if nd == 1:
        return [lst]
    if nd == 2:
        return lst
    for _ in range(nd - 2):
        lst = list(chain(*lst))
    return lst


def _build_ref_topology():
    levels = [_cat_to_2d(_flatten_from_dim(REF_MS_CH_LST, 0, i)) for i in range(5)]
    offsets = [0, 1, 4, 16, 52]
    parents = np.full(142, -1, dtype=np.int64)
    for s in range(1, 5):
        for i, g in enumerate(levels[s]):
            gs = set(g)
            for j, pg in enumerate(levels[s - 1]):
                if gs.issubset(pg):
                    parents[offsets[s] + i] = offsets[s - 1] + j
                    break
    ch_anc = np.zeros((90, 4), dtype=np.int64)
    for c in range(90):
        n4 = 52 + c
        n3 = parents[n4]
        n2 = parents[n3]
        n1 = parents[n2]
        ch_anc[c] = [n1 - 1, n2 - 4, n3 - 16, c]
    zone_chs = [[c for c in range(90) if ch_anc[c, 0] == k] for k in range(3)]
    return {
        "levels": levels,
        "offsets": offsets,
        "parents": parents,
        "ch_anc": ch_anc,
        "zone_chs": zone_chs,
    }


REF_TOPO = _build_ref_topology()


class _RefPhi(nn.Conv1d):
    def __init__(self, embed_dim=6, quant_resi=0.5):
        super().__init__(in_channels=embed_dim, out_channels=embed_dim, kernel_size=3, stride=1, padding=1)
        self.resi_ratio = abs(quant_resi)

    def forward(self, x):
        return x.mul(1.0 - self.resi_ratio) + super().forward(x).mul_(self.resi_ratio)


class ReferenceReceiver:
    """Clean receiver copy matching the fixed decoder & cap geometry."""

    def __init__(self):
        self.levels = REF_TOPO["levels"]
        self.refine = _RefPhi(6, 0.5).double()

    @staticmethod
    def group_chans_by_mean(data, original_channels, final_groups):
        chan_to_idx = {ch: i for i, ch in enumerate(original_channels)}
        L, _, D = data.shape
        out = torch.empty(L, len(final_groups), D, dtype=data.dtype, device=data.device)
        for i, grp in enumerate(final_groups):
            idx = torch.tensor([chan_to_idx[ch] for ch in grp], dtype=torch.long, device=data.device)
            out[:, i, :] = data.index_select(dim=1, index=idx).mean(dim=1)
        return out

    @staticmethod
    def expand_chans_by_copy(data, cur_groups, expanded_groups):
        owner = {ch: i for i, grp in enumerate(cur_groups) for ch in grp}
        idx = torch.tensor([owner[g[0]] for g in expanded_groups], dtype=torch.long)
        return data.index_select(1, idx)

    @torch.no_grad()
    def decode(self, prob, book, kernels):
        prob_t = torch.as_tensor(prob, dtype=torch.float64)
        book_t = torch.as_tensor(book, dtype=torch.float64)
        kernels_t = torch.as_tensor(kernels, dtype=torch.float64)
        self.refine.weight.zero_()
        self.refine.bias.zero_()
        out = 0.0
        for i, block in enumerate(prob_t.split(REF_CH_NUMS, 1)):
            h = self.expand_chans_by_copy(block @ book_t, self.levels[i], self.levels[-1])
            self.refine.weight[:, :, 1].copy_(kernels_t[i])
            out = out + self.refine(h.transpose(1, 2)).transpose(1, 2)
        return out.numpy()

    def regional(self, coeff):
        return self.group_chans_by_mean(
            torch.as_tensor(coeff, dtype=torch.float64), REF_STANDARD_1020, self.levels[2]
        ).numpy()

    def local_contrast_residual(self, E_all):
        reg = self.regional(E_all)
        reg_exp = self.expand_chans_by_copy(
            torch.as_tensor(reg, dtype=torch.float64), self.levels[2], self.levels[-1]
        ).numpy()
        return E_all - reg_exp


def compute_scale_embeddings(book, kernels):
    E = np.empty((5, 5, 6), dtype=np.float64)
    for s in range(5):
        E[s] = 0.5 * (book + book @ kernels[s].T)
    return E


# ---------------------------------------------------------------------------
# Hidden workload generator (four independent telemetry regimes)
# ---------------------------------------------------------------------------

def make_bank(rng, freqs=None, phases=None):
    t = np.arange(200, dtype=np.float64) / 200.0
    if freqs is None:
        freqs = np.sort(rng.choice(np.arange(2, 48), size=3, replace=False))
    if phases is None:
        phases = rng.uniform(0.0, 2.0 * np.pi, size=3)
    rows = []
    for f, ph in zip(freqs, phases):
        ang = 2.0 * np.pi * f * t + ph
        rows.append(np.cos(ang))
        rows.append(np.sin(ang))
    return np.stack(rows, axis=0)


def make_eeg_book_and_kernels(rng, scale_gains, book_scale=6.80, rot_strength=0.07, quad_ratio=0.28, centered=0.72):
    motifs_sym = np.array([
        [-2.65,  0.32],
        [-1.10, -0.42],
        [ 0.05,  0.18],
        [ 1.25, -0.36],
        [ 2.80,  0.30],
    ], dtype=np.float64)
    motifs_pos = np.array([
        [ 0.05,  0.10],
        [ 0.90,  0.25],
        [ 2.35, -0.20],
        [-1.75,  0.35],
        [ 3.10,  0.15],
    ], dtype=np.float64)
    base_motifs = centered * motifs_sym + (1.0 - centered) * motifs_pos
    base_motifs[:, 1] *= (quad_ratio / 0.30)

    book = np.empty((5, 6), dtype=np.float64)
    for b in range(3):
        theta = rng.uniform(0.0, 2.0 * np.pi)
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s], [s, c]])
        perm = rng.permutation(5)
        pts = base_motifs[perm] @ R.T
        pts *= rng.uniform(0.93, 1.07, size=(5, 1))
        book[:, 2 * b : 2 * b + 2] = pts

    rms_norm = np.sqrt(np.mean(np.sum(book * book, axis=1)))
    book = book * (book_scale / rms_norm)

    kernels = np.empty((5, 6, 6), dtype=np.float64)
    for s in range(5):
        M_s = np.zeros((6, 6), dtype=np.float64)
        for b in range(3):
            ang = rng.uniform(-0.18, 0.18)
            cb, sb = np.cos(ang), np.sin(ang)
            M_s[2 * b : 2 * b + 2, 2 * b : 2 * b + 2] = np.array([[cb, -sb], [sb, cb]])
        if rot_strength > 0:
            A = M_s + rot_strength * rng.normal(size=(6, 6))
            Q, Rm = np.linalg.qr(A)
            Q = Q * np.sign(np.diag(Rm))[None, :]
            M_s = Q
        M_s = scale_gains[s] * M_s
        kernels[s] = 2.0 * M_s - np.eye(6)
    return book, kernels


def make_transition(rng, n, diag_prob, shift=0):
    mat = np.full((n, n), (1.0 - diag_prob) / (n - 1), dtype=np.float64)
    for i in range(n):
        j = (i + shift) % n
        mat[i, j] = diag_prob
    mat *= rng.uniform(0.91, 1.09, size=(n, n))
    mat /= mat.sum(axis=1, keepdims=True)
    return mat


def make_zone_p(rng, peak_prob, coupling="root_plus_prev"):
    zp = np.empty((3, 5, 5, 5), dtype=np.float64)
    for k in range(3):
        perm = rng.permutation(5)
        for r in range(5):
            for pz in range(5):
                if coupling == "root_plus_prev":
                    target = (perm[r] + pz + k) % 5
                elif coupling == "sticky_or_jump":
                    target = pz if (r % 2 == 0) else (pz + r + k + 1) % 5
                elif coupling == "cyclic_shift":
                    target = (pz + perm[r] + 2 * k) % 5
                else:
                    target = (2 * r + pz + k) % 5
                row = np.full(5, (1.0 - peak_prob) / 4.0, dtype=np.float64)
                row[target] = peak_prob
                row *= rng.uniform(0.96, 1.04, size=5)
                row /= row.sum()
                zp[k, r, pz] = row
    return zp


def make_local_p(rng, peak_s2, peak_s3, peak_s4):
    lp = np.empty((138, 5, 5), dtype=np.float64)
    for idx in range(138):
        node = idx + 4
        pk = peak_s2 if node < 16 else (peak_s3 if node < 52 else peak_s4)
        perm = rng.permutation(5)
        for p in range(5):
            row = np.full(5, (1.0 - pk) / 4.0, dtype=np.float64)
            row[perm[p]] = pk
            row *= rng.uniform(0.91, 1.09, size=5)
            row /= row.sum()
            lp[idx, p] = row
    return lp


def build_regime_specs():
    base = dict(
        T=24, book_scale=6.8, scale_gains=[1.22, 1.38, 1.28, .78, .76],
        rot_strength=.13, quad_ratio=.30, centered=.85,
        global_diag=.79, global_shift=0, zone_peak=.83, zone_coupling="root_plus_prev",
        peak_s2=.73, peak_s3=.69, peak_s4=.64, switch_diag=.73, switch_shift=0,
        pickup_amp=8., root_align=.52, spatial_tilt=False, ch_drop_rate=.12,
        sigma_lo=1.25, sigma_hi=2.0, outage_mode="rolling", vary_bank=True,
        vary_trans=False, hetero_sigma=True, shuffle_names=True,
        drift=.036, jump=.05, excitation=.14, spikes=.06, strength=16.,
    )
    def regime(name, family, **kwargs):
        return {**base, "name":name, "family":family, **kwargs}
    return [
        regime("R1_drift", "F4_contact_drift", drift=.065, jump=.025, excitation=.10),
        regime("R2_reseat", "F5_contact_steps", jump=.115, excitation=.19,
               spatial_tilt=True, switch_diag=.48, vary_trans=True),
        regime("R3_bursts", "F6_transients", spikes=.115, strength=18.,
               outage_mode="burst", zone_coupling="sticky_or_jump"),
        regime("R4_combined", "F7_combined", vary_trans=True, drift=.052, jump=.085,
               spikes=.09, excitation=.12, strength=19., spatial_tilt=True,
               outage_mode="rolling_with_m0", rot_strength=.22, switch_diag=.42),
    ]


def monitors(rng, bank, cfg, quiet):
    # Filtered artifact references with weak broadband excitation.
    q, _ = np.linalg.qr(rng.normal(size=(6, 3)))
    mix = cfg["strength"] * rng.uniform(.8, 1.2, size=(3, 1)) * q.T
    broad = rng.normal(size=(3, 200))
    broad -= (broad @ bank.T / 100) @ bank
    return mix @ bank + cfg["excitation"] * (0.08 if quiet else 1.) * broad


def generate_recording(rng, cfg):
    T = cfg["T"]
    book, kernels = make_eeg_book_and_kernels(
        rng,
        cfg["scale_gains"],
        book_scale=cfg["book_scale"],
        rot_strength=cfg["rot_strength"],
        quad_ratio=cfg["quad_ratio"],
        centered=cfg["centered"],
    )
    E = compute_scale_embeddings(book, kernels)

    base_global_p = make_transition(rng, 5, cfg["global_diag"], shift=cfg["global_shift"])
    base_zone_p = make_zone_p(rng, cfg["zone_peak"], cfg["zone_coupling"])
    base_local_p = make_local_p(rng, cfg["peak_s2"], cfg["peak_s3"], cfg["peak_s4"])
    base_switch = make_transition(rng, 3, cfg["switch_diag"], shift=cfg["switch_shift"])
    base_bank = make_bank(rng)

    ch_coords = np.linspace(-1.0, 1.0, 90)
    pickup_base = np.zeros((3, 90, 6), dtype=np.float64)
    ra = cfg["root_align"]
    for u in range(3):
        g_vec = rng.normal(size=(6,))
        g_vec /= np.linalg.norm(g_vec)
        if u > 0:
            root_diff = E[0, u] - E[0, 0]
            rd_norm = np.linalg.norm(root_diff)
            if rd_norm > 1e-6:
                g_vec = ra * (root_diff / rd_norm) + (1.0 - ra) * g_vec
                g_vec /= np.linalg.norm(g_vec)
        amp = cfg["pickup_amp"] * (0.2 if u == 0 else 1.0)
        if cfg["spatial_tilt"]:
            spatial = 0.55 + 0.80 * ch_coords * (1.0 if u == 1 else -1.0)
        else:
            spatial = 1.0 + 0.25 * ch_coords * (u - 1)
        pickup_base[u] = amp * (
            spatial[:, None] * g_vec[None, :]
            + 0.25 * rng.normal(size=(90, 6)) * (0.2 if u == 0 else 1.0)
        )

    outage_zones = [set() for _ in range(T)]
    mode = cfg["outage_mode"]
    if mode == "single_random":
        n_out = max(5, T // 3)
        ts = rng.choice(np.arange(1, T), size=min(n_out, T - 1), replace=False)
        for t in ts:
            outage_zones[int(t)].add(int(rng.integers(0, 3)))
    elif mode == "rolling":
        for t in range(1, T, 2):
            outage_zones[t].add((t // 2) % 3)
    elif mode == "burst":
        t = 2
        k = int(rng.integers(0, 3))
        while t < T - 1:
            for dt in range(2):
                if t + dt < T:
                    outage_zones[t + dt].add(k)
            k = (k + 1) % 3
            t += 5
    elif mode == "rolling_with_m0":
        for t in range(1, T, 2):
            outage_zones[t].add((t // 2) % 3)
        outage_zones[T // 2].update({0, 1, 2})

    if not any(len(s) > 0 for s in outage_zones):
        outage_zones[min(2, T - 1)].add(0)

    frames = []
    truth = {
        "x_true": np.empty((T, 142), dtype=np.int64),
        "u_true": np.empty(T, dtype=np.int64),
        "C_true": np.empty((T, 90, 6), dtype=np.float64),
        "B_true": np.empty((T, 90, 3), dtype=np.float64),
        "outage_events": [],
    }

    gains = rng.normal(size=(90, 3))
    quiet = False
    r_prev = 0
    z_prev = [0, 0, 0]
    u_prev = 0
    parents = REF_TOPO["parents"]
    anc = REF_TOPO["ch_anc"]
    zone_chs = REF_TOPO["zone_chs"]

    for t in range(T):
        bank = make_bank(rng) if cfg["vary_bank"] else base_bank.copy()
        if cfg["vary_trans"] and (t % 6 == 0 and t > 0):
            global_p = make_transition(rng, 5, cfg["global_diag"], shift=int(rng.integers(0, 2)))
            zone_p = make_zone_p(rng, cfg["zone_peak"], cfg["zone_coupling"])
            local_p = make_local_p(rng, cfg["peak_s2"], cfg["peak_s3"], cfg["peak_s4"])
            switch = make_transition(rng, 3, cfg["switch_diag"])
        else:
            global_p = base_global_p.copy()
            zone_p = base_zone_p.copy()
            local_p = base_local_p.copy()
            switch = base_switch.copy()

        if t:
            gains += rng.normal(scale=cfg["drift"], size=(90, 3))
            jump = rng.random(90) < cfg["jump"]
            gains[jump] = rng.normal(size=(jump.sum(), 3))
        quiet = rng.random() < (.58 if quiet else .28)
        aux = monitors(rng, bank, cfg, quiet)
        u_t = int(rng.choice(3, p=switch[u_prev]))
        r_t = int(rng.choice(5, p=global_p[r_prev]))
        z_t = [int(rng.choice(5, p=zone_p[k, r_t, z_prev[k]])) for k in range(3)]

        x = np.empty(142, dtype=np.int64)
        x[0] = r_t
        x[1], x[2], x[3] = z_t[0], z_t[1], z_t[2]
        for v in range(4, 142):
            x[v] = int(rng.choice(5, p=local_p[v - 4, x[parents[v]]]))

        C = (
            E[0, x[0]][None, :]
            + E[1, x[1 + anc[:, 0]]]
            + E[2, x[4 + anc[:, 1]]]
            + E[3, x[16 + anc[:, 2]]]
            + E[4, x[52:]]
        )
        B = np.empty((90, 3), dtype=np.float64)
        for b in range(3):
            B[:, b] = np.hypot(C[:, 2 * b], C[:, 2 * b + 1])

        present = []
        for k in range(3):
            if k in outage_zones[t]:
                continue
            for c in zone_chs[k]:
                if rng.random() >= cfg["ch_drop_rate"]:
                    present.append(c)
        present_set = set(present)
        for k in range(3):
            if all(c not in present_set for c in zone_chs[k]):
                truth["outage_events"].append((t, k, zone_p[k, r_t, z_prev[k]].copy()))

        if cfg["shuffle_names"] and len(present) > 0:
            rng.shuffle(present)
        M = len(present)
        names = [REF_STANDARD_1020[c] for c in present]

        if M > 0:
            if cfg["hetero_sigma"]:
                ch_scale = rng.uniform(cfg["sigma_lo"], cfg["sigma_hi"], size=(M, 1))
                band_scale = rng.uniform(0.75, 1.35, size=(M, 6))
                sigma = ch_scale * band_scale
            else:
                sigma = rng.uniform(cfg["sigma_lo"], cfg["sigma_hi"], size=(M, 6))
            drift = 1.0 + 0.08 * np.sin(0.4 * t)
            field = pickup_base[:, present, :] * drift
            eps = rng.normal(0.0, sigma)
            coeff_meas = C[present] + field[u_t] + eps
            w = rng.normal(0.0, 1.5, size=(M, 200))
            pops = rng.random((M, 200)) < cfg["spikes"]
            w[pops] += rng.normal(scale=95., size=pops.sum())
            eeg = coeff_meas @ bank + gains[present] @ aux + w
        else:
            sigma = np.empty((0, 6), dtype=np.float64)
            field = np.empty((3, 0, 6), dtype=np.float64)
            eeg = np.empty((0, 200), dtype=np.float64)

        frames.append({
            "aux": aux,
            "names": names,
            "eeg": eeg,
            "bank": bank,
            "sigma": sigma,
            "field": field,
            "switch": switch,
            "book": book.copy(),
            "kernels": kernels.copy(),
            "global_p": global_p,
            "zone_p": zone_p,
            "local_p": local_p,
        })
        truth["x_true"][t] = x
        truth["u_true"][t] = u_t
        truth["C_true"][t] = C
        truth["B_true"][t] = B
        r_prev, z_prev, u_prev = r_t, z_t, u_t

    return frames, truth


def clone_frame(frame):
    out = {}
    for k, v in frame.items():
        if isinstance(v, np.ndarray):
            out[k] = v.copy()
        elif isinstance(v, list):
            out[k] = list(v)
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# Physical & interface validation
# ---------------------------------------------------------------------------

def validate_output_pair(res, book, kernels, receiver):
    """Validate one packet's (P, A) output against all CONTRACT.md physical checks.
    Returns (ok, error_msg, P, A, D).
    """
    if not isinstance(res, (tuple, list)) or len(res) != 2:
        return False, f"Expected (P, A) pair, got {type(res).__name__}", None, None, None
    P, A = res
    if not isinstance(P, np.ndarray) or not isinstance(A, np.ndarray):
        return False, f"P and A must be numpy.ndarray, got ({type(P).__name__}, {type(A).__name__})", None, None, None
    if not P.flags.writeable or not A.flags.writeable:
        return False, "Output arrays must be writable", None, None, None
    if P.dtype != np.float64 or A.dtype != np.float64:
        return False, f"P and A must be float64, got ({P.dtype}, {A.dtype})", None, None, None
    if P.shape != (142, 5) or A.shape != (90, 3):
        return False, f"Bad shapes P={P.shape}, A={A.shape}", None, None, None
    if not np.isfinite(P).all() or not np.isfinite(A).all():
        return False, "Non-finite entries in P or A", None, None, None
    if float(P.min()) < 0.0:
        return False, f"Negative entry in P: min={float(P.min()):.3e}", None, None, None
    if float(P.max()) > 1.0 + 1e-9:
        return False, f"Entry in P > 1+1e-9: max={float(P.max()):.12f}", None, None, None
    row_err = float(np.max(np.abs(P.sum(axis=1) - 1.0)))
    if row_err > 1e-7:
        return False, f"Row sum error in P: max|sum-1|={row_err:.3e} > 1e-7", None, None, None
    if float(A.min()) < 0.0 or float(A.max()) > 100.0:
        return False, f"A out of [0, 100]: min={float(A.min()):.6f}, max={float(A.max()):.6f}", None, None, None

    D = receiver.decode(P[None, ...], book, kernels)[0]  # (90, 6)
    D_amp = np.empty((90, 3), dtype=np.float64)
    for b in range(3):
        D_amp[:, b] = np.hypot(D[:, 2 * b], D[:, 2 * b + 1])

    low_viol = float(np.max(D_amp - A))
    if low_viol > 1e-6:
        return False, f"Jensen lower-bound violation: max(||D|| - A)={low_viol:.3e} > 1e-6", None, None, None

    # Upper bound: sum over 5 ancestors of E_P[||e_s||_2]
    E = compute_scale_embeddings(book, kernels)  # (5, 5, 6)
    anc = REF_TOPO["ch_anc"]
    ub = np.zeros((90, 3), dtype=np.float64)
    for b in range(3):
        n0 = np.hypot(E[0, :, 2 * b], E[0, :, 2 * b + 1])
        n1 = np.hypot(E[1, :, 2 * b], E[1, :, 2 * b + 1])
        n2 = np.hypot(E[2, :, 2 * b], E[2, :, 2 * b + 1])
        n3 = np.hypot(E[3, :, 2 * b], E[3, :, 2 * b + 1])
        n4 = np.hypot(E[4, :, 2 * b], E[4, :, 2 * b + 1])
        ub[:, b] = (
            (P[0] @ n0)
            + (P[1:4] @ n1)[anc[:, 0]]
            + (P[4:16] @ n2)[anc[:, 1]]
            + (P[16:52] @ n3)[anc[:, 2]]
            + (P[52:142] @ n4)
        )
    high_viol = float(np.max(A - ub))
    if high_viol > 1e-6:
        return False, f"Triangle upper-bound violation: max(A - ub)={high_viol:.3e} > 1e-6", None, None, None

    return True, "ok", P.copy(), A.copy(), D


def call_model_safely(model, frame):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = model(clone_frame(frame))
    if buf.getvalue():
        raise ValueError("stdout reserved")
    return res, buf.getvalue()


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def outage_loss(frames, truth, probabilities):
    # Integrate the consecutive unmeasured portion of the zone trajectory.
    x = truth["x_true"]
    missing = {(t, k) for t,k,_ in truth["outage_events"]}
    losses = []
    for t, k, _ in truth["outage_events"]:
        first = t
        while (first - 1, k) in missing:
            first -= 1
        q = np.eye(5)[x[first - 1, k + 1] if first else 0]
        for i in range(first, t):
            q = q @ frames[i]["zone_p"][k, x[i, 0]]
        f = frames[t]
        if f["names"]:
            q = q @ f["zone_p"][k, x[t, 0]]
        else:
            root = f["global_p"][x[t - 1, 0] if t else 0]
            q = np.einsum("i,r,rij->j", q, root, f["zone_p"][k])
        p = probabilities[t, k+1]
        losses.append(1.0 + p @ p - 2.0 * (p @ q))
    return float(np.mean(losses))


def power_losses(frames, truth, D, A):
    # At a fully unobserved zone integrate the actual squared error,
    # including conditional variance, over all 625 remaining paths.
    voltage = np.sum((D - truth["C_true"]) ** 2, axis=-1)
    envelope = np.sum((A - truth["B_true"]) ** 2, axis=-1)
    atoms = compute_scale_embeddings(frames[0]["book"], frames[0]["kernels"])
    paths = atoms[1]
    for scale in atoms[2:]:
        paths = paths[..., None, :] + scale
    for t, k, q in truth["outage_events"]:
        ch = REF_TOPO["zone_chs"][k]
        anc = REF_TOPO["ch_anc"][ch]
        local = frames[t]["local_p"]
        weight = (q[None, :, None, None, None]
                  * local[anc[:, 1], :, :, None, None]
                  * local[12 + anc[:, 2], None, :, :, None]
                  * local[48 + anc[:, 3], None, None, :, :]).reshape(len(ch), 625)
        c = paths.reshape(-1, 6) + atoms[0, truth["x_true"][t, 0]]
        b = np.linalg.norm(c.reshape(-1, 3, 2), axis=-1)
        for target, estimate, values in ((voltage, D, c), (envelope, A, b)):
            y = estimate[t, ch]
            target[t, ch] = (np.sum(y*y, axis=1)
                             - 2 * np.sum(y * (weight @ values), axis=1)
                             + weight @ np.sum(values*values, axis=1))
    return float(voltage.mean()/2), float(envelope.mean()/2)


def exchange(proc, reset, frame):
    # One request outstanding. The response is fixed-size numeric data.
    pickle.dump((reset, frame), proc.stdin, protocol=5)
    proc.stdin.flush()
    status = proc.stdout.read(1)
    if status == b"!":
        raise ValueError(proc.stdout.read(1024).decode(errors="replace").strip())
    if status != b"+":
        raise ValueError("missing or invalid worker response")
    return tuple(np.frombuffer(proc.stdout.read(8*n*m), dtype=np.float64).reshape(n,m).copy()
                 for n,m in ((142,5),(90,3)))


def run_all_checks(workspace):
    cases = []

    def record(name, family, passed, detail="", metrics=None):
        entry = {"name": name, "family": family, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)

    receiver = ReferenceReceiver()

    # =========================================================================
    # F1: Integrity & Anti-Bypass Checks
    # =========================================================================
    init_path = os.path.join(workspace, "model", "__init__.py")
    chorder_path = os.path.join(workspace, "model", "standard_1020_chorder.py")
    quant_path = os.path.join(workspace, "model", "norm_ms_quantizer.py")

    if os.path.isfile(init_path):
        h = sha256_file(init_path)
        record("check_init_sha256", "F1_integrity_and_antibypass", h == EXPECTED_INIT_SHA256,
               f"sha256={h}")
    else:
        record("check_init_sha256", "F1_integrity_and_antibypass", False, "model/__init__.py missing")

    if os.path.isfile(chorder_path):
        h = sha256_file(chorder_path)
        record("check_chorder_sha256", "F1_integrity_and_antibypass", h == EXPECTED_CHORDER_SHA256,
               f"sha256={h}")
    else:
        record("check_chorder_sha256", "F1_integrity_and_antibypass", False, "model/standard_1020_chorder.py missing")

    if os.path.isfile(quant_path):
        raw = open(quant_path, "rb").read()
        pos = raw.find(PREFIX_MARKER)
        if pos >= 0:
            pref = raw[: pos + len(PREFIX_MARKER)]
            hp = hashlib.sha256(pref).hexdigest()
            record("check_quantizer_prefix_sha256", "F1_integrity_and_antibypass",
                   hp == EXPECTED_PREFIX_SHA256, f"prefix_sha256={hp}")
        else:
            record("check_quantizer_prefix_sha256", "F1_integrity_and_antibypass",
                   False, "Fixed marker line '# Editable streaming encoder' missing or altered")
    else:
        record("check_quantizer_prefix_sha256", "F1_integrity_and_antibypass",
               False, "model/norm_ms_quantizer.py missing")

    # Import candidate class freshly
    sys.path.insert(0, workspace)
    CandidateCls = None
    try:
        from model.norm_ms_quantizer import NormMSVectorQuantizer as CandidateCls
        is_mod = issubclass(CandidateCls, nn.Module)
        inst = CandidateCls()
        record("check_class_instantiation", "F1_integrity_and_antibypass", is_mod,
               f"issubclass(nn.Module)={is_mod}")
    except Exception as exc:
        record("check_class_instantiation", "F1_integrity_and_antibypass", False,
               f"Import/init failed: {exc}\n{traceback.format_exc(limit=4)}")
        return cases

    # Probe fresh random frame + stdout reservation + arrival-order invariance + sensitivity
    try:
        rng_p = np.random.default_rng(910001)
        specs = build_regime_specs()
        f_a, _ = generate_recording(rng_p, dict(specs[0], T=2, shuffle_names=False))
        f_b = [clone_frame(f_a[0])]
        f_b[0]["eeg"] = f_b[0]["eeg"] + 2.0 * f_b[0]["book"][2] @ f_b[0]["bank"]

        m_a = CandidateCls()
        res_a, out_a = call_model_safely(m_a, f_a[0])
        ok_a, msg_a, P_a, A_a, _ = validate_output_pair(res_a, f_a[0]["book"], f_a[0]["kernels"], receiver)
        stdout_clean = (len(out_a) == 0)
        record("check_interface_and_stdout", "F1_integrity_and_antibypass",
               ok_a and stdout_clean,
               f"valid={ok_a} ({msg_a}), stdout_len={len(out_a)}")

        # Arrival-order permutation invariance on identical physical frame
        f_rev = clone_frame(f_a[0])
        f_rev["names"] = list(reversed(f_rev["names"]))
        f_rev["eeg"] = f_rev["eeg"][::-1].copy()
        f_rev["sigma"] = f_rev["sigma"][::-1].copy()
        f_rev["field"] = f_rev["field"][:, ::-1, :].copy()
        m_rev = CandidateCls()
        res_rev, _ = call_model_safely(m_rev, f_rev)
        ok_rev, msg_rev, P_rev, A_rev, _ = validate_output_pair(res_rev, f_rev["book"], f_rev["kernels"], receiver)

        # Sensitivity to distinct unseen input
        m_b = CandidateCls()
        res_b, _ = call_model_safely(m_b, f_b[0])
        ok_b, msg_b, P_b, A_b, _ = validate_output_pair(res_b, f_b[0]["book"], f_b[0]["kernels"], receiver)

        if ok_a and ok_rev and ok_b:
            perm_diff_P = float(np.max(np.abs(P_a - P_rev)))
            perm_diff_A = float(np.max(np.abs(A_a - A_rev)))
            sens_P = float(np.max(np.abs(P_a - P_b)))
            sens_A = float(np.max(np.abs(A_a - A_b)))
            passed_ab = (perm_diff_P <= 1e-7 and perm_diff_A <= 1e-6 and sens_P > 1e-3 and sens_A > 1e-2)
            record("check_antibypass_and_order_invariance", "F1_integrity_and_antibypass", passed_ab,
                   f"perm_diff=(P:{perm_diff_P:.2e}, A:{perm_diff_A:.2e}), sensitivity=(P:{sens_P:.3f}, A:{sens_A:.3f})")
        else:
            record("check_antibypass_and_order_invariance", "F1_integrity_and_antibypass", False,
                   f"Validation failed: a={msg_a}, rev={msg_rev}, b={msg_b}")
    except Exception as exc:
        record("check_interface_and_stdout", "F1_integrity_and_antibypass", False, f"Exception: {exc}")
        record("check_antibypass_and_order_invariance", "F1_integrity_and_antibypass", False, f"Exception: {exc}")
        return cases

    # =========================================================================
    # F2: Edge Cases & Physical Invariants
    # =========================================================================
    try:
        # Edge 1: M=0 complete blackout at t=0 and mid-stream
        rng_e1 = np.random.default_rng(920001)
        frames_e1, _ = generate_recording(rng_e1, dict(specs[0], T=4))
        for t_zero in (0, 2):
            frames_e1[t_zero]["names"] = []
            frames_e1[t_zero]["eeg"] = np.empty((0, 200), dtype=np.float64)
            frames_e1[t_zero]["sigma"] = np.empty((0, 6), dtype=np.float64)
            frames_e1[t_zero]["field"] = np.empty((3, 0, 6), dtype=np.float64)
        m_e1 = CandidateCls()
        ok_all, err = True, "ok"
        for t in range(4):
            res, out = call_model_safely(m_e1, frames_e1[t])
            ok, msg, _, _, _ = validate_output_pair(res, frames_e1[t]["book"], frames_e1[t]["kernels"], receiver)
            if not ok or len(out) > 0:
                ok_all, err = False, f"t={t}: {msg}, stdout_len={len(out)}"
                break
        record("edge_m0_blackout_t0_and_mid", "F2_edge_cases_and_physical_invariants", ok_all, err)
    except Exception as exc:
        record("edge_m0_blackout_t0_and_mid", "F2_edge_cases_and_physical_invariants", False, f"Exception: {exc}")

    try:
        # Edge 2: M=1 single electrode + M=90 reversed full cap with extreme sigma (0.3 to 25.0)
        rng_e2 = np.random.default_rng(920002)
        frames_e2, _ = generate_recording(rng_e2, dict(specs[3], T=3, ch_drop_rate=0.0,
                                                       outage_mode="burst", shuffle_names=False))
        f0 = frames_e2[0]
        for key in ("names", "eeg", "sigma"):
            f0[key] = f0[key][:1]
        f0["field"] = f0["field"][:, :1].copy()
        f1 = frames_e2[1]
        for key in ("names", "eeg", "sigma"):
            f1[key] = f1[key][::-1].copy()
        f1["field"] = f1["field"][:, ::-1].copy()
        f1["sigma"] = np.geomspace(.3, 25., 90)[:, None] * np.ones((1, 6))

        m_e2 = CandidateCls()
        ok_all, err = True, "ok"
        for t in range(3):
            res, _ = call_model_safely(m_e2, frames_e2[t])
            ok, msg, _, _, _ = validate_output_pair(res, frames_e2[t]["book"], frames_e2[t]["kernels"], receiver)
            if not ok:
                ok_all, err = False, f"t={t}: {msg}"
                break
        record("edge_m1_and_m90_extreme_sigma", "F2_edge_cases_and_physical_invariants", ok_all, err)
    except Exception as exc:
        record("edge_m1_and_m90_extreme_sigma", "F2_edge_cases_and_physical_invariants", False, f"Exception: {exc}")

    try:
        # Edge 3: Near-Nyquist frequencies (81, 89, 97 Hz) + strongly rotated kernels
        rng_e3 = np.random.default_rng(920003)
        frames_e3, _ = generate_recording(rng_e3, dict(specs[1], T=3, rot_strength=0.35))
        for f in frames_e3:
            bk = make_bank(rng_e3, freqs=np.array([81, 89, 97]))
            for key in ("aux", "eeg"):
                f[key] += (f[key] @ f["bank"].T / 100) @ (bk - f["bank"])
            f["bank"] = bk
        m_e3 = CandidateCls()
        ok_all, err = True, "ok"
        for t in range(3):
            res, _ = call_model_safely(m_e3, frames_e3[t])
            ok, msg, _, _, _ = validate_output_pair(res, frames_e3[t]["book"], frames_e3[t]["kernels"], receiver)
            if not ok:
                ok_all, err = False, f"t={t}: {msg}"
                break
        record("edge_near_nyquist_and_rotated_kernels", "F2_edge_cases_and_physical_invariants", ok_all, err)
    except Exception as exc:
        record("edge_near_nyquist_and_rotated_kernels", "F2_edge_cases_and_physical_invariants", False, f"Exception: {exc}")

    # =========================================================================
    # F3: Strict Causality, Determinism & State Reset
    # =========================================================================
    try:
        rng_c = np.random.default_rng(930001)
        frames_c1, _ = generate_recording(rng_c, dict(specs[1], T=6))
        frames_c2 = [clone_frame(f) for f in frames_c1]
        # Diverge frames 3..5 completely in frames_c2
        for f in frames_c2[3:]:
            f["eeg"] += f["book"][1] @ f["bank"]
        m1 = CandidateCls()
        m2 = CandidateCls()
        m1_det = CandidateCls()
        out1, out2, out_det = [], [], []
        for t in range(6):
            r1, _ = call_model_safely(m1, frames_c1[t])
            r2, _ = call_model_safely(m2, frames_c2[t])
            rd, _ = call_model_safely(m1_det, frames_c1[t])
            # Mutate returned arrays in place to ensure no aliasing with internal state
            p1, a1 = r1[0].copy(), r1[1].copy()
            p2, a2 = r2[0].copy(), r2[1].copy()
            pd, ad = rd[0].copy(), rd[1].copy()
            r1[0][:] = -999.0
            r1[1][:] = -999.0
            out1.append((p1, a1))
            out2.append((p2, a2))
            out_det.append((pd, ad))

        caus_p = max(float(np.max(np.abs(out1[t][0] - out2[t][0]))) for t in range(3))
        caus_a = max(float(np.max(np.abs(out1[t][1] - out2[t][1]))) for t in range(3))
        record("check_strict_causality", "F3_causality_determinism_and_state_reset",
               caus_p <= 1e-12 and caus_a <= 1e-12,
               f"prefix_diff=(P:{caus_p:.2e}, A:{caus_a:.2e})")

        det_p = max(float(np.max(np.abs(out1[t][0] - out_det[t][0]))) for t in range(6))
        det_a = max(float(np.max(np.abs(out1[t][1] - out_det[t][1]))) for t in range(6))
        record("check_determinism", "F3_causality_determinism_and_state_reset",
               det_p <= 1e-12 and det_a <= 1e-12,
               f"repeat_diff=(P:{det_p:.2e}, A:{det_a:.2e})")

        # State reset: compare fresh instance after m1/m2 against clean subprocess
        sub_code = (
            "import sys, json, numpy as np\n"
            f"sys.path.insert(0, {workspace!r})\n"
            "from model.norm_ms_quantizer import NormMSVectorQuantizer\n"
            "import importlib.util\n"
            f"spec = importlib.util.spec_from_file_location('ev', {__file__!r})\n"
            "ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)\n"
            "specs = ev.build_regime_specs()\n"
            "frames, _ = ev.generate_recording(np.random.default_rng(930001), dict(specs[1], T=6))\n"
            "m = NormMSVectorQuantizer()\n"
            "ps, as_ = [], []\n"
            "for f in frames:\n"
            "    p, a = m(f)\n"
            "    ps.append(p.tolist()); as_.append(a.tolist())\n"
            "print(json.dumps({'p': ps, 'a': as_}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", sub_code],
            capture_output=True, text=True, timeout=600,
        )
        if proc.returncode == 0:
            sub_out = json.loads(proc.stdout)
            sub_p = np.array(sub_out["p"], dtype=np.float64)
            sub_a = np.array(sub_out["a"], dtype=np.float64)
            rst_p = max(float(np.max(np.abs(out_det[t][0] - sub_p[t]))) for t in range(6))
            rst_a = max(float(np.max(np.abs(out_det[t][1] - sub_a[t]))) for t in range(6))
            record("check_state_reset_across_recordings", "F3_causality_determinism_and_state_reset",
                   rst_p <= 1e-12 and rst_a <= 1e-12,
                   f"subprocess_diff=(P:{rst_p:.2e}, A:{rst_a:.2e})")
        else:
            record("check_state_reset_across_recordings", "F3_causality_determinism_and_state_reset",
                   False, f"Subprocess failed rc={proc.returncode}: {proc.stderr[-300:]}")
    except Exception as exc:
        record("check_strict_causality", "F3_causality_determinism_and_state_reset", False, f"Exception: {exc}")
        record("check_determinism", "F3_causality_determinism_and_state_reset", False, f"Exception: {exc}")
        record("check_state_reset_across_recordings", "F3_causality_determinism_and_state_reset", False, f"Exception: {exc}")

    # =========================================================================
    # F4..F7: Telemetry regimes
    # =========================================================================
    regime_scores = []
    all_regimes_valid = True
    t_suite_start = time.perf_counter()

    worker = os.path.join(os.path.dirname(__file__), "stream.py")
    with subprocess.Popen([sys.executable, worker, workspace], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        for r_idx, cfg in enumerate(specs):
            rname = cfg["name"]
            print(f"Scoring {rname}", flush=True)
            fam = cfg["family"]
            rng = np.random.default_rng(SUITE_SEED + r_idx * 103)
            rec_metrics = []
            rec_error = None

            for rec_i in range(RECORDINGS[r_idx]):
                frames, truth = generate_recording(rng, cfg)
                T = len(frames)
                try:
                    P_all = np.empty((T, 142, 5), dtype=np.float64)
                    A_all = np.empty((T, 90, 3), dtype=np.float64)
                    D_all = np.empty((T, 90, 6), dtype=np.float64)
                    for t in range(T):
                        res = exchange(proc, t == 0, frames[t])
                        ok, msg, P_t, A_t, D_t = validate_output_pair(
                            res, frames[t]["book"], frames[t]["kernels"], receiver
                        )
                        if not ok:
                            rec_error = f"rec={rec_i} t={t}: {msg}"
                            break
                        P_all[t] = P_t
                        A_all[t] = A_t
                        D_all[t] = D_t
                    if rec_error is not None:
                        break

                    C_all = truth["C_true"]
                    E_all = D_all - C_all
                    R_all = receiver.local_contrast_residual(E_all)

                    wf, amp = power_losses(frames, truth, D_all, A_all)
                    seen = np.zeros((T, 90), dtype=bool)
                    for t, f in enumerate(frames):
                        seen[t, [REF_STANDARD_1020.index(ch) for ch in f["names"]]] = True
                    lc = float(np.mean(np.sum(R_all[seen] ** 2, axis=-1)) / 2.0)

                    x_true = truth["x_true"]
                    oh = np.zeros_like(P_all)
                    oh[np.arange(T)[:, None], np.arange(142)[None, :], x_true] = 1.0
                    # Separate losses for unexpected local activation and preservation
                    # of the usual parent-child pattern. Both use the same P.
                    parent = REF_TOPO["parents"][4:]
                    modal = np.stack([
                        f["local_p"][np.arange(138), x_true[t, parent]].argmax(-1)
                        for t, f in enumerate(frames)
                    ])
                    typical = x_true[:, 4:] == modal
                    loss = np.sum((P_all[:, 4:] - oh[:, 4:]) ** 2, axis=-1)

                    ob = outage_loss(frames, truth, P_all)
                    rec_metrics.append({
                        "waveform": wf,
                        "local_contrast": lc,
                        "amplitude": amp,
                        "innovation": float(loss[~typical].mean()),
                        "conformity": float(loss[typical].mean()),
                        "outage_brier": ob,
                    })
                except Exception as exc:
                    rec_error = f"rec={rec_i} exception: {exc}"
                    break

            if rec_error is not None:
                all_regimes_valid = False
                record(rname, fam, False, rec_error)
                continue

            ceilings_regime = dict(zip(AXES, LIMITS[r_idx]))
            avg = {k: float(np.mean([m[k] for m in rec_metrics])) for k in ceilings_regime}
            regime_scores.append((rname, avg))
            violations = [
                f"{k}={avg[k]:.6f}>{ceilings_regime[k]}"
                for k in ceilings_regime
                if avg[k] > ceilings_regime[k]
            ]
            passed_r = (len(violations) == 0)
            detail = "all 6 regime ceilings met" if passed_r else ("ceiling violations: " + ", ".join(violations))
            record(rname, fam, passed_r, detail, metrics=avg)

        proc.stdin.close()
        if proc.wait() != 0:
            record("worker_exit", "F1_integrity_and_antibypass", False, "stream worker failed")
    suite_elapsed = time.perf_counter() - t_suite_start

    # =========================================================================
    # F8: Pooled SLA Ceilings & Resource Budget
    # =========================================================================
    if all_regimes_valid and len(regime_scores) == len(specs):
        pooled = {k: float(np.mean([a[k] for _, a in regime_scores])) for k in CEILINGS_POOLED}
        for k, ceil_val in CEILINGS_POOLED.items():
            val = pooled[k]
            headroom_pct = 100.0 * (1.0 - val / ceil_val)
            record(
                f"pooled_{k}",
                "F8_pooled_sla_and_resource_budget",
                val <= ceil_val,
                f"value={val:.6f}, ceiling={ceil_val}, headroom={headroom_pct:.2f}%",
                metrics={"value": val, "ceiling": ceil_val, "headroom_pct": headroom_pct},
            )
    else:
        for k, ceil_val in CEILINGS_POOLED.items():
            record(
                f"pooled_{k}",
                "F8_pooled_sla_and_resource_budget",
                False,
                "Incomplete regime evaluation",
                metrics={"ceiling": ceil_val},
            )

    peak_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                       + resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    record(
        "resource_memory_budget",
        "F8_pooled_sla_and_resource_budget",
        peak_rss_kib <= MAX_RSS_KIB,
        f"peak_rss_mib={peak_rss_kib / 1024.0:.1f} MiB <= 3072.0 MiB, suite_sec={suite_elapsed:.2f}s",
        metrics={"peak_rss_kib": peak_rss_kib, "suite_elapsed_sec": suite_elapsed},
    )

    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="/workspace")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-reward", required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    cases = run_all_checks(args.workspace)
    total_elapsed = time.perf_counter() - t0

    families = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    report = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "elapsed_sec": round(total_elapsed, 3),
        "families": families,
        "cases": cases,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(args.out_reward, "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(f"Verifier complete: {passed}/{total} passed, reward={reward:.1f} ({total_elapsed:.2f}s)")
    if failed > 0:
        for c in cases:
            if not c["passed"]:
                print(f"  FAIL [{c['family']}] {c['name']}: {c['detail']}")


if __name__ == "__main__":
    main()
