"""Calibration sweep for Round 2 generator.py using independent blind Bayesian reference
+ strong_competent baseline + archived r1_winner (strictly blind to solution/)."""
import ast
import os
import sys
import time
import numpy as np

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/tests")
sys.path.insert(0, "/bcontrols")

from geometry import CEILINGS, STANDARD_1020, NODE_PARENT, CH_ANCESTORS, ZONE_IDS, CH_LANE, B_VALS, A_VALS, scale_contribs, score_recording, validate_physical
from generator import REGIMES, random_orthogonal, make_bank
from model.norm_ms_quantizer import NormMSVectorQuantizer
from r2_blind_ref import BLIND_REF_R2_TAIL

def _extract_const(path, name):
    tree = ast.parse(open(path, "r", encoding="utf-8").read())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == name:
                    return ast.literal_eval(node.value)
    raise KeyError(name)

STRONG_COMPETENT_TAIL = _extract_const("/bcontrols/run_r2_controls.py", "STRONG_COMPETENT_TAIL")

def make_solver_cls(tail_code, cls_name):
    ns = {"NormMSVectorQuantizer": NormMSVectorQuantizer}
    from model.standard_1020_chorder import standard_1020, ms_ch_dict, ch_nums
    ns.update(standard_1020=standard_1020, ms_ch_dict=ms_ch_dict, ch_nums=ch_nums)
    src = f"class {cls_name}(NormMSVectorQuantizer):\n" + tail_code
    exec(src, ns)
    return ns[cls_name]

BlindRefCls = make_solver_cls(BLIND_REF_R2_TAIL, "BlindRefR2")
StrongCompCls = make_solver_cls(STRONG_COMPETENT_TAIL, "StrongCompR2")


def generate_rec_cfg(seed, regime, cfg, T=24):
    rng = np.random.default_rng(seed)
    start = int(rng.integers(3, 9))
    stop = int(rng.integers(15, 22))

    reg_cfg = cfg["regimes"][regime]
    h = float(rng.uniform(*reg_cfg["h"]))
    s = float(rng.uniform(*reg_cfg["s"]))
    p = float(rng.uniform(*reg_cfg["p"]))
    r = float(rng.uniform(*reg_cfg["r"]))
    oob_low_len = int(rng.integers(*reg_cfg["oob_low_len"]))
    drop_ch_prob = reg_cfg["drop_ch_prob"]
    zone_drop_n = reg_cfg["zone_drop_n"]
    burst_n = reg_cfg["burst_n"]
    sig_mult = reg_cfg["sig_mult"]

    Q = random_orthogonal(rng, 6)
    B5 = Q[:5, :] - cfg.get("book_center", 0.08) * Q[:5, :].mean(axis=0, keepdims=True)
    B5 /= np.linalg.norm(B5, axis=1, keepdims=True)
    tok_scales = np.array(cfg["tok_scales"], dtype=np.float64)
    rng.shuffle(tok_scales)
    band_w = np.array(cfg["band_w"], dtype=np.float64)
    book = (B5 * band_w[None, :]) * (cfg["book_scale"] * tok_scales[:, None])

    kernels = np.empty((5, 6, 6), dtype=np.float64)
    for sc in range(5):
        R_sc = random_orthogonal(rng, 6)
        dscale = rng.uniform(0.95, 1.05, size=6) * cfg["scale_mults"][sc]
        M_sc = R_sc * dscale[:, None]
        kernels[sc] = 2.0 * M_sc - np.eye(6)
    v = scale_contribs(book, kernels)

    zone_outages = [set() for _ in range(T)]
    burst_ts = set()
    if T >= 6 and burst_n > 0:
        burst_ts = set(rng.choice(np.arange(2, T - 1), size=min(burst_n, T - 3), replace=False).tolist())
    avail_ts = [t for t in range(1, T) if t not in burst_ts]
    if zone_drop_n > 0 and len(avail_ts) >= zone_drop_n:
        z_ts = rng.choice(avail_ts, size=zone_drop_n, replace=False)
        for idx_z, t in enumerate(z_ts):
            zone_outages[int(t)].add(idx_z % 3)

    prev_root = 0
    prev_zone = np.zeros(3, dtype=np.int64)
    prev_u = 0
    g = rng.normal(size=(90, 3))
    lane_b = np.zeros(30, dtype=np.int64)
    lane_a = np.ones(30, dtype=np.float64)

    frames, truths = [], []
    base_global_stay = float(rng.uniform(*cfg["global_stay"]))
    base_switch_stay = float(rng.uniform(*cfg["switch_stay"]))
    local_pref = np.array([rng.permutation(5) for _ in range(138)], dtype=np.int64)

    base_field = np.zeros((3, 90, 6), dtype=np.float64)
    for u_i in range(3):
        z_pat = rng.normal(scale=cfg["field_scale"], size=(3, 6))
        c_pat = rng.normal(scale=cfg["field_scale"] * 0.45, size=(90, 6))
        base_field[u_i] = z_pat[ZONE_IDS] + c_pat
    base_field[0] *= 0.25

    oob_low_start = max(2, start + int(rng.integers(-1, 3)))
    oob_low_stop = min(T, oob_low_start + oob_low_len)

    for t in range(T):
        in_dist = (start <= t < stop)
        stay_g = float(np.clip(base_global_stay + rng.uniform(-0.05, 0.05), 0.48, 0.86))
        global_p = np.full((5, 5), (1.0 - stay_g) / 4.0, dtype=np.float64)
        np.fill_diagonal(global_p, stay_g)
        global_p = np.maximum(global_p + rng.uniform(-0.01, 0.01, size=(5, 5)), 0.01)
        global_p /= global_p.sum(axis=-1, keepdims=True)

        zone_p = np.empty((3, 5, 5, 5), dtype=np.float64)
        for z in range(3):
            for rt in range(5):
                for pz in range(5):
                    w_z = np.full(5, 0.07, dtype=np.float64)
                    w_z[pz] += rng.uniform(0.28, 0.42)
                    w_z[(rt + z) % 5] += rng.uniform(0.18, 0.28)
                    w_z /= w_z.sum()
                    zone_p[z, rt, pz] = w_z

        local_p = np.empty((138, 5, 5), dtype=np.float64)
        for n_off in range(138):
            p_usual = float(rng.uniform(cfg["usual_lo"], cfg["usual_hi"]))
            for pt in range(5):
                u_tok = int(local_pref[n_off, pt])
                rem = rng.dirichlet(np.ones(4) * 2.0) * (1.0 - p_usual)
                row = np.empty(5, dtype=np.float64)
                j_r = 0
                for c in range(5):
                    if c == u_tok:
                        row[c] = p_usual
                    else:
                        row[c] = max(float(rem[j_r]), 1e-3)
                        j_r += 1
                row /= row.sum()
                local_p[n_off, pt] = row

        stay_sw = float(np.clip(base_switch_stay + rng.uniform(-0.05, 0.05), 0.50, 0.90))
        switch = np.full((3, 3), (1.0 - stay_sw) / 2.0, dtype=np.float64)
        np.fill_diagonal(switch, stay_sw)
        switch /= switch.sum(axis=-1, keepdims=True)

        toks = np.empty(142, dtype=np.int64)
        toks[0] = int(rng.choice(5, p=global_p[prev_root]))
        for z in range(3):
            toks[1 + z] = int(rng.choice(5, p=zone_p[z, toks[0], prev_zone[z]]))
        for n in range(4, 142):
            toks[n] = int(rng.choice(5, p=local_p[n - 4, toks[NODE_PARENT[n]]]))
        u = int(rng.choice(3, p=switch[prev_u]))

        C = np.zeros((90, 6), dtype=np.float64)
        for s_i in range(5):
            C += v[s_i, toks[CH_ANCESTORS[:, s_i]]]

        if t >= 1:
            h_eff = 1.6 * h if in_dist else h
            resets = rng.random(90) < h_eff
            g[resets] = rng.normal(size=(int(resets.sum()), 3))
            g[~resets] += rng.normal(scale=s, size=(int((~resets).sum()), 3))

        prev_ch_b = np.zeros(90, dtype=np.int64)
        prev_ch_a = np.ones(90, dtype=np.float64)
        for ch_i in range(90):
            if CH_LANE[ch_i] >= 0:
                prev_ch_b[ch_i] = lane_b[CH_LANE[ch_i]]
                prev_ch_a[ch_i] = lane_a[CH_LANE[ch_i]]

        redraw = np.ones(30, dtype=bool) if t == 0 else (rng.random(30) < ((r + 0.29) if in_dist else r))
        for l_i in np.where(redraw)[0]:
            lane_b[l_i] = int(rng.choice(B_VALS))
            lane_a[l_i] = float(rng.choice(A_VALS))

        ch_b = np.zeros(90, dtype=np.int64)
        ch_a = np.ones(90, dtype=np.float64)
        for ch_i in range(90):
            if CH_LANE[ch_i] >= 0:
                ch_b[ch_i] = lane_b[CH_LANE[ch_i]]
                ch_a[ch_i] = lane_a[CH_LANE[ch_i]]
        ba_changed = (ch_b != prev_ch_b) | (ch_a != prev_ch_a)

        bank = make_bank(rng)
        c_aux = rng.normal(size=(3, 6))
        c_aux /= np.maximum(np.linalg.norm(c_aux, axis=1, keepdims=True), 1e-6)
        c_aux *= rng.uniform(13.0, 23.0, size=(3, 1))
        aux_in = c_aux @ bank
        raw_bb = rng.normal(size=(3, 200))
        raw_bb -= ((raw_bb @ bank.T) / 100.0) @ bank
        if oob_low_start <= t < oob_low_stop:
            oob_rms = rng.uniform(0.005, 0.035, size=(3, 1))
        else:
            oob_rms = rng.uniform(5.5, 10.5, size=(3, 1))
        aux_out = raw_bb * (oob_rms / np.maximum(np.sqrt(np.mean(raw_bb ** 2, axis=1, keepdims=True)), 1e-6))
        aux = aux_in + aux_out

        field_full = base_field + rng.normal(scale=0.35, size=(3, 90, 6))
        sigma_full = rng.uniform(cfg["sigma_lo"] * sig_mult, cfg["sigma_hi"] * sig_mult, size=(90, 6))

        e_noise = rng.normal(scale=sigma_full)
        X = (C + field_full[u] + e_noise) @ bank + g @ aux
        X_shifted = np.empty_like(X)
        for ch_i in range(90):
            X_shifted[ch_i] = np.roll(X[ch_i], int(ch_b[ch_i])) if ch_b[ch_i] != 0 else X[ch_i]
        w = rng.normal(scale=1.5, size=(90, 200))
        imp_mask = rng.random((90, 200)) < p
        d = np.where(imp_mask, rng.normal(scale=95.0, size=(90, 200)), 0.0)
        eeg_full = ch_a[:, None] * X_shifted + w + d

        if t in burst_ts:
            present = np.zeros(90, dtype=bool)
        else:
            present = rng.random(90) >= drop_ch_prob
            for z_out in zone_outages[t]:
                present[ZONE_IDS == z_out] = False
            if not present.any():
                present[0] = True

        recv_idx = np.where(present)[0]
        rng.shuffle(recv_idx)
        names = [STANDARD_1020[i] for i in recv_idx]

        frames.append(dict(
            aux=np.ascontiguousarray(aux, dtype=np.float64),
            names=names,
            eeg=np.ascontiguousarray(eeg_full[recv_idx], dtype=np.float64),
            bank=np.ascontiguousarray(bank, dtype=np.float64),
            sigma=np.ascontiguousarray(sigma_full[recv_idx], dtype=np.float64),
            field=np.ascontiguousarray(field_full[:, recv_idx, :], dtype=np.float64),
            switch=np.ascontiguousarray(switch, dtype=np.float64),
            book=np.ascontiguousarray(book.copy(), dtype=np.float64),
            kernels=np.ascontiguousarray(kernels.copy(), dtype=np.float64),
            global_p=np.ascontiguousarray(global_p, dtype=np.float64),
            zone_p=np.ascontiguousarray(zone_p, dtype=np.float64),
            local_p=np.ascontiguousarray(local_p, dtype=np.float64),
        ))
        truths.append(dict(
            toks=toks,
            prev_root=prev_root,
            prev_zone=prev_zone.copy(),
            u=u,
            C=C,
            present=present,
            ba_changed=ba_changed,
        ))
        prev_root = int(toks[0])
        prev_zone = toks[1:4].copy()
        prev_u = u

    return frames, truths


def eval_cfg(label, cfg, n_recs=4, run_strong=False):
    print(f"\n=== Evaluating {label} (n_recs={n_recs}/regime) ===", flush=True)
    solvers = [("BlindRefR2", BlindRefCls)]
    if run_strong:
        solvers.append(("StrongComp", StrongCompCls))
    for solver_name, cls in solvers:
        t_s = time.monotonic()
        reg_m = {}
        for r_i, reg in enumerate(REGIMES):
            scs = []
            for k in range(n_recs):
                fr, tr = generate_rec_cfg(20260400 + r_i * 1000 + k, reg, cfg, T=24)
                m = cls()
                preds = [m(f) for f in fr]
                scs.append(score_recording(fr, tr, preds))
            reg_m[reg] = {k: float(np.mean([x[k] for x in scs])) for k in ("W", "L", "A", "I", "F")}
        pooled = {k: float(np.mean([reg_m[r][k] for r in REGIMES])) for k in ("W", "L", "A", "I", "F")}
        reg_m["Pooled"] = pooled
        dt = time.monotonic() - t_s
        print(f"  [{solver_name}] ({dt:.1f}s):", flush=True)
        min_hr = 999.0
        max_hr = -999.0
        n_fail = 0
        for row_name in ("Drift", "Reseating", "Impulses", "Combined", "Pooled"):
            parts = []
            for k in ("W", "L", "A", "I", "F"):
                v = reg_m[row_name][k]
                c = CEILINGS[row_name][k]
                hr = (1.0 - v / c) * 100.0
                min_hr = min(min_hr, hr)
                max_hr = max(max_hr, hr)
                if v > c:
                    n_fail += 1
                parts.append(f"{k}={v:.4f}({hr:+5.1f}%)")
            print(f"    {row_name:9s}: " + "  ".join(parts), flush=True)
        print(f"    -> min_hr={min_hr:+.1f}%, max_hr={max_hr:+.1f}%, failed_slas={n_fail}/25", flush=True)


# Base regime structure matching CONTRACT.md bounds
REGIMES_BAL = {
    "Drift":     dict(h=(0.030, 0.055), s=(0.058, 0.070), p=(0.050, 0.068), r=(0.18, 0.26), oob_low_len=(5, 8), drop_ch_prob=0.13, zone_drop_n=3, burst_n=1, sig_mult=0.98),
    "Reseating": dict(h=(0.095, 0.120), s=(0.030, 0.045), p=(0.050, 0.068), r=(0.30, 0.38), oob_low_len=(5, 8), drop_ch_prob=0.13, zone_drop_n=3, burst_n=1, sig_mult=1.00),
    "Impulses":  dict(h=(0.020, 0.040), s=(0.030, 0.042), p=(0.100, 0.120), r=(0.12, 0.18), oob_low_len=(4, 7), drop_ch_prob=0.14, zone_drop_n=4, burst_n=1, sig_mult=0.98),
    "Combined":  dict(h=(0.095, 0.120), s=(0.058, 0.070), p=(0.100, 0.120), r=(0.30, 0.38), oob_low_len=(5, 8), drop_ch_prob=0.16, zone_drop_n=5, burst_n=2, sig_mult=1.00),
}

# CAND4: smaller local v3/v4 to keep L comfortable (~20-26% hr) while v4/sig ~ 2.44 puts I, F at ~22-30% hr
CFG_CAND4 = dict(
    book_scale=12.2,
    book_center=0.12,
    tok_scales=[0.84, 0.92, 1.00, 1.08, 1.16],
    band_w=[1.20, 1.20, 1.0, 1.0, 0.80, 0.80],
    scale_mults=[1.18, 1.08, 0.50, 0.28, 0.24],
    field_scale=5.8,
    sigma_lo=1.05,
    sigma_hi=1.35,
    usual_lo=0.60,
    usual_hi=0.70,
    global_stay=(0.60, 0.74),
    switch_stay=(0.64, 0.80),
    regimes=REGIMES_BAL,
)

# CAND5: slightly tighter v4/sig ~ 2.34 & lower usual_lo/hi to pull I and F right into ~18-24% hr
CFG_CAND5 = dict(
    book_scale=12.3,
    book_center=0.12,
    tok_scales=[0.84, 0.92, 1.00, 1.08, 1.16],
    band_w=[1.20, 1.20, 1.0, 1.0, 0.80, 0.80],
    scale_mults=[1.18, 1.08, 0.48, 0.27, 0.23],
    field_scale=5.8,
    sigma_lo=1.05,
    sigma_hi=1.35,
    usual_lo=0.58,
    usual_hi=0.68,
    global_stay=(0.60, 0.74),
    switch_stay=(0.64, 0.80),
    regimes=REGIMES_BAL,
)

if __name__ == "__main__":
    eval_cfg("CAND4", CFG_CAND4, n_recs=5, run_strong=False)
    eval_cfg("CAND5", CFG_CAND5, n_recs=5, run_strong=False)
