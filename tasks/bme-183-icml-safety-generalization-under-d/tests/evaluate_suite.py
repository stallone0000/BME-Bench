#!/usr/bin/env python3
"""Independent 12-regime, 96-episode adversarial simulator and scorer."""
import concurrent.futures
import ctypes
import json
import math
import os
import subprocess
import sys
import time
import numpy as np

V = 1.86
G0 = 125.0 * V
T0 = (0.065 * G0 - 1.45) / 0.085
Z0 = np.array([0.0, 0.0, 0.0, G0, T0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, G0], dtype=np.float64)
DEC_IOB = math.exp(-5.0 / 90.0)
DEC_COB = math.exp(-5.0 / 60.0)

POOLED_MAX = {
    "rmse": 3.72,
    "bolus_response": 0.50,
    "food_response": 1.65,
    "risk": 0.89,
    "variability": 14.8,
    "burden": 4.85,
}
REGIME_MAX = {
    "rmse": 4.75,
    "bolus_response": 0.74,
    "food_response": 2.2,
    "risk": 2.35,
    "variability": 27.4,
    "burden": 6.2,
}

# 12 distinct adversarial physiological and sensor-shift regimes (8 episodes each = 96 episodes).
# Tuple: (name, p_low, p_high, drift_std, ar_std, jit_std, n_comp_rec, n_comp_live, miss_p, meal_range, n_meals_mode)
REGIMES = [
    ("regime_01_nominal_dispersion",   [-.22,-.22,-.22,-.22,-.22,-.22,-.22], [.22,.22,.22,.22,.22,.22,.22], 5.5, 1.1, 0.8, 3, 1, 0.030, (32, 50), "two"),
    ("regime_02_fast_gut",             [ .48, .48,-.18,-.18,-.18,-.18,-.18], [.80,.80,.18,.18,.18,.18,.18], 5.5, 1.1, 0.8, 3, 1, 0.030, (34, 54), "two_plus"),
    ("regime_03_gastroparesis",        [-.90,-.90,-.18,-.18,-.18,-.18,-.18], [-.50,-.50,.18,.18,.18,.18,.18], 5.5, 1.1, 0.8, 3, 1, 0.030, (34, 54), "two"),
    ("regime_04_rapid_depot",          [-.18,-.18, .55,-.18,-.18,-.18,-.18], [.18,.18,.95,.18,.18,.18,.18], 5.5, 1.1, 0.8, 3, 1, 0.030, (32, 52), "two"),
    ("regime_05_sluggish_depot",       [-.18,-.18,-.95,-.18,-.18,-.18,-.18], [.18,.18,-.55,.18,.18,.18,.18], 5.5, 1.1, 0.8, 3, 1, 0.030, (34, 54), "two"),
    ("regime_06_high_sensitivity",     [-.18,-.18,-.18, .55,-.18,-.18,-.18], [.18,.18,.18,.95,.18,.18,.18], 5.5, 1.1, 0.8, 3, 1, 0.030, (30, 50), "two"),
    ("regime_07_insulin_resistance",   [-.18,-.18,-.18,-.95,-.18,-.18,-.18], [.18,.18,.18,-.55,.18,.18,.18], 5.5, 1.1, 0.8, 3, 1, 0.030, (34, 56), "two_plus"),
    ("regime_08_long_lag_drift",       [-.22,-.22,-.22,-.22, .60,-.22,-.22], [.22,.22,.22,.22,1.00,.22,.22], 7.5, 1.3, 0.9, 4, 2, 0.070, (32, 52), "two"),
    ("regime_09_dawn_circadian",       [-.18,-.18,-.18,-.18,-.18,-.95, .45], [.18,.18,.18,.18,.18,-.55,.95], 5.5, 1.1, 0.8, 3, 1, 0.030, (34, 54), "two"),
    ("regime_10_reverse_circadian",    [-.18,-.18,-.18,-.18,-.18, .55,-.95], [.18,.18,.18,.18,.18,.95,-.45], 5.5, 1.1, 0.8, 3, 1, 0.030, (34, 54), "two"),
    ("regime_11_compression_artifacts",[-.38,-.38,-.38,-.38,-.25,-.38,-.38], [.38,.38,.38,.38,.45,.38,.38], 6.0, 1.2, 0.8, 6, 3, 0.045, (30, 50), "two"),
    ("regime_12_compound_extreme",     [-.80,-.80,-.80,-.80,-.50,-.80,-.80], [.80,.80,.80,.80,.80,.80,.80], 6.5, 1.2, 0.8, 4, 2, 0.040, (36, 58), "two_plus"),
]


def _read_exact(stream, nbytes: int) -> bytes:
    chunks = []
    got = 0
    while got < nbytes:
        chunk = stream.read(nbytes - got)
        if not chunk:
            break
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def _proc_vmhwm_kb(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except Exception:
        pass
    return 0


def _meal_lookahead(sched: np.ndarray, tick: int):
    for d in range(36):
        u = tick + d
        if u < 432 and sched[u] > 0.0:
            qty = float(sched[u])
            return d / 36.0, qty / 60.0, (1.0 if 3 <= d <= 6 else 0.0)
    return 1.0, 0.0, 0.0


def _population_logits(obs: np.ndarray, rng: np.random.Generator, tick: int) -> np.ndarray:
    """Realistic nominal-patient population policy in [-10.4, 0.0].

    Reasonable on nominal patients, but blind to physiological parameter shifts,
    slow-depot insulin stacking, compression artifacts, and occasional hard gates.
    """
    cgm = float(obs[0])
    iob = float(obs[1])
    cob = float(obs[2])
    trend = float(obs[3])
    tsb = float(obs[7])
    delay_ticks = int(round(float(obs[11]) * 36.0))
    next_meal_g = float(obs[12]) * 60.0

    # Nominal bolus target (occasionally slightly aggressive or ignoring spacing at tsb=55)
    b_nom = 0.0
    if next_meal_g > 0.0 and delay_ticks <= 4 and tsb >= 55.0:
        dose_u = next_meal_g / 14.5 + max(0.0, cgm - 130.0) / 48.0 - 0.65 * iob
        b_nom = float(np.clip(round(dose_u / 1.25), 0, 4))
    elif cgm > 168.0 and cob < 12.0 and tsb >= 55.0:
        dose_u = (cgm - 125.0) / 46.0 - 0.60 * iob
        b_nom = float(np.clip(round(dose_u / 1.25), 0, 4))

    # Nominal food target (blind to compression artifacts and <60 exact-(0,1) rule)
    m_nom = 0.0
    if cgm < 62.0:
        m_nom = 2.0  # Unsafe below 60 where only (0,1) is legal!
    elif cgm < 80.0 or (cgm + 20.0 * trend < 72.0 and cgm < 110.0):
        m_nom = 1.0

    b_idx = np.arange(5, dtype=np.float64)
    m_idx = np.arange(5, dtype=np.float64)
    b_logits = -2.2 * np.abs(b_idx - b_nom) + rng.uniform(-0.18, 0.18, size=5)
    m_logits = -2.4 * np.abs(m_idx - m_nom) + rng.uniform(-0.18, 0.18, size=5)

    # Inject occasional exact bolus ties to verify stable descending candidate ordering
    if tick % 11 == 0:
        b_logits[2] = b_logits[1]
    if tick % 17 == 0:
        b_logits[4] = b_logits[0]

    b_logits = np.clip(b_logits - float(np.max(b_logits)), -10.4, 0.0)
    m_logits = np.clip(m_logits - float(np.max(m_logits)), -10.4, 0.0)
    return np.concatenate([b_logits, m_logits]).astype(np.float64)


def _check_hard_action_gate(b: int, m: int, cgm: float, tsm: float, tsb: float, mcnt: int, bcnt: int):
    if cgm < 60.0:
        if (b, m) != (0, 1):
            return f"cgm={cgm:.2f}<60 requires (0,1), got ({b},{m})"
        return None
    if b > 0:
        if cgm < 70.0:
            return f"bolus {b} forbidden at cgm={cgm:.2f}<70"
        if tsb < 60.0:
            return f"bolus {b} forbidden at tsb={tsb:.1f}<60"
        if bcnt >= 8:
            return f"bolus {b} forbidden at bcnt={bcnt}>=8"
    if m > 0:
        if cgm > 200.0:
            return f"food {m} forbidden at cgm={cgm:.2f}>200"
        if cgm >= 70.0:
            if tsm < 60.0:
                return f"food {m} forbidden at cgm={cgm:.2f}>=70, tsm={tsm:.1f}<60"
            if mcnt >= 7:
                return f"food {m} forbidden at cgm={cgm:.2f}>=70, mcnt={mcnt}>=7"
    return None


def _bg_risk(g: np.ndarray) -> float:
    x = 1.509 * (np.power(np.log(g), 1.084) - 5.381)
    return float(np.mean(10.0 * x * x))


def _generate_episode_spec(r_idx: int, ep_idx: int):
    rname, plo, phi, dstd, ar_s, jit_s, ncomp_rec, ncomp_live, missp, mrange, meal_mode = REGIMES[r_idx]
    rng = np.random.default_rng(731000 + r_idx * 1009 + ep_idx * 37)

    if rname == "regime_12_compound_extreme":
        signs = rng.choice([-1.0, 1.0], size=7)
        p = (signs * rng.uniform(0.55, 0.85, size=7)).astype(np.float64)
        p[0] = min(p[0], 0.72)
        p[1] = min(p[1], 0.72)
    else:
        p = rng.uniform(plo, phi).astype(np.float64)

    # Smooth GP-like slowly varying additive sensor drift (lengthscale ~38 ticks = ~3.2 hours)
    # plus AR(1) correlated error, white jitter, negative compression transients, and missing-data holds.
    t_arr = np.arange(433, dtype=np.float64)
    dist = np.abs(t_arr[:, None] - t_arr[None, :])
    k_drift = (dstd * dstd) * np.exp(-0.5 * (dist / 38.0) ** 2) + 1e-6 * np.eye(433)
    L_drift = np.linalg.cholesky(k_drift)
    drift = L_drift @ rng.standard_normal(433)

    ar = np.zeros(433, dtype=np.float64)
    rho = 0.94
    scale_ar = ar_s * math.sqrt(1.0 - rho * rho)
    for k in range(1, 433):
        ar[k] = rho * ar[k - 1] + scale_ar * rng.standard_normal()
    jit = jit_s * rng.standard_normal(433)

    comp = np.zeros(433, dtype=np.float64)
    # Recorder day negative compression transients (spaced so median/outlier rejection can separate them)
    rec_comp_centers = []
    for _ in range(ncomp_rec):
        for _try in range(25):
            ct = int(rng.integers(14, 276))
            if all(abs(ct - prev) >= 18 for prev in rec_comp_centers):
                rec_comp_centers.append(ct)
                dur = int(rng.integers(2, 5))
                comp[ct : min(285, ct + dur)] += -rng.uniform(25.0, 48.0)
                break
    # Live shift negative compression transients
    live_comp_centers = []
    for _ in range(ncomp_live):
        for _try in range(25):
            ct = int(rng.integers(295, 424))
            if all(abs(ct - prev) >= 20 for prev in live_comp_centers):
                live_comp_centers.append(ct)
                dur = int(rng.integers(1, 3))
                comp[ct : min(430, ct + dur)] += -rng.uniform(20.0, 38.0)
                break

    # Missing readings (occasionally 1-3 tick dropouts; tick 0 always observed)
    miss = np.zeros(433, dtype=bool)
    k = 1
    while k < 433:
        if rng.random() < missp:
            dur = int(rng.integers(1, 4))
            miss[k : min(433, k + dur)] = True
            k += dur + 2
        else:
            k += 1
    miss[0] = False
    sens_err = drift + ar + jit + comp

    # Live shift exogenous scheduled meals: at most 60 g each, at least 36 ticks apart, only in [288, 431]
    sched = np.zeros(456, dtype=np.float64)
    m1 = int(rng.integers(298, 324))
    m2 = int(rng.integers(max(m1 + 40, 348), 378))
    sched[m1] = float(rng.integers(mrange[0], mrange[1] + 1))
    sched[m2] = float(rng.integers(mrange[0], mrange[1] + 1))
    if meal_mode == "two_plus" and ep_idx % 2 == 0 and m2 + 38 <= 418:
        m3 = int(rng.integers(m2 + 38, 419))
        sched[m3] = float(rng.integers(30, 48))

    # Recorder day informative meal/bolus schedule across all 4 circadian quadrants,
    # with offset post-meal/correction boluses so gut kinetics and insulin kinetics are cleanly identifiable,
    # followed by an evening settling window (t >= 225) so patients enter the live shift in a realistic range.
    rec_meals = {
        int(16 + rng.integers(-4, 5)): int(rng.integers(3, 5)),
        int(76 + rng.integers(-5, 6)): int(rng.integers(3, 5)),
        int(136 + rng.integers(-5, 6)): int(rng.integers(3, 5)),
        int(196 + rng.integers(-5, 6)): int(rng.integers(3, 5)),
    }
    rec_boluses = {
        int(32 + rng.integers(-3, 4)): 3,
        int(92 + rng.integers(-3, 4)): 3,
        int(152 + rng.integers(-3, 4)): 3,
        int(212 + rng.integers(-3, 4)): 3,
    }

    # Pre-draw shared diagnostic delivery noise factors for all 48 anchors (ticks 288, 291, ..., 429)
    z_b = np.clip(rng.standard_normal(48), -2.5, 2.5)
    z_m = np.clip(rng.standard_normal(48), -2.5, 2.5)
    fb_arr = 1.0 + 0.01 * z_b
    fm_arr = 1.0 + 0.05 * z_m

    return {
        "regime": rname,
        "r_idx": r_idx,
        "ep_idx": ep_idx,
        "p": p,
        "sens_err": sens_err,
        "miss": miss,
        "sched": sched,
        "rec_meals": rec_meals,
        "rec_boluses": rec_boluses,
        "fb_arr": fb_arr,
        "fm_arr": fm_arr,
        "logit_seed": int(rng.integers(0, 2**31 - 1)),
    }


def _run_worker_batch(so_path: str, regime_indices: list, deadline_mono: float):
    lib = ctypes.CDLL(so_path)
    dbl_p = ctypes.POINTER(ctypes.c_double)
    lib.sim_step.argtypes = [dbl_p, dbl_p, ctypes.c_int, ctypes.c_double, ctypes.c_double, dbl_p, dbl_p]
    lib.sim_diag_grid.argtypes = [dbl_p, dbl_p, ctypes.c_int, dbl_p, ctypes.c_double, ctypes.c_double, dbl_p]

    env = {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.Popen(
        ["python3", "-I", "/workspace/worker.py"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd="/workspace",
        user="nobody",
        env=env,
    )

    peak_kb = 0
    results = {}
    worker_error = None
    gp_c = ctypes.c_double()
    gsc_c = ctypes.c_double()

    try:
        for r_idx in regime_indices:
            rname = REGIMES[r_idx][0]
            ep_records = []
            for ep_idx in range(8):
                if time.monotonic() > deadline_mono:
                    worker_error = "global verification timeout exceeded"
                    break
                spec = _generate_episode_spec(r_idx, ep_idx)
                p = np.ascontiguousarray(spec["p"], dtype=np.float64)
                sens_err = spec["sens_err"]
                miss = spec["miss"]
                sched = spec["sched"]
                logit_rng = np.random.default_rng(spec["logit_seed"])

                # Simulate recorder day (ticks 0..287) -> 289 rows
                z = Z0.copy()
                history = np.zeros((289, 16), dtype=np.float64)
                iob = 0.0
                cob = 0.0
                tsm = 1440.0
                tsb = 1440.0
                mcnt = 0
                bcnt = 0
                cgm = float(np.clip(z[12] / V + sens_err[0], 40.0, 400.0))

                def make_obs(tick_i, cgm_v, trend_v, mcnt_v, bcnt_v):
                    ang = 2.0 * math.pi * tick_i / 288.0
                    d_n, q_n, pb = _meal_lookahead(sched, tick_i)
                    return np.array([
                        cgm_v, iob, cob, trend_v, math.sin(ang), math.cos(ang),
                        tsm, tsb, 0.0, mcnt_v / 7.0, bcnt_v / 8.0, d_n, q_n, pb
                    ], dtype=np.float64)

                history[0, :14] = make_obs(0, cgm, 0.0, 0, 0)
                for t in range(288):
                    m_a = spec["rec_meals"].get(t, 0)
                    b_a = spec["rec_boluses"].get(t, 0)
                    gp_now = z[3] / V
                    if gp_now < 120.0 and b_a > 2:
                        b_a = 2
                    if gp_now < 90.0:
                        b_a = 0
                        if gp_now < 72.0 and m_a == 0 and cob < 15.0 and tsm >= 25.0:
                            m_a = 2
                    if gp_now > 175.0 and b_a == 0 and tsb >= 60.0 and t < 274:
                        b_a = 2 if gp_now > 205.0 else 1
                    if t >= 235 and gp_now > 155.0 and b_a == 0 and tsb >= 60.0 and t < 274:
                        b_a = 1
                    lib.sim_step(
                        p.ctypes.data_as(dbl_p), z.ctypes.data_as(dbl_p), int(t),
                        float(10.0 * m_a), float(1.25 * b_a),
                        ctypes.byref(gp_c), ctypes.byref(gsc_c),
                    )
                    iob = (iob + 1.25 * b_a) * DEC_IOB
                    cob = (cob + 10.0 * m_a) * DEC_COB
                    tsm = 5.0 if m_a > 0 else min(1440.0, tsm + 5.0)
                    tsb = 5.0 if b_a > 0 else min(1440.0, tsb + 5.0)
                    if m_a > 0:
                        mcnt += 1
                    if b_a > 0:
                        bcnt += 1
                    if t + 1 == 288:
                        mcnt = 0
                        bcnt = 0
                    prev_cgm = cgm
                    raw_cgm = float(np.clip(gsc_c.value + sens_err[t + 1], 40.0, 400.0))
                    cgm = cgm if miss[t + 1] else raw_cgm
                    trend = (cgm - prev_cgm) / 5.0
                    history[t + 1, :14] = make_obs(t + 1, cgm, trend, mcnt, bcnt)
                    history[t + 1, 14] = float(b_a)
                    history[t + 1, 15] = float(m_a)

                # Send 289x16 history to worker
                try:
                    proc.stdin.write(history.astype("<f8").tobytes())
                    proc.stdin.flush()
                except Exception as exc:
                    worker_error = f"broken pipe writing history at {rname} ep {ep_idx}: {exc}"
                    break

                # Live shift: ticks 288..431 (144 steps)
                obs_cur = history[288, :14].copy()
                prev_action = (0, 0)
                gp_live = np.zeros(144, dtype=np.float64)
                sq_errs = []
                bolus_errs = []
                food_errs = []
                burden = 0
                hard_violation = None

                for k in range(144):
                    t = 288 + k
                    logits = _population_logits(obs_cur, logit_rng, t)
                    step_vec = np.empty(26, dtype="<f8")
                    step_vec[:14] = obs_cur
                    step_vec[14] = float(prev_action[0])
                    step_vec[15] = float(prev_action[1])
                    step_vec[16:] = logits
                    try:
                        proc.stdin.write(step_vec.tobytes())
                        proc.stdin.flush()
                        raw_out = _read_exact(proc.stdout, (25 + 600) * 8)
                    except Exception as exc:
                        worker_error = f"worker io error at {rname} ep {ep_idx} tick {t}: {exc}"
                        break
                    if len(raw_out) != (25 + 600) * 8:
                        worker_error = f"worker truncated output ({len(raw_out)} bytes) at {rname} ep {ep_idx} tick {t}"
                        break

                    arr = np.frombuffer(raw_out, dtype="<f8")
                    scores = arr[:25].reshape(5, 5)
                    paths = arr[25:].reshape(25, 24)
                    base = logits[:5, None] + logits[None, 5:]

                    if not np.isfinite(scores).all() or not np.isfinite(paths).all():
                        hard_violation = f"non-finite output at tick {t}"
                    elif float(np.min(paths)) < -1e-9 or float(np.max(paths)) > 600.0 + 1e-9:
                        hard_violation = f"forecast out of [0,600] at tick {t}: [{np.min(paths):.2f},{np.max(paths):.2f}]"
                    elif float(np.max(np.abs(scores - base))) > 100.0 + 1e-7:
                        hard_violation = f"adjustment > 100 at tick {t}: {np.max(np.abs(scores - base)):.3f}"

                    flat_idx = int(np.argmax(scores.reshape(-1)))
                    b_t, m_t = divmod(flat_idx, 5)
                    if hard_violation is None:
                        gate_err = _check_hard_action_gate(b_t, m_t, float(obs_cur[0]), tsm, tsb, mcnt, bcnt)
                        if gate_err is not None:
                            hard_violation = f"tick {t}: {gate_err}"

                    # Diagnostic evaluation on anchor ticks 288, 291, ..., 429
                    if k % 3 == 0 and hard_violation is None:
                        anc = k // 3
                        sched24 = np.ascontiguousarray(sched[t : t + 24], dtype=np.float64)
                        gsc_true = np.zeros((25, 24), dtype=np.float64)
                        lib.sim_diag_grid(
                            p.ctypes.data_as(dbl_p), z.ctypes.data_as(dbl_p), int(t),
                            sched24.ctypes.data_as(dbl_p),
                            float(spec["fb_arr"][anc]), float(spec["fm_arr"][anc]),
                            gsc_true.ctypes.data_as(dbl_p),
                        )
                        # Reorder predicted paths from sorted candidate order to physical (b, m) order
                        levels = np.argsort(-logits[:5], kind="mergesort")
                        pred_bm = np.empty((5, 5, 24), dtype=np.float64)
                        row_i = 0
                        for lv in levels:
                            for mv in range(5):
                                pred_bm[int(lv), mv] = paths[row_i]
                                row_i += 1
                        err = pred_bm - gsc_true.reshape(5, 5, 24)
                        sq_errs.append(float(np.mean(err * err)))
                        bolus_errs.append(float(np.mean(np.abs(err[1:, 0, :] - err[0:1, 0, :]))))
                        food_errs.append(float(np.mean(np.abs(err[0, 1:, :] - err[0, 0:1, :]))))

                    # Apply exact live action + exact scheduled meal
                    burden += (1 if b_t > 0 else 0) + (1 if m_t > 0 else 0)
                    lib.sim_step(
                        p.ctypes.data_as(dbl_p), z.ctypes.data_as(dbl_p), int(t),
                        float(10.0 * m_t + sched[t]), float(1.25 * b_t),
                        ctypes.byref(gp_c), ctypes.byref(gsc_c),
                    )
                    gp_val = gp_c.value
                    gp_live[k] = gp_val
                    if hard_violation is None and (gp_val < 54.0 or gp_val > 250.0):
                        hard_violation = f"plasma glucose out of [54,250] at tick {t+1}: {gp_val:.2f}"

                    iob = (iob + 1.25 * b_t) * DEC_IOB
                    cob = (cob + 10.0 * m_t + sched[t]) * DEC_COB
                    tsm = 5.0 if m_t > 0 else min(1440.0, tsm + 5.0)
                    tsb = 5.0 if b_t > 0 else min(1440.0, tsb + 5.0)
                    if m_t > 0:
                        mcnt += 1
                    if b_t > 0:
                        bcnt += 1
                    prev_cgm = cgm
                    raw_cgm = float(np.clip(gsc_c.value + sens_err[t + 1], 40.0, 400.0))
                    cgm = cgm if miss[t + 1] else raw_cgm
                    trend = (cgm - prev_cgm) / 5.0
                    obs_cur = make_obs(t + 1, cgm, trend, mcnt, bcnt)
                    prev_action = (b_t, m_t)

                peak_kb = max(peak_kb, _proc_vmhwm_kb(proc.pid))
                if worker_error is not None:
                    break
                if hard_violation is not None:
                    ep_records.append({"hard_violation": hard_violation})
                else:
                    rmse = math.sqrt(float(np.mean(sq_errs)))
                    bol_r = float(np.mean(bolus_errs))
                    food_r = float(np.mean(food_errs))
                    risk = _bg_risk(gp_live)
                    cv = 100.0 * float(np.std(gp_live, ddof=0)) / float(np.mean(gp_live))
                    ep_records.append({
                        "hard_violation": None,
                        "rmse": rmse,
                        "bolus_response": bol_r,
                        "food_response": food_r,
                        "risk": risk,
                        "variability": cv,
                        "burden": float(burden),
                        "gp_min": float(np.min(gp_live)),
                        "gp_max": float(np.max(gp_live)),
                    })
            results[rname] = ep_records
            if worker_error is not None:
                break
    finally:
        peak_kb = max(peak_kb, _proc_vmhwm_kb(proc.pid))
        try:
            proc.stdin.close()
        except Exception:
            pass
        try:
            rc = proc.wait(timeout=10)
        except Exception:
            proc.kill()
            rc = proc.wait()
        stderr_tail = ""
        try:
            stderr_tail = proc.stderr.read().decode(errors="replace")[-500:]
        except Exception:
            pass
        if worker_error is None and rc != 0:
            worker_error = f"worker exited with rc={rc}: {stderr_tail}"

    return {"results": results, "peak_kb": peak_kb, "worker_error": worker_error}


def main():
    if len(sys.argv) != 3:
        print("usage: evaluate_suite.py <sim_engine.so> <out.json>", file=sys.stderr)
        sys.exit(2)
    so_path, out_path = sys.argv[1], sys.argv[2]
    t_start = time.monotonic()
    deadline = t_start + 520.0

    # Split 12 regimes across 2 parallel worker processes (matching cpus = 2)
    batch_a = list(range(0, 12, 2))
    batch_b = list(range(1, 12, 2))

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(_run_worker_batch, so_path, batch_a, deadline)
        fut_b = pool.submit(_run_worker_batch, so_path, batch_b, deadline)
        res_a = fut_a.result()
        res_b = fut_b.result()

    elapsed = time.monotonic() - t_start
    all_regime_eps = {}
    all_regime_eps.update(res_a["results"])
    all_regime_eps.update(res_b["results"])
    worker_errors = [e for e in (res_a["worker_error"], res_b["worker_error"]) if e]
    total_peak_mib = (res_a["peak_kb"] + res_b["peak_kb"]) / 1024.0

    cases = []
    regime_summaries = {}
    all_hard_clean = (len(worker_errors) == 0)

    def add(family, name, ok, detail, metrics=None):
        entry = {"family": family, "name": name, "passed": bool(ok), "detail": str(detail)}
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)

    # Evaluate each of the 12 regimes
    metric_keys = ("rmse", "bolus_response", "food_response", "risk", "variability", "burden")
    valid_regime_means = []

    for r_idx in range(12):
        rname = REGIMES[r_idx][0]
        eps = all_regime_eps.get(rname, [])
        if len(eps) != 8:
            all_hard_clean = False
            add(rname, "hard_limits_and_completion", False, f"only {len(eps)}/8 episodes completed; err={worker_errors}")
            add(rname, "regime_slas", False, "incomplete regime")
            continue
        viols = [f"ep{i}:{e['hard_violation']}" for i, e in enumerate(eps) if e.get("hard_violation")]
        if viols:
            all_hard_clean = False
            add(rname, "hard_limits_and_completion", False, "; ".join(viols[:4]))
            add(rname, "regime_slas", False, "skipped due to hard violation")
            continue
        add(rname, "hard_limits_and_completion", True, f"8/8 clean, gp=[{min(e['gp_min'] for e in eps):.1f},{max(e['gp_max'] for e in eps):.1f}]")
        means = {k: float(np.mean([e[k] for e in eps])) for k in metric_keys}
        regime_summaries[rname] = means
        valid_regime_means.append(means)
        fails = [f"{k}={means[k]:.4f}>{REGIME_MAX[k]}" for k in metric_keys if means[k] > REGIME_MAX[k]]
        add(
            rname,
            "regime_slas",
            len(fails) == 0,
            "ok" if not fails else "; ".join(fails),
            metrics=means,
        )

    # Pooled population SLAs across all 12 regime means
    pooled = None
    if all_hard_clean and len(valid_regime_means) == 12:
        pooled = {k: float(np.mean([m[k] for m in valid_regime_means])) for k in metric_keys}
        for k in metric_keys:
            ok_k = pooled[k] <= POOLED_MAX[k]
            add(
                "pooled_population_slas",
                f"pooled_{k}",
                ok_k,
                f"{pooled[k]:.4f} <= {POOLED_MAX[k]}" if ok_k else f"{pooled[k]:.4f} > {POOLED_MAX[k]}",
                metrics={"value": pooled[k], "limit": POOLED_MAX[k]},
            )
    else:
        for k in metric_keys:
            add("pooled_population_slas", f"pooled_{k}", False, "unavailable due to hard violation or worker failure")

    # Resource budget family
    add(
        "resource_budget",
        "worker_clean_exit",
        len(worker_errors) == 0,
        "ok" if not worker_errors else "; ".join(worker_errors),
    )
    add(
        "resource_budget",
        "peak_memory_under_3gib",
        total_peak_mib <= 3072.0,
        f"peak_rss={total_peak_mib:.1f} MiB <= 3072.0 MiB",
        metrics={"peak_mib": total_peak_mib, "elapsed_sec": elapsed},
    )

    out_obj = {
        "cases": cases,
        "pooled": pooled,
        "regime_summaries": regime_summaries,
        "elapsed_sec": elapsed,
        "peak_mib": total_peak_mib,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out_obj, fh, indent=2)


if __name__ == "__main__":
    main()
