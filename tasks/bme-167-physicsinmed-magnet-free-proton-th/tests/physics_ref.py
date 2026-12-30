"""Independent binary64 reference physics engine and replay evaluator for CONTRACT.md."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np

HU_TO_RSP_DEFAULT = np.array([
    [-2.80, 0.0026],
    [794.05, 0.7933],
    [800.42, 0.80000],
    [899.03, 0.94855],
    [1024.72, 1.02548],
    [1075.93, 1.07548],
    [1136.03, 1.08798],
    [1150.42, 1.09519],
    [1254.20, 1.1432],
    [1428.17, 1.2313],
    [1823.79, 1.4210],
    [2410.21, 1.7041],
], dtype=np.float64)

X_GRID = -40.0 + 2.0 * np.arange(41, dtype=np.float64)
SIMPSON_FRACS = (1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0)
HEAT_TAU_MS = 28000.0
INTENSITY_UNIT = 2000.0
BRAGG_PEAK_IDX = 194.0

TOL_POINT = 1e-9
TOL_BEAM = 2e-7
TOL_DOSE = 2e-6
TOL_REPORT = 1e-8
TOL_DETERMINISM = 1e-12

POOLED_LIMITS = {
    "target": 0.475,
    "motion": 0.083,
    "distal": 4.82,
    "interim": 0.387,
    "heat": 3.84,
}
REGIME_LIMITS = {
    "target": 0.494,
    "motion": 0.087,
    "distal": 5.02,
    "interim": 0.402,
    "heat": 3.97,
}
SAFETY_LIMITS = {
    "max_target": 13.3,
    "max_entrance": 9.2,
    "max_distal": 9.85,
    "min_d95": 7.65,
    "min_v95": 65.0,
}

ALLOWED_WEIGHTS = frozenset(q / 8.0 for q in range(21))


def load_beam_table(beam_dat_path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(Path(beam_dat_path), dtype=np.float64)
    return np.ascontiguousarray(data[:, 0]), np.ascontiguousarray(data[:, 1])


def validate_case_schema(case: dict[str, np.ndarray], acceptance: bool = False) -> None:
    req = (
        "hu", "vox", "lab", "couch", "gates", "delay", "ranges",
        "dwell", "clock", "traces", "stage", "live", "origin", "loss", "beta", "fill", "capacity",
    )
    for k in req:
        assert k in case, f"Missing key {k}"
        arr = np.asarray(case[k])
        assert np.all(np.isfinite(arr)), f"Non-finite in {k}"

    hu = case["hu"]
    vox = case["vox"]
    lab = case["lab"]
    couch = case["couch"]
    gates = case["gates"]
    delay = case["delay"]
    ranges = case["ranges"]
    dwell = case["dwell"]
    clock = case["clock"]
    traces = case["traces"]
    stage = case["stage"]
    live = case["live"]
    origin = case["origin"]
    loss = case["loss"]

    assert hu.shape == (41, 31, 100)
    V = vox.shape[0]
    assert vox.shape == (V, 3) and np.issubdtype(vox.dtype, np.integer)
    assert lab.shape == (V,) and np.issubdtype(lab.dtype, np.integer)
    assert 1 <= V <= 500
    assert set(np.unique(lab).tolist()) == {0, 1, 2}
    assert np.all((vox[:, 0] >= -40) & (vox[:, 0] <= 40) & ((vox[:, 0] + 40) % 2 == 0))
    assert np.all((vox[:, 1] >= -30) & (vox[:, 1] <= 30) & ((vox[:, 1] + 30) % 2 == 0))
    assert np.all((vox[:, 2] >= 1) & (vox[:, 2] <= 98))
    assert np.all((vox[:, 2] != 34) & (vox[:, 2] != 35))

    N, G = gates.shape
    R = ranges.shape[1]
    S, _, L = traces.shape
    K = N * G * R
    assert 1 <= N <= 160 and 1 <= G <= 6 and 1 <= R <= 8 and 1 <= S <= 6
    assert 2 <= L <= 256 and K <= 4200
    assert couch.shape == (N, 2)
    assert delay.shape == (N, R)
    assert ranges.shape == (N, R)
    assert dwell.shape == (N,) and np.all(dwell >= 0)
    assert clock.shape == (L,) and clock[0] == 0.0 and np.all(np.diff(clock) > 0)
    assert traces.shape == (S, N, L)
    assert stage.shape == (N,) and np.issubdtype(stage.dtype, np.integer)
    assert np.all((stage >= 0) & (stage <= 2))
    assert live.shape == (S, N) and np.issubdtype(live.dtype, np.integer)
    assert set(np.unique(live).tolist()).issubset({0, 1})
    assert origin.shape == (N,) and np.all(origin >= 0)
    assert loss.shape == (N, R) and np.all(loss > 0)

    assert case["beta"].shape == (N,R) and np.all((0 <= case["beta"]) & (case["beta"]<=.35))
    assert case["capacity"].shape == (1,) and case["fill"].shape == (N,)
    for name in ("capacity","fill"):
        assert case[name].dtype.kind in "iu" and np.all(case[name] >= 0)
    assert np.all(case["fill"] <= case["capacity"])
    assert case["capacity"][0] > 0
    t_start = gates[:, :, None] + delay[:, None, :]
    t_end = t_start + dwell[:, None, None]
    assert np.all(t_start >= 0.0) and np.all(t_end <= clock[-1])

    stages_present = sorted(np.unique(stage).tolist())
    if acceptance:
        assert stages_present == [0, 1, 2]
    prev_parts = None
    for p in stages_present:
        idxs = np.where(stage == p)[0]
        parts = set()
        for i in idxs:
            s_set = frozenset(np.where(live[:, i] == 1)[0].tolist())
            assert len(s_set) > 0
            parts.add(s_set)
        assert set().union(*parts) == set(range(S))
        assert sum(len(s_set) for s_set in parts) == S
        if p == 0:
            assert len(parts) == 1
        if prev_parts is not None:
            for s_set in parts:
                assert any(s_set.issubset(prev) for prev in prev_parts)
        prev_parts = parts

    for s in range(S):
        exec_slots = np.where(live[s] == 1)[0]
        assert len(exec_slots) > 0
        repeat = np.diff(stage[exec_slots]) == 0
        assert np.all(case["fill"][exec_slots[1:][repeat]] == 0)
        if acceptance:
            assert set(np.unique(stage[exec_slots]).tolist()) == {0, 1, 2}
        assert np.all(np.diff(stage[exec_slots]) >= 0)
        if len(exec_slots) > 1:
            assert np.all(np.diff(origin[exec_slots]) >= clock[-1])


def ref_points_coords(case: dict[str, np.ndarray]) -> np.ndarray:
    couch = np.asarray(case["couch"], dtype=np.float64)
    gates = np.asarray(case["gates"], dtype=np.float64)
    delay = np.asarray(case["delay"], dtype=np.float64)
    ranges = np.asarray(case["ranges"], dtype=np.float64)
    N, G = gates.shape
    R = ranges.shape[1]
    K = N * G * R

    out = np.empty((K, 5), dtype=np.float64)
    idx = 0
    for i in range(N):
        cx, cy = couch[i, 0], couch[i, 1]
        for g in range(G):
            tg = gates[i, g]
            for r in range(R):
                out[idx, 0] = cx
                out[idx, 1] = cy
                out[idx, 2] = ranges[i, r]
                out[idx, 3] = tg + delay[i, r]
                out[idx, 4] = float(i)
                idx += 1
    return out


def ref_beams(
    case: dict[str, np.ndarray],
    lookup_id: np.ndarray,
    lookup_sigma: np.ndarray,
    hu_to_rsp: np.ndarray | None = None,
    kernel_scale: float = 1.0,
) -> np.ndarray:
    if hu_to_rsp is None:
        hu_to_rsp = HU_TO_RSP_DEFAULT
    hu = np.asarray(case["hu"], dtype=np.float64)
    vox = np.asarray(case["vox"], dtype=np.int64)
    couch = np.asarray(case["couch"], dtype=np.float64)
    gates = np.asarray(case["gates"], dtype=np.float64)
    delay = np.asarray(case["delay"], dtype=np.float64)
    ranges = np.asarray(case["ranges"], dtype=np.float64)
    dwell = np.asarray(case["dwell"], dtype=np.float64)
    clock = np.asarray(case["clock"], dtype=np.float64)
    traces = np.asarray(case["traces"], dtype=np.float64)

    N, G = gates.shape
    R = ranges.shape[1]
    S = traces.shape[0]
    V = vox.shape[0]
    K = N * G * R

    rsp = np.interp(hu + 1000.0, hu_to_rsp[:, 0], hu_to_rsp[:, 1])

    ix = (vox[:, 0] + 40) // 2
    iy = (vox[:, 1] + 30) // 2
    iz = vox[:, 2]
    vx = vox[:, 0].astype(np.float64)
    vy = vox[:, 1].astype(np.float64)
    is_mobile = iz >= 35

    vol_factor = 0.5 * (rsp[ix, iy, iz] + rsp[ix, iy, iz + 1])
    fixed_cum_xy = np.sum(rsp[:, :, :35], axis=2)

    rsp_cum_z = np.cumsum(rsp, axis=2)
    fixed_vox_depth = rsp_cum_z[ix, iy, iz]
    mobile_vox_tail = rsp_cum_z[ix, iy, iz] - rsp_cum_z[ix, iy, 34]

    knots = np.arange(len(lookup_id), dtype=np.float64)
    beams = np.zeros((S, K, V), dtype=np.float64)

    mob_idx = np.where(is_mobile)[0]
    fix_idx = np.where(~is_mobile)[0]
    mob_iy = iy[mob_idx]
    mob_vx = vx[mob_idx]
    mob_tail = mobile_vox_tail[mob_idx]

    for i in range(N):
        x0 = couch[i, 0]
        y0 = couch[i, 1]
        dy2 = (y0 - vy) ** 2
        t0 = (gates[i, :, None] + delay[i, None, :]).reshape(-1)
        d = dwell[i]
        t_samples = np.stack([t0, t0 + 0.5 * d, t0 + d], axis=-1)
        z0 = (BRAGG_PEAK_IDX - np.broadcast_to(ranges[i, None, :], (G, R))).reshape(-1)

        k_start = i * G * R
        k_end = (i + 1) * G * R

        if len(fix_idx) > 0:
            wed_f = fixed_vox_depth[fix_idx][None, :] + z0[:, None]
            id_f = np.interp(wed_f, knots, lookup_id)
            sig_f = np.interp(wed_f, knots, lookup_sigma)
            sig2_f = sig_f * sig_f
            dx2_f = (x0 - vx[fix_idx])[None, :] ** 2
            dose_f = (
                kernel_scale
                * INTENSITY_UNIT
                * id_f
                / (2.0 * np.pi * sig2_f)
                * np.exp(-(dx2_f + dy2[fix_idx][None, :]) / (2.0 * sig2_f))
                * vol_factor[fix_idx][None, :]
            )
            beams[:, k_start:k_end, fix_idx] = dose_f[None, :, :]

        if len(mob_idx) > 0:
            dx_all = np.empty((S, G * R, 3), dtype=np.float64)
            for s in range(S):
                dx_all[s] = np.interp(t_samples, clock, traces[s, i])

            acc_mob = np.zeros((S, G * R, len(mob_idx)), dtype=np.float64)
            for q, frac in enumerate(SIMPSON_FRACS):
                dx_q = dx_all[:, :, q]
                X_q = mob_vx[None, None, :] + dx_q[:, :, None]
                u_pos = np.clip((X_q + 40.0) * 0.5, 0.0, 40.0)
                lo = np.minimum(np.floor(u_pos).astype(np.int64), 39)
                alpha = u_pos - lo
                c0 = fixed_cum_xy[lo, mob_iy[None, None, :]]
                c1 = fixed_cum_xy[lo + 1, mob_iy[None, None, :]]
                fixed_wed = (1.0 - alpha) * c0 + alpha * c1
                wed_m = fixed_wed + mob_tail[None, None, :] + z0[None, :, None]

                id_m = np.interp(wed_m, knots, lookup_id)
                sig_m = np.interp(wed_m, knots, lookup_sigma)
                sig2_m = sig_m * sig_m
                dx2_m = (x0 - X_q) ** 2
                dose_m = (
                    kernel_scale
                    * INTENSITY_UNIT
                    * id_m
                    / (2.0 * np.pi * sig2_m)
                    * np.exp(-(dx2_m + dy2[mob_idx][None, None, :]) / (2.0 * sig2_m))
                )
                acc_mob += frac * dose_m

            beams[:, k_start:k_end, mob_idx] = acc_mob * vol_factor[mob_idx][None, None, :]

    return beams


def hard_radiation_criterion_ref(dose_map: np.ndarray, target_mask: np.ndarray, prescribed_gy: float = 10.0) -> np.ndarray:
    pre_95 = prescribed_gy * 0.95
    t_dose = np.ravel(dose_map[target_mask])
    h_dose = np.ravel(dose_map[~target_mask])
    t_sorted = t_dose[np.argsort(-t_dose)]
    v95 = float(np.sum(t_dose >= pre_95) * 100.0 / len(t_dose))
    d95 = float(t_sorted[int(0.95 * len(t_sorted))])
    dmax_t = float(np.max(t_dose) * 100.0 / prescribed_gy)
    dmax_h = float(np.max(h_dose))
    return np.array([v95, d95, dmax_t, dmax_h], dtype=np.float64)


def check_schedule_legality(ids: np.ndarray, w: np.ndarray, N: int, GR: int) -> tuple[bool, str]:
    if ids.shape != (N,) or w.shape != (N,):
        return False, f"Invalid shapes ids={ids.shape}, w={w.shape}, expected ({N},)"
    if not (np.all(np.isfinite(ids)) and np.all(np.isfinite(w))):
        return False, "Non-finite ids or weights"
    # ids written to float64 by worker.py must be exact integers belonging to slot i
    ids_round = np.rint(ids)
    if not np.all(ids == ids_round):
        return False, "Non-integer ids"
    ids_i = ids_round.astype(np.int64)
    if not np.all(ids_i // GR == np.arange(N)):
        return False, "ids slot ownership violation"
    if not all(float(val) in ALLOWED_WEIGHTS for val in w):
        bad = [float(val) for val in w if float(val) not in ALLOWED_WEIGHTS][:5]
        return False, f"Non-quantized or out-of-range weights (must be q/8, q in 0..20): {bad}"
    return True, "ok"


def replay_case(case: dict[str, np.ndarray], ref_beams_arr: np.ndarray, ids: np.ndarray, w: np.ndarray) -> dict:
    ids_i = np.asarray(ids, dtype=np.int64)
    w_f = np.asarray(w, dtype=np.float64)
    gates = np.asarray(case["gates"], dtype=np.float64)
    delay = np.asarray(case["delay"], dtype=np.float64)
    dwell = np.asarray(case["dwell"], dtype=np.float64)
    origin = np.asarray(case["origin"], dtype=np.float64)
    loss = np.asarray(case["loss"], dtype=np.float64)
    stage = np.asarray(case["stage"], dtype=np.int64)
    live = np.asarray(case["live"], dtype=np.int64)
    lab = np.asarray(case["lab"], dtype=np.int64)

    N, G = gates.shape
    R = delay.shape[1]
    S = live.shape[0]
    V = len(lab)

    C = np.zeros((3,S,V))
    peak_heat = 0.
    violations = []
    terminal = []
    for s in range(S):
        last = heat = 0.
        charge = 0
        for i in np.flatnonzero(live[s]):
            g,r = divmod(int(ids_i[i]) % (G*R), R)
            end = float(origin[i]+(gates[i,g]+delay[i,r])+dwell[i])
            heat *= math.exp(-(end-last)/HEAT_TAU_MS)
            last = end
            fluence = float(w_f[i])*math.exp(-float(case["beta"][i,r])*heat)
            C[stage[i]:,s] += fluence*ref_beams_arr[s,ids_i[i]]
            heat += float(loss[i,r])*float(w_f[i])
            peak_heat = max(peak_heat,heat)
            charge += int(case["fill"][i])
            if charge > int(case["capacity"][0]):
                violations.append([s,int(i),"overflow",charge])
            charge -= int(8*w_f[i])
            if charge < 0:
                violations.append([s,int(i),"empty",charge])
        terminal.append(charge)
    charge_ok = not violations and not any(terminal)

    t_mask = lab == 0
    d_mask = lab == 1
    e_mask = lab == 2

    T = C[2][:, t_mask]
    B = C[2][:, d_mask]
    E = C[2][:, e_mask]

    target_rms = float(np.sqrt(np.mean((T - 10.0) ** 2)))
    motion_rms = float(np.sqrt(np.mean((T - np.mean(T, axis=0, keepdims=True)) ** 2)))
    distal_rms = float(np.sqrt(np.mean(B ** 2)))

    err0 = C[0][:, t_mask] - (10.0 / 3.0)
    err1 = C[1][:, t_mask] - (20.0 / 3.0)
    interim_rms = float(np.sqrt(0.5 * (np.mean(err0 ** 2) + np.mean(err1 ** 2))))

    reports = np.array([hard_radiation_criterion_ref(C[2][s], t_mask) for s in range(S)], dtype=np.float64)
    per_scenario = []
    safety_ok = True
    for s in range(S):
        max_t = float(np.max(T[s]))
        max_e = float(np.max(E[s]))
        max_d = float(np.max(B[s]))
        v95 = float(reports[s, 0])
        d95 = float(reports[s, 1])
        ok = (
            max_t <= SAFETY_LIMITS["max_target"]
            and max_e <= SAFETY_LIMITS["max_entrance"]
            and max_d <= SAFETY_LIMITS["max_distal"]
            and d95 >= SAFETY_LIMITS["min_d95"]
            and v95 >= SAFETY_LIMITS["min_v95"]
        )
        if not ok:
            safety_ok = False
        per_scenario.append({
            "scenario": s,
            "max_target": max_t,
            "max_entrance": max_e,
            "max_distal": max_d,
            "d95": d95,
            "v95": v95,
            "ok": ok,
        })

    return {
        "C2": C[2],
        "charge_ok": charge_ok,
        "charge_terminal": terminal,
        "charge_violations": len(violations),
        "reports": reports,
        "target": target_rms,
        "motion": motion_rms,
        "distal": distal_rms,
        "interim": interim_rms,
        "heat": peak_heat,
        "safety_ok": safety_ok,
        "per_scenario": per_scenario,
        "max_target_all": max(x["max_target"] for x in per_scenario),
        "max_entrance_all": max(x["max_entrance"] for x in per_scenario),
        "max_distal_all": max(x["max_distal"] for x in per_scenario),
        "min_d95_all": min(x["d95"] for x in per_scenario),
        "min_v95_all": min(x["v95"] for x in per_scenario),
    }
