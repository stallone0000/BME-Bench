"""Independent binary64 reference physics engine and replay evaluator for CONTRACT.md."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np

# Exact fixed calibration tables from environment/Simulations/lookup_tables.py & beam.dat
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

# Acceptance ceilings from CONTRACT.md
POOLED_LIMITS = {
    "target": 0.560,
    "motion": 0.125,
    "distal": 5.78,
    "interim": 0.520,
    "heat": 3.31,
}
REGIME_LIMITS = {
    "target": 0.570,
    "motion": 0.131,
    "distal": 5.95,
    "interim": 0.550,
    "heat": 3.41,
}
SAFETY_LIMITS = {
    "max_target": 13.8,
    "max_entrance": 12.9,
    "max_distal": 10.4,
    "min_d95": 7.5,
    "min_v95": 65.0,
}


def load_beam_table(beam_dat_path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(Path(beam_dat_path), dtype=np.float64)
    return np.ascontiguousarray(data[:, 0]), np.ascontiguousarray(data[:, 1])


def validate_case_schema(case: dict[str, np.ndarray], acceptance: bool = False) -> None:
    """Assert a generated case strictly conforms to every input rule in CONTRACT.md."""
    req = ("hu", "vox", "lab", "couch", "gates", "delay", "ranges",
           "dwell", "clock", "traces", "stage", "live", "origin", "loss")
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

    # Local start/end times inside [0, clock[-1]]
    t_start = gates[:, :, None] + delay[:, None, :]
    t_end = t_start + dwell[:, None, None]
    assert np.all(t_start >= 0.0) and np.all(t_end <= clock[-1] + 1e-12)
    assert np.all(t_end <= clock[-1])

    # Partition refinement & path monotonicity
    stages_present = sorted(np.unique(stage).tolist())
    if acceptance:
        assert stages_present == [0, 1, 2], f"Acceptance must have 3 passes, got {stages_present}"
    prev_parts = None
    for p in stages_present:
        idxs = np.where(stage == p)[0]
        parts = set()
        for i in idxs:
            s_set = frozenset(np.where(live[:, i] == 1)[0].tolist())
            assert len(s_set) > 0, f"Empty live column at slot {i}"
            parts.add(s_set)
        # Disjoint union == all scenarios
        union = set().union(*parts)
        assert union == set(range(S)), f"Pass {p} does not cover all scenarios"
        assert sum(len(s_set) for s_set in parts) == S, f"Pass {p} overlapping sets"
        if p == 0:
            assert len(parts) == 1, "Pass 0 must have single set"
        if prev_parts is not None:
            for s_set in parts:
                assert any(s_set.issubset(prev) for prev in prev_parts), \
                    f"Pass {p} does not refine pass {p-1}"
        prev_parts = parts

    # Per-path ordering & origin separation
    for s in range(S):
        exec_slots = np.where(live[s] == 1)[0]
        assert len(exec_slots) > 0
        if acceptance:
            assert set(np.unique(stage[exec_slots]).tolist()) == {0, 1, 2}
        assert np.all(np.diff(stage[exec_slots]) >= 0), "Non-monotonic stage on path"
        if len(exec_slots) > 1:
            diffs = np.diff(origin[exec_slots])
            assert np.all(diffs >= clock[-1]), f"Origin gap < clock[-1] on path {s}: min={diffs.min()}"


def ref_points_coords(case: dict[str, np.ndarray]) -> np.ndarray:
    """Compute reference Point fields [x, y, z, t, sections] in global order (i*G+g)*R+r."""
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
    """Exact vectorized binary64 reference unit columns beams[S, K, V]."""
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

    # 3D stopping power at CT centers
    rsp = np.interp(hu + 1000.0, hu_to_rsp[:, 0], hu_to_rsp[:, 1])  # (41, 31, 100)

    ix = (vox[:, 0] + 40) // 2
    iy = (vox[:, 1] + 30) // 2
    iz = vox[:, 2]
    vx = vox[:, 0].astype(np.float64)
    vy = vox[:, 1].astype(np.float64)
    is_mobile = iz >= 35  # (V,)

    # Volume factor: (D(z+1) - D(z-1)) / 2 = 0.5 * (rsp[ix, iy, z] + rsp[ix, iy, z+1])
    # Exact because 1 <= z <= 98 and z not in {34, 35}.
    vol_factor = 0.5 * (rsp[ix, iy, iz] + rsp[ix, iy, iz + 1])  # (V,)

    # Cumulative RSP along fixed layers 0..34 for all (x_idx, y_idx)
    fixed_cum_xy = np.sum(rsp[:, :, :35], axis=2)  # (41, 31)

    # Fixed voxel depths (z <= 33): sum 0..z at exact (ix, iy)
    # Mobile voxel mobile-portion depths (z >= 36): sum 35..z at exact (ix, iy)
    rsp_cum_z = np.cumsum(rsp, axis=2)  # (41, 31, 100)
    fixed_vox_depth = rsp_cum_z[ix, iy, iz]  # used where ~is_mobile
    mobile_vox_tail = rsp_cum_z[ix, iy, iz] - rsp_cum_z[ix, iy, 34]  # used where is_mobile

    knots = np.arange(len(lookup_id), dtype=np.float64)
    beams = np.zeros((S, K, V), dtype=np.float64)

    # Process slot by slot (clean, low memory, fast)
    mob_idx = np.where(is_mobile)[0]
    fix_idx = np.where(~is_mobile)[0]
    mob_iy = iy[mob_idx]
    mob_vx = vx[mob_idx]
    mob_tail = mobile_vox_tail[mob_idx]

    for i in range(N):
        x0 = couch[i, 0]
        y0 = couch[i, 1]
        dy2 = (y0 - vy) ** 2  # (V,)
        # Sample times for all (G, R, 3): shape (G*R, 3)
        t0 = (gates[i, :, None] + delay[i, None, :]).reshape(-1)  # (G*R,)
        d = dwell[i]
        t_samples = np.stack([t0, t0 + 0.5 * d, t0 + d], axis=-1)  # (G*R, 3)
        z0 = (BRAGG_PEAK_IDX - np.broadcast_to(ranges[i, None, :], (G, R))).reshape(-1)  # (G*R,)

        k_start = i * G * R
        k_end = (i + 1) * G * R

        # Fixed voxels do not move with dx -> compute once per slot!
        if len(fix_idx) > 0:
            wed_f = fixed_vox_depth[fix_idx][None, :] + z0[:, None]  # (G*R, Vf)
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
            # Interpolate traces[s, i, :] at t_samples for all s
            # Shape of dx_all: (S, G*R, 3)
            dx_all = np.empty((S, G * R, 3), dtype=np.float64)
            for s in range(S):
                dx_all[s] = np.interp(t_samples, clock, traces[s, i])

            # Accumulate 3 Simpson samples
            acc_mob = np.zeros((S, G * R, len(mob_idx)), dtype=np.float64)
            for q, frac in enumerate(SIMPSON_FRACS):
                dx_q = dx_all[:, :, q]  # (S, G*R)
                X_q = mob_vx[None, None, :] + dx_q[:, :, None]  # (S, G*R, Vm)
                # Linear interpolation of fixed_cum_xy[:, mob_iy] along X_GRID with clamping
                u_pos = np.clip((X_q + 40.0) * 0.5, 0.0, 40.0)
                lo = np.floor(u_pos).astype(np.int64)
                lo = np.minimum(lo, 39)
                alpha = u_pos - lo
                # fixed_cum_xy has shape (41, 31)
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


def ref_beams_bruteforce(
    case: dict[str, np.ndarray],
    lookup_id: np.ndarray,
    lookup_sigma: np.ndarray,
    hu_to_rsp: np.ndarray | None = None,
    kernel_scale: float = 1.0,
) -> np.ndarray:
    """Literal layer-by-layer ray-marching implementation directly from CONTRACT.md prose (for self-verification)."""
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
    knots = np.arange(len(lookup_id), dtype=np.float64)
    beams = np.zeros((S, K, V), dtype=np.float64)

    def ray_depth(X: float, iy: int, z_max: int, dx: float) -> float:
        total = 0.0
        for m in range(z_max + 1):
            x_ct = X if m <= 34 else (X - dx)
            total += float(np.interp(x_ct, X_GRID, rsp[:, iy, m]))
        return total

    for s in range(S):
        for i in range(N):
            x0, y0 = float(couch[i, 0]), float(couch[i, 1])
            d = float(dwell[i])
            for g in range(G):
                for r in range(R):
                    k = (i * G + g) * R + r
                    t0 = float(gates[i, g] + delay[i, r])
                    z0 = BRAGG_PEAK_IDX - float(ranges[i, r])
                    for q, frac in enumerate(SIMPSON_FRACS):
                        tq = t0 + (0.0, 0.5, 1.0)[q] * d
                        dx = float(np.interp(tq, clock, traces[s, i]))
                        for v in range(V):
                            x, y, z = int(vox[v, 0]), int(vox[v, 1]), int(vox[v, 2])
                            iy = (y + 30) // 2
                            X = float(x) if z <= 34 else float(x) + dx
                            dz_m1 = ray_depth(X, iy, z - 1, dx)
                            dz_0 = ray_depth(X, iy, z, dx)
                            dz_p1 = ray_depth(X, iy, z + 1, dx)
                            vol = (dz_p1 - dz_m1) / 2.0
                            wed = dz_0 + z0
                            id_v = float(np.interp(wed, knots, lookup_id))
                            sig_v = float(np.interp(wed, knots, lookup_sigma))
                            val = (
                                kernel_scale
                                * INTENSITY_UNIT
                                * id_v
                                / (2.0 * math.pi * sig_v * sig_v)
                                * math.exp(-((x0 - X) ** 2 + (y0 - float(y)) ** 2) / (2.0 * sig_v * sig_v))
                            )
                            beams[s, k, v] += frac * vol * val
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


def is_valid_quantized_weights(w: np.ndarray) -> bool:
    """Exact check: w[i] == q/8 for integer q in 0..20, no tolerance."""
    if not np.all(np.isfinite(w)):
        return False
    allowed = {q / 8.0 for q in range(21)}
    return all(float(val) in allowed for val in w)


def replay_case(case: dict[str, np.ndarray], ref_beams_arr: np.ndarray, ids: np.ndarray, w: np.ndarray) -> dict:
    """Independent binary64 replay of (ids, w) on ref_beams_arr."""
    ids = np.asarray(ids, dtype=np.int64)
    w = np.asarray(w, dtype=np.float64)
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

    # Cumulative doses C[p, s, v] for p in {0, 1, 2}
    sel_beams = ref_beams_arr[:, ids, :]  # (S, N, V)
    C = np.zeros((3, S, V), dtype=np.float64)
    for p in range(3):
        mask = (stage <= p).astype(np.float64)  # (N,)
        C[p] = np.einsum("si,siv->sv", live * w[None, :] * mask[None, :], sel_beams)

    t_mask = lab == 0
    d_mask = lab == 1
    e_mask = lab == 2

    T = C[2][:, t_mask]  # (S, Mt)
    B = C[2][:, d_mask]  # (S, Md)
    E = C[2][:, e_mask]  # (S, Me)

    target_rms = float(np.sqrt(np.mean((T - 10.0) ** 2)))
    motion_rms = float(np.sqrt(np.mean((T - np.mean(T, axis=0, keepdims=True)) ** 2)))
    distal_rms = float(np.sqrt(np.mean(B ** 2)))

    # Interim RMS jointly over p in {0, 1}, all scenarios, all target sites
    err0 = C[0][:, t_mask] - (10.0 / 3.0)
    err1 = C[1][:, t_mask] - (20.0 / 3.0)
    interim_rms = float(np.sqrt(0.5 * (np.mean(err0 ** 2) + np.mean(err1 ** 2))))

    # Range-shifter heat model
    peak_heat = 0.0
    path_peak_heats = []
    for s in range(S):
        H = 0.0
        u = 0.0
        pmax = 0.0
        for i in range(N):
            if live[s, i] == 1:
                local = int(ids[i]) - i * G * R
                g = local // R
                r = local % R
                t = float(gates[i, g] + delay[i, r])
                e = float(origin[i] + t + dwell[i])
                H = H * math.exp(-(e - u) / HEAT_TAU_MS) + float(loss[i, r]) * float(w[i])
                u = e
                if H > pmax:
                    pmax = H
        path_peak_heats.append(pmax)
        if pmax > peak_heat:
            peak_heat = pmax

    # Per-scenario safety metrics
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
        "reports": reports,
        "target": target_rms,
        "motion": motion_rms,
        "distal": distal_rms,
        "interim": interim_rms,
        "heat": peak_heat,
        "path_peak_heats": path_peak_heats,
        "safety_ok": safety_ok,
        "per_scenario": per_scenario,
        "max_target_all": max(x["max_target"] for x in per_scenario),
        "max_entrance_all": max(x["max_entrance"] for x in per_scenario),
        "max_distal_all": max(x["max_distal"] for x in per_scenario),
        "min_d95_all": min(x["d95"] for x in per_scenario),
        "min_v95_all": min(x["v95"] for x in per_scenario),
    }


if __name__ == "__main__":
    # Self-test fast vectorized ref_beams vs literal brute-force ray marching
    rng = np.random.default_rng(42)
    hu = rng.integers(-1100, 1600, size=(41, 31, 100))
    vox = np.array([
        [-40, -30, 1],
        [40, 30, 33],
        [-40, 0, 36],
        [40, 10, 65],
        [0, -4, 72],
        [6, 4, 98],
        [-10, 8, 22],
    ], dtype=np.int64)
    lab = np.array([2, 2, 0, 0, 1, 1, 2], dtype=np.int64)
    case = {
        "hu": hu,
        "vox": vox,
        "lab": lab,
        "couch": np.array([[-38.5, -2.0], [36.0, 8.5]], dtype=np.float64),
        "gates": np.array([[0.0, 400.0], [100.0, 1500.0]], dtype=np.float64),
        "delay": np.array([[0.0, 120.0, 120.0], [50.0, 80.0, 200.0]], dtype=np.float64),
        "ranges": np.array([[55.0, 65.5, 72.0], [60.0, 68.0, 75.0]], dtype=np.float64),
        "dwell": np.array([0.0, 300.0], dtype=np.float64),
        "clock": np.array([0.0, 500.0, 1200.0, 2000.0], dtype=np.float64),
        "traces": np.array([
            [[-14.5, 2.0, -5.0, 12.0], [13.0, -3.5, 8.0, -11.0]],
            [[8.0, -12.0, 6.0, 15.0], [-10.0, 14.0, -4.0, 3.0]],
        ], dtype=np.float64),
        "stage": np.array([0, 0], dtype=np.int64),
        "live": np.ones((2, 2), dtype=np.int64),
        "origin": np.array([0.0, 2500.0], dtype=np.float64),
        "loss": np.ones((2, 3), dtype=np.float64),
    }
    validate_case_schema(case, acceptance=False)
    lid, lsig = load_beam_table("/workspace/Simulations/beam.dat")
    b_fast = ref_beams(case, lid, lsig, kernel_scale=0.91)
    b_brute = ref_beams_bruteforce(case, lid, lsig, kernel_scale=0.91)
    diff = float(np.max(np.abs(b_fast - b_brute)))
    print(f"Vectorized vs brute-force max abs diff: {diff:.3e}")
    assert diff < 1e-13, f"Mismatch: {diff}"
    # Also test HU_to_RSP scaling by 1.04
    rsp_scaled = HU_TO_RSP_DEFAULT.copy()
    rsp_scaled[:, 1] *= 1.04
    b_fast2 = ref_beams(case, lid * 1.37, lsig, hu_to_rsp=rsp_scaled, kernel_scale=0.91)
    b_brute2 = ref_beams_bruteforce(case, lid * 1.37, lsig, hu_to_rsp=rsp_scaled, kernel_scale=0.91)
    diff2 = float(np.max(np.abs(b_fast2 - b_brute2)))
    print(f"Scaled vectorized vs brute-force max abs diff: {diff2:.3e}")
    assert diff2 < 1e-13, f"Scaled mismatch: {diff2}"
    print("SELF-TEST PASSED!")
