"""Hidden adversarial clinical regimes (6 regimes x 2 phantoms = 12) and edge-case probes."""
from __future__ import annotations

import numpy as np
from physics_ref import HU_TO_RSP_DEFAULT, validate_case_schema


SEED_OFFSET = 0


def _supply(case, seed, scaled=False):
    rng = np.random.default_rng(81277 + seed)
    stage, live = case["stage"], case["live"]
    n, r = case["loss"].shape
    first = np.ones(n, dtype=bool)
    for row in live:
        path = np.flatnonzero(row)
        first[path[1:]] = np.diff(stage[path]) != 0
    # Filter cartridges differ by range, service bank and scan direction.
    factors = rng.uniform(.70, 1.30, r)
    slope = np.linspace(.74, 1.26, r)
    if seed % 2:
        slope = slope[::-1]
    bank = np.where(stage==0, .90, np.where(stage==1,1.22,.98))
    beta = .113 * bank[:,None] * factors * slope * rng.uniform(.85,1.15,(n,r))
    beta *= .113 / beta.mean()
    # Vary injections by branch. The buffer is shared across passes.
    amounts = np.array([15,12,11] if scaled else [39,34,31])
    fill = first * (amounts[stage] + rng.integers(-1,2,n))
    case.update(beta=beta,fill=fill,capacity=np.array([18 if scaled else 41]))
    ix = rng.permutation(len(live))
    for key in ("live","traces"):
        case[key] = case[key][ix]


def _build_phantom(
    seed: int,
    scaled: bool,
    tree_type: str,
    n_spots_per_pass: int,
    wedge_slope_hu: float,
    wedge_center_hu: float,
    mobile_hetero_hu: float,
    target_z_range: tuple[int, int],
    distal_z_range: tuple[int, int],
    entrance_z_range: tuple[int, int],
    breath_amp_p0: float,
    breath_amp_p12: float,
    drift_p0_scale: float,
    drift_p12_scale: float,
    phase_spread: float,
    dwell_ms: float,
    origin_step_ms: float,
    pass_gap_ms: float,
    loss_base: float,
    loss_slope: float,
    range_offsets: tuple[float, ...],
    delay_pattern: str,
    asymmetry: float = 0.8,
    n_gates: int = 5,
) -> dict[str, np.ndarray]:
    seed += SEED_OFFSET
    rng = np.random.default_rng(seed)

    x_vals = -40 + 2 * np.arange(41)
    y_vals = -30 + 2 * np.arange(31)
    z_vals = np.arange(100)

    hu = np.full((41, 31, 100), 35, dtype=np.int32)
    hu[:, :, 0:2] = -50
    hu[:, :, 2:6] = 20

    x_norm = x_vals / 20.0
    for iz in range(10, 32):
        w_z = np.sin(np.pi * (iz - 9) / 23.0)
        wedge_hu = wedge_center_hu + wedge_slope_hu * x_norm + 0.14 * abs(wedge_slope_hu) * (x_norm ** 2 - 0.5)
        wedge_2d = np.round(35.0 + w_z * wedge_hu[:, None] * (1.0 + 0.06 * np.cos(y_vals[None, :] / 12.0))).astype(np.int32)
        hu[:, :, iz] = np.clip(wedge_2d, -900, 1300)

    if mobile_hetero_hu != 0.0:
        X3, Y3, Z3 = np.meshgrid(x_vals, y_vals, z_vals[35:], indexing="ij")
        blob1 = np.exp(-((X3 - 6.0) ** 2 / 70.0 + (Y3 + 4.0) ** 2 / 50.0 + (Z3 - 48.0) ** 2 / 30.0))
        blob2 = np.exp(-((X3 + 8.0) ** 2 / 80.0 + (Y3 - 4.0) ** 2 / 60.0 + (Z3 - 60.0) ** 2 / 40.0))
        delta = np.round(mobile_hetero_hu * (blob1 - 0.7 * blob2)).astype(np.int32)
        hu[:, :, 35:] = np.clip(hu[:, :, 35:] + delta, -800, 1200)

    z_grad = np.round(25.0 * np.sin((z_vals[35:] - 35.0) / 14.0)).astype(np.int32)
    hu[:, :, 35:] = np.clip(hu[:, :, 35:] + z_grad[None, None, :], -800, 1200)

    tz0, tz1 = target_z_range
    dz0, dz1 = distal_z_range
    ez0, ez1 = entrance_z_range

    vox_list = []
    lab_list = []

    zc = 0.5 * (tz0 + tz1)
    zh = max(1.0, 0.5 * (tz1 - tz0) + 1.6)
    for x in np.arange(-10, 11, 2):
        for y in np.arange(-6, 7, 4):
            for z in np.arange(tz0, tz1 + 1, 2):
                if (x / 10.6) ** 2 + (y / 7.2) ** 2 + ((z - zc) / zh) ** 2 <= 1.18:
                    vox_list.append((int(x), int(y), int(z)))
                    lab_list.append(0)

    for x in np.arange(-8, 9, 4):
        for y in np.arange(-6, 7, 4):
            for z in np.arange(dz0, dz1 + 1, 2):
                if (x / 9.5) ** 2 + (y / 7.5) ** 2 <= 1.15:
                    vox_list.append((int(x), int(y), int(z)))
                    lab_list.append(1)

    for x in np.arange(-8, 9, 4):
        for y in np.arange(-6, 7, 4):
            for z in np.arange(ez0, ez1 + 1, 4):
                if z != 34 and z != 35 and (x / 10.0) ** 2 + (y / 8.0) ** 2 <= 1.15:
                    vox_list.append((int(x), int(y), int(z)))
                    lab_list.append(2)

    vox = np.array(vox_list, dtype=np.int64)
    lab = np.array(lab_list, dtype=np.int64)

    S = 6
    if tree_type == "1-2-4":
        tree_nodes = [
            (0, [0, 1, 2, 3, 4, 5]),
            (1, [0, 1, 2]),
            (1, [3, 4, 5]),
            (2, [0, 1]),
            (2, [2]),
            (2, [3, 4]),
            (2, [5]),
        ]
    elif tree_type == "1-2-3":
        tree_nodes = [
            (0, [0, 1, 2, 3, 4, 5]),
            (1, [0, 1, 2, 3]),
            (1, [4, 5]),
            (2, [0, 1]),
            (2, [2, 3]),
            (2, [4, 5]),
        ]
    elif tree_type == "1-3-6":
        tree_nodes = [
            (0, [0, 1, 2, 3, 4, 5]),
            (1, [0, 1]),
            (1, [2, 3]),
            (1, [4, 5]),
            (2, [0]),
            (2, [1]),
            (2, [2]),
            (2, [3]),
            (2, [4]),
            (2, [5]),
        ]
    elif tree_type == "1-2-6":
        tree_nodes = [
            (0, [0, 1, 2, 3, 4, 5]),
            (1, [0, 1, 2]),
            (1, [3, 4, 5]),
            (2, [0]),
            (2, [1]),
            (2, [2]),
            (2, [3]),
            (2, [4]),
            (2, [5]),
        ]
    else:
        raise ValueError(tree_type)

    if n_spots_per_pass == 15:
        cx_pts = np.array([-10.4, -5.2, 0.0, 5.2, 10.4])
        cy_pts = np.array([-6.0, 0.0, 6.0])
        base_couch = np.array([(x, y) for y in cy_pts for x in cx_pts], dtype=np.float64)
    elif n_spots_per_pass == 16:
        cx_pts = np.array([-9.6, -3.2, 3.2, 9.6])
        cy_pts = np.array([-6.0, -2.0, 2.0, 6.0])
        base_couch = np.array([(x, y) for y in cy_pts for x in cx_pts], dtype=np.float64)
    else:
        raise ValueError(n_spots_per_pass)

    N = len(tree_nodes) * n_spots_per_pass
    G = n_gates
    R = len(range_offsets)

    rsp = np.interp(hu.astype(np.float64) + 1000.0, HU_TO_RSP_DEFAULT[:, 0], HU_TO_RSP_DEFAULT[:, 1])
    rsp_cum = np.cumsum(rsp, axis=2)

    clock = np.linspace(0.0, 3600.0, 37, dtype=np.float64)
    L = len(clock)

    couch = np.zeros((N, 2), dtype=np.float64)
    gates = np.zeros((N, G), dtype=np.float64)
    delay = np.zeros((N, R), dtype=np.float64)
    ranges = np.zeros((N, R), dtype=np.float64)
    dwell = np.full(N, dwell_ms, dtype=np.float64)
    stage = np.zeros(N, dtype=np.int64)
    live = np.zeros((S, N), dtype=np.int64)
    origin = np.zeros(N, dtype=np.float64)
    loss = np.zeros((N, R), dtype=np.float64)
    traces = np.zeros((S, N, L), dtype=np.float64)

    scen_drift_p0 = np.array([-0.42, -0.26, -0.10, 0.10, 0.26, 0.42]) * drift_p0_scale
    scen_drift_p1 = np.array([-1.05, -0.90, -0.60, 0.60, 0.90, 1.05]) * drift_p12_scale
    scen_drift_p2 = np.array([-1.30, -1.10, -0.35, 0.35, 1.10, 1.30]) * drift_p12_scale

    scen_amp_mult_p1 = np.array([0.85, 0.95, 1.10, 0.90, 1.15, 1.30])
    scen_amp_mult_p2 = np.array([0.80, 1.00, 1.25, 0.85, 1.25, 1.45])
    scen_phase = np.linspace(-phase_spread, phase_spread, S)
    scen_freq = np.array([0.97, 0.99, 1.02, 0.98, 1.01, 1.03])

    pass_origin_base = [
        0.0,
        n_spots_per_pass * origin_step_ms + pass_gap_ms,
        2.0 * (n_spots_per_pass * origin_step_ms + pass_gap_ms),
    ]

    slot = 0
    for p, scens in tree_nodes:
        branch_drift = float(np.mean([
            scen_drift_p0[s] if p == 0 else (scen_drift_p1[s] if p == 1 else scen_drift_p2[s])
            for s in scens
        ]))
        for j in range(n_spots_per_pass):
            idx_j = j if (p % 2 == 0) else (n_spots_per_pass - 1 - j)
            cx = float(np.clip(base_couch[idx_j, 0] + branch_drift + rng.uniform(-0.18, 0.18), -20.0, 20.0))
            cy = float(np.clip(base_couch[idx_j, 1] + rng.uniform(-0.18, 0.18), -14.0, 14.0))
            couch[slot] = [cx, cy]
            stage[slot] = p
            live[scens, slot] = 1
            origin[slot] = pass_origin_base[p] + j * origin_step_ms

            if G == 5:
                g_base = np.array([180.0, 920.0, 1490.0, 1690.0, 2680.0]) + rng.uniform(-22.0, 22.0, size=G)
            elif G == 4:
                g_base = np.array([220.0, 1490.0, 1690.0, 2680.0]) + rng.uniform(-22.0, 22.0, size=G)
            else:
                raise ValueError(G)
            gates[slot] = np.clip(g_base, 40.0, 3050.0)

            if delay_pattern == "monotone":
                d_r = np.linspace(250.0, 65.0, R) + rng.uniform(-10.0, 10.0, size=R)
            elif delay_pattern == "nonmonotone":
                d_r = np.array([275.0, 80.0, 225.0, 65.0, 295.0, 115.0])[:R] + rng.uniform(-10.0, 10.0, size=R)
            else:
                d_r = np.linspace(80.0, 265.0, R) + rng.uniform(-10.0, 10.0, size=R)
            delay[slot] = np.clip(d_r, 30.0, 360.0)

            ix_n = int(np.clip(round((cx + 40.0) / 2.0), 0, 40))
            iy_n = int(np.clip(round((cy + 30.0) / 2.0), 0, 30))
            nom_wed = float(rsp_cum[ix_n, iy_n, tz1])
            ranges[slot] = nom_wed + np.array(range_offsets, dtype=np.float64)

            r_norm = np.linspace(1.0, 0.0, R)
            loss[slot] = loss_base + loss_slope * (r_norm ** 1.3) * (1.0 + rng.uniform(-0.04, 0.04, size=R))

            t_norm = clock / 3600.0
            slot_jitter = rng.uniform(-0.02, 0.02)
            for s in range(S):
                if p == 0:
                    drift_s = scen_drift_p0[s]
                    amp_s = breath_amp_p0 * (1.0 + 0.12 * (s - 2.5))
                elif p == 1:
                    drift_s = scen_drift_p1[s]
                    amp_s = breath_amp_p12 * scen_amp_mult_p1[s]
                else:
                    drift_s = scen_drift_p2[s]
                    amp_s = breath_amp_p12 * scen_amp_mult_p2[s]

                phi = 2.0 * np.pi * scen_freq[s] * (t_norm - 0.5 + scen_phase[s] + slot_jitter) + np.pi
                wave = (0.5 * (1.0 + np.cos(phi))) ** (1.0 + asymmetry)
                traces[s, slot] = drift_s + amp_s * wave + rng.normal(0.0, 0.04, size=L)

            slot += 1

    case = {
        "hu": hu,
        "vox": vox,
        "lab": lab,
        "couch": couch,
        "gates": gates,
        "delay": delay,
        "ranges": ranges,
        "dwell": dwell,
        "clock": clock,
        "traces": traces,
        "stage": stage,
        "live": live,
        "origin": origin,
        "loss": loss,
    }
    _supply(case, seed, scaled)
    validate_case_schema(case, acceptance=True)
    return case


def build_six_regimes() -> list[tuple[str, str, dict[str, np.ndarray]]]:
    specs = [
        ("regime_1_drift_wedge", "r1_a", dict(
            seed=101, tree_type="1-2-4", n_spots_per_pass=15, n_gates=5,
            wedge_slope_hu=275.0, wedge_center_hu=165.0, mobile_hetero_hu=100.0,
            target_z_range=(55, 61), distal_z_range=(64, 70), entrance_z_range=(12, 28),
            breath_amp_p0=7.8, breath_amp_p12=8.8, drift_p0_scale=2.85, drift_p12_scale=3.1, phase_spread=0.078,
            dwell_ms=110.0, origin_step_ms=3850.0, pass_gap_ms=5600.0,
            loss_base=0.69, loss_slope=1.15, range_offsets=(-6.0, -3.5, -1.5, 0.5, 2.5, 5.0),
            delay_pattern="monotone", asymmetry=0.8,
        )),
        ("regime_1_drift_wedge", "r1_b", dict(
            seed=102, tree_type="1-2-4", n_spots_per_pass=15, n_gates=5,
            wedge_slope_hu=-280.0, wedge_center_hu=175.0, mobile_hetero_hu=-100.0,
            target_z_range=(55, 61), distal_z_range=(64, 70), entrance_z_range=(12, 28),
            breath_amp_p0=8.0, breath_amp_p12=9.0, drift_p0_scale=2.85, drift_p12_scale=3.2, phase_spread=0.078,
            dwell_ms=115.0, origin_step_ms=3850.0, pass_gap_ms=5600.0,
            loss_base=0.69, loss_slope=1.15, range_offsets=(-6.0, -3.5, -1.5, 0.5, 2.5, 5.0),
            delay_pattern="monotone", asymmetry=0.75,
        )),
        ("regime_2_phase_delay", "r2_a", dict(
            seed=201, tree_type="1-2-3", n_spots_per_pass=16, n_gates=5,
            wedge_slope_hu=220.0, wedge_center_hu=145.0, mobile_hetero_hu=125.0,
            target_z_range=(55, 61), distal_z_range=(64, 70), entrance_z_range=(12, 28),
            breath_amp_p0=9.0, breath_amp_p12=10.0, drift_p0_scale=2.55, drift_p12_scale=2.4, phase_spread=0.082,
            dwell_ms=150.0, origin_step_ms=3900.0, pass_gap_ms=6000.0,
            loss_base=0.69, loss_slope=1.13, range_offsets=(-6.0, -3.5, -1.5, 0.5, 2.5, 5.0),
            delay_pattern="nonmonotone", asymmetry=1.05,
        )),
        ("regime_2_phase_delay", "r2_b", dict(
            seed=202, tree_type="1-2-3", n_spots_per_pass=16, n_gates=5,
            wedge_slope_hu=-225.0, wedge_center_hu=155.0, mobile_hetero_hu=115.0,
            target_z_range=(55, 61), distal_z_range=(64, 70), entrance_z_range=(12, 28),
            breath_amp_p0=9.2, breath_amp_p12=10.2, drift_p0_scale=2.55, drift_p12_scale=2.5, phase_spread=0.082,
            dwell_ms=155.0, origin_step_ms=3900.0, pass_gap_ms=6000.0,
            loss_base=0.69, loss_slope=1.13, range_offsets=(-6.0, -3.5, -1.5, 0.5, 2.5, 5.0),
            delay_pattern="nonmonotone", asymmetry=1.10,
        )),
        ("regime_3_thermal_bottleneck", "r3_a", dict(
            seed=301, tree_type="1-2-4", n_spots_per_pass=15, n_gates=5,
            wedge_slope_hu=220.0, wedge_center_hu=150.0, mobile_hetero_hu=85.0,
            target_z_range=(55, 61), distal_z_range=(64, 70), entrance_z_range=(12, 28),
            breath_amp_p0=7.5, breath_amp_p12=8.5, drift_p0_scale=2.75, drift_p12_scale=2.7, phase_spread=0.074,
            dwell_ms=90.0, origin_step_ms=3620.0, pass_gap_ms=4200.0,
            loss_base=0.71, loss_slope=1.28, range_offsets=(-6.0, -3.5, -1.5, 0.5, 2.5, 5.0),
            delay_pattern="monotone", asymmetry=0.8,
        )),
        ("regime_3_thermal_bottleneck", "r3_b", dict(
            seed=302, tree_type="1-2-4", n_spots_per_pass=15, n_gates=5,
            wedge_slope_hu=-210.0, wedge_center_hu=160.0, mobile_hetero_hu=-90.0,
            target_z_range=(55, 61), distal_z_range=(64, 70), entrance_z_range=(12, 28),
            breath_amp_p0=7.7, breath_amp_p12=8.7, drift_p0_scale=2.70, drift_p12_scale=2.7, phase_spread=0.074,
            dwell_ms=95.0, origin_step_ms=3620.0, pass_gap_ms=4200.0,
            loss_base=0.71, loss_slope=1.28, range_offsets=(-6.0, -3.5, -1.5, 0.5, 2.5, 5.0),
            delay_pattern="reverse", asymmetry=0.8,
        )),
        ("regime_4_distal_oar", "r4_a", dict(
            seed=401, tree_type="1-3-6", n_spots_per_pass=15, n_gates=4,
            wedge_slope_hu=235.0, wedge_center_hu=155.0, mobile_hetero_hu=155.0,
            target_z_range=(55, 61), distal_z_range=(64, 70), entrance_z_range=(12, 28),
            breath_amp_p0=7.8, breath_amp_p12=9.0, drift_p0_scale=2.95, drift_p12_scale=3.0, phase_spread=0.078,
            dwell_ms=100.0, origin_step_ms=3850.0, pass_gap_ms=5600.0,
            loss_base=0.70, loss_slope=1.18, range_offsets=(-6.0, -3.5, -1.5, 0.5, 2.5, 5.0),
            delay_pattern="nonmonotone", asymmetry=0.85,
        )),
        ("regime_4_distal_oar", "r4_b", dict(
            seed=402, tree_type="1-3-6", n_spots_per_pass=15, n_gates=4,
            wedge_slope_hu=-240.0, wedge_center_hu=170.0, mobile_hetero_hu=-150.0,
            target_z_range=(55, 61), distal_z_range=(64, 70), entrance_z_range=(12, 28),
            breath_amp_p0=8.0, breath_amp_p12=9.2, drift_p0_scale=2.95, drift_p12_scale=3.1, phase_spread=0.078,
            dwell_ms=105.0, origin_step_ms=3850.0, pass_gap_ms=5600.0,
            loss_base=0.70, loss_slope=1.18, range_offsets=(-6.0, -3.5, -1.5, 0.5, 2.5, 5.0),
            delay_pattern="monotone", asymmetry=0.8,
        )),
        ("regime_5_amp_surge", "r5_a", dict(
            seed=501, tree_type="1-2-6", n_spots_per_pass=15, n_gates=5,
            wedge_slope_hu=250.0, wedge_center_hu=150.0, mobile_hetero_hu=115.0,
            target_z_range=(53, 59), distal_z_range=(62, 68), entrance_z_range=(10, 26),
            breath_amp_p0=6.8, breath_amp_p12=11.0, drift_p0_scale=3.05, drift_p12_scale=3.3, phase_spread=0.080,
            dwell_ms=120.0, origin_step_ms=3800.0, pass_gap_ms=5400.0,
            loss_base=0.70, loss_slope=1.17, range_offsets=(-6.0, -3.5, -1.5, 0.5, 2.5, 5.0),
            delay_pattern="nonmonotone", asymmetry=0.95,
        )),
        ("regime_5_amp_surge", "r5_b", dict(
            seed=502, tree_type="1-2-6", n_spots_per_pass=15, n_gates=5,
            wedge_slope_hu=-250.0, wedge_center_hu=165.0, mobile_hetero_hu=-120.0,
            target_z_range=(53, 59), distal_z_range=(62, 68), entrance_z_range=(10, 26),
            breath_amp_p0=7.0, breath_amp_p12=11.2, drift_p0_scale=3.05, drift_p12_scale=3.2, phase_spread=0.080,
            dwell_ms=125.0, origin_step_ms=3800.0, pass_gap_ms=5400.0,
            loss_base=0.70, loss_slope=1.17, range_offsets=(-6.0, -3.5, -1.5, 0.5, 2.5, 5.0),
            delay_pattern="reverse", asymmetry=0.95,
        )),
        ("regime_6_compound", "r6_a", dict(
            seed=601, tree_type="1-3-6", n_spots_per_pass=15, n_gates=4,
            wedge_slope_hu=275.0, wedge_center_hu=220.0, mobile_hetero_hu=140.0,
            target_z_range=(55, 61), distal_z_range=(64, 70), entrance_z_range=(14, 30),
            breath_amp_p0=8.0, breath_amp_p12=9.4, drift_p0_scale=2.95, drift_p12_scale=3.1, phase_spread=0.078,
            dwell_ms=125.0, origin_step_ms=3700.0, pass_gap_ms=4800.0,
            loss_base=0.70, loss_slope=1.22, range_offsets=(-6.0, -3.5, -1.5, 0.5, 2.5, 5.0),
            delay_pattern="nonmonotone", asymmetry=0.9,
        )),
        ("regime_6_compound", "r6_b", dict(
            seed=602, tree_type="1-2-6", n_spots_per_pass=15, n_gates=5,
            wedge_slope_hu=-270.0, wedge_center_hu=215.0, mobile_hetero_hu=-135.0,
            target_z_range=(55, 61), distal_z_range=(64, 70), entrance_z_range=(14, 30),
            breath_amp_p0=8.2, breath_amp_p12=9.6, drift_p0_scale=2.95, drift_p12_scale=3.1, phase_spread=0.078,
            dwell_ms=130.0, origin_step_ms=3700.0, pass_gap_ms=4800.0,
            loss_base=0.70, loss_slope=1.22, range_offsets=(-6.0, -3.5, -1.5, 0.5, 2.5, 5.0),
            delay_pattern="monotone", asymmetry=0.9,
        )),
    ]
    return [(reg, name, _build_phantom(scaled=False, **kw)) for reg, name, kw in specs]


def build_edge_clamping_probe() -> dict[str, np.ndarray]:
    """Tests CT edge clamping (X outside [-40,+40]), z=1,33,36,98, extreme HU clamping, dwell=0, exact knots, and ties."""
    rng = np.random.default_rng(9001)
    hu = rng.integers(-1200, 1700, size=(41, 31, 100), dtype=np.int32)
    # Distinct edge values to verify clamping vs wrapping
    hu[0, :, :35] = 950
    hu[40, :, :35] = -750
    vox = np.array([
        [-40, -30, 1],
        [40, 30, 33],
        [-40, 0, 36],
        [40, 10, 62],
        [-38, -2, 68],
        [38, 4, 78],
        [0, 0, 98],
        [-2, 2, 20],
        [0, 0, 58],
    ], dtype=np.int64)
    lab = np.array([2, 2, 0, 0, 0, 1, 1, 2, 0], dtype=np.int64)
    # Deliberate ties in gates, delay, ranges!
    case = {
        "hu": hu,
        "vox": vox,
        "lab": lab,
        "couch": np.array([[-42.0, 0.0], [41.5, 8.0], [0.0, 0.0]], dtype=np.float64),
        "gates": np.array([[0.0, 0.0, 1600.0], [200.0, 1400.0, 1400.0], [0.0, 1000.0, 1800.0]], dtype=np.float64),
        "delay": np.array([[0.0, 100.0, 100.0], [50.0, 50.0, 200.0], [0.0, 200.0, 200.0]], dtype=np.float64),
        "ranges": np.array([[60.0, 60.0, 74.0], [58.0, 66.0, 66.0], [56.0, 62.0, 70.0]], dtype=np.float64),
        "dwell": np.array([0.0, 400.0, 0.0], dtype=np.float64),
        "clock": np.array([0.0, 400.0, 1000.0, 1600.0, 2000.0], dtype=np.float64),
        "traces": np.array([
            [[-14.5, -6.0, 4.0, -12.0, -15.0], [13.5, 2.0, -8.0, 14.0, 16.0], [-5.0, 11.0, -3.0, 7.0, -9.0]],
            [[12.0, -11.0, 9.0, 15.0, -14.0], [-13.0, 15.0, -4.0, -12.5, 10.0], [8.0, -6.0, 12.0, -4.0, 6.0]],
        ], dtype=np.float64),
        "stage": np.array([0, 0, 0], dtype=np.int64),
        "live": np.ones((2, 3), dtype=np.int64),
        "origin": np.array([0.0, 2000.0, 4000.0], dtype=np.float64),
        "loss": np.array([[0.5, 0.7, 0.9], [0.6, 0.8, 0.4], [0.5, 0.5, 0.5]], dtype=np.float64),
    }
    case.update(beta=case["loss"]*.13,fill=np.array([8,0,0]),capacity=np.array([8]))
    validate_case_schema(case, acceptance=False)
    return case


def build_wedge_simpson_counterfactual_probe() -> dict[str, np.ndarray]:
    """Tests steep fixed wedge, non-unit volume factor (z-gradient), sharp Simpson inflection, and live==0 counterfactual columns."""
    x_vals = -40 + 2 * np.arange(41)
    z_vals = np.arange(100)
    hu = np.zeros((41, 31, 100), dtype=np.int32)
    # Steep fixed wedge in z=0..34
    for iz in range(35):
        hu[:, :, iz] = np.clip(np.round(150.0 + 380.0 * (x_vals[:, None] / 20.0)), -950, 1400).astype(np.int32)
    # Strong mobile z-gradient so (D(z+1)-D(z-1))/2 != rsp(z) and != 1.0
    for iz in range(35, 100):
        hu[:, :, iz] = np.clip(int(-300 + 24 * (iz - 35)), -900, 1350)

    vox = np.array([
        [-6, 0, 18], [4, 2, 32],
        [-6, 0, 52], [0, 0, 58], [6, -2, 62],
        [-4, 0, 72], [4, 2, 76],
    ], dtype=np.int64)
    lab = np.array([2, 2, 0, 0, 0, 1, 1], dtype=np.int64)

    # Non-linear piecewise trace with sharp V-inflection right at exposure midpoint (t0 + 200 ms)
    clock = np.array([0.0, 200.0, 400.0, 600.0, 800.0, 1000.0], dtype=np.float64)
    traces = np.array([
        [[0.0, 10.0, 0.0, 12.0, -4.0, 2.0], [2.0, -8.0, 10.0, -6.0, 8.0, 0.0], [1.0, 9.0, -7.0, 5.0, -3.0, 4.0]],
        [[-2.0, 8.0, -6.0, 10.0, 2.0, -4.0], [-4.0, 12.0, -10.0, 6.0, -2.0, 5.0], [6.0, -10.0, 8.0, -8.0, 10.0, -2.0]],
    ], dtype=np.float64)
    # 2 stages: slot 0 shared, slot 1 live only for s=0 (s=1 counterfactual!), slot 2 live only for s=1 (s=0 counterfactual!)
    case = {
        "hu": hu,
        "vox": vox,
        "lab": lab,
        "couch": np.array([[0.0, 0.0], [-4.0, 0.0], [4.0, 2.0]], dtype=np.float64),
        "gates": np.array([[0.0, 300.0], [100.0, 400.0], [50.0, 350.0]], dtype=np.float64),
        "delay": np.array([[0.0, 100.0], [50.0, 150.0], [50.0, 100.0]], dtype=np.float64),
        "ranges": np.array([[58.0, 66.0], [56.0, 64.0], [60.0, 68.0]], dtype=np.float64),
        "dwell": np.array([400.0, 400.0, 400.0], dtype=np.float64),
        "clock": clock,
        "traces": traces,
        "stage": np.array([0, 1, 1], dtype=np.int64),
        "live": np.array([[1, 1, 0], [1, 0, 1]], dtype=np.int64),
        "origin": np.array([0.0, 1200.0, 1200.0], dtype=np.float64),
        "loss": np.array([[0.8, 0.5], [0.9, 0.6], [0.7, 0.4]], dtype=np.float64),
    }
    case.update(beta=case["loss"]*.13,fill=np.array([8,0,0]),capacity=np.array([8]))
    validate_case_schema(case, acceptance=False)
    return case


def build_thermal_high_beta_probe() -> dict[str, np.ndarray]:
    """Small 3-pass probe with high beta (up to 0.35), asymmetric origins, and multi-pass fills."""
    rng = np.random.default_rng(9003)
    hu = np.full((41, 31, 100), 40, dtype=np.int32)
    hu[:, :, :35] = np.clip(40 + np.round(120.0 * ((-40 + 2 * np.arange(41))[:, None, None] / 40.0)), -900, 1200).astype(np.int32)
    vox = np.array([
        [-4, 0, 16], [4, 0, 24],
        [-4, 0, 56], [0, 0, 58], [4, 0, 60],
        [-2, 0, 68], [2, 0, 72],
    ], dtype=np.int64)
    lab = np.array([2, 2, 0, 0, 0, 1, 1], dtype=np.int64)
    clock = np.array([0.0, 500.0, 1000.0, 1500.0], dtype=np.float64)
    # 3 stages: slot 0 (s=0,1), slot 1 (s=0), slot 2 (s=1), slot 3 (s=0), slot 4 (s=1)
    traces = rng.uniform(-6.0, 6.0, size=(2, 5, 4)).astype(np.float64)
    case = {
        "hu": hu,
        "vox": vox,
        "lab": lab,
        "couch": np.array([[0.0, 0.0], [-4.0, 0.0], [4.0, 0.0], [0.0, 2.0], [0.0, -2.0]], dtype=np.float64),
        "gates": np.array([[100.0, 600.0], [150.0, 700.0], [120.0, 650.0], [80.0, 550.0], [90.0, 580.0]], dtype=np.float64),
        "delay": np.array([[50.0, 180.0], [60.0, 140.0], [40.0, 190.0], [70.0, 160.0], [55.0, 150.0]], dtype=np.float64),
        "ranges": np.array([[58.0, 64.0], [56.0, 62.0], [58.0, 65.0], [57.0, 63.0], [59.0, 64.0]], dtype=np.float64),
        "dwell": np.array([120.0, 150.0, 100.0, 80.0, 110.0], dtype=np.float64),
        "clock": clock,
        "traces": traces,
        "stage": np.array([0, 1, 1, 2, 2], dtype=np.int64),
        "live": np.array([[1, 1, 0, 1, 0], [1, 0, 1, 0, 1]], dtype=np.int64),
        "origin": np.array([0.0, 2000.0, 2500.0, 4200.0, 5000.0], dtype=np.float64),
        "loss": np.array([[1.2, 0.7], [1.4, 0.8], [1.1, 0.6], [1.3, 0.75], [1.25, 0.65]], dtype=np.float64),
        "beta": np.array([[0.35, 0.15], [0.32, 0.20], [0.30, 0.18], [0.34, 0.12], [0.28, 0.22]], dtype=np.float64),
        "fill": np.array([6, 5, 6, 4, 5], dtype=np.int64),
        "capacity": np.array([10], dtype=np.int64),
    }
    validate_case_schema(case, acceptance=True)
    return case


def build_scaled_optimizer_probe() -> dict[str, np.ndarray]:
    """Fresh multi-pass case (distinct seed 905) for the 2.5x scaled optimizer integration probe."""
    return _build_phantom(
        seed=905, scaled=True, tree_type="1-2-4", n_spots_per_pass=15, n_gates=4,
        wedge_slope_hu=210.0, wedge_center_hu=140.0, mobile_hetero_hu=90.0,
        target_z_range=(55, 61), distal_z_range=(64, 70), entrance_z_range=(12, 28),
        breath_amp_p0=6.5, breath_amp_p12=7.5, drift_p0_scale=2.2, drift_p12_scale=2.6, phase_spread=0.065,
        dwell_ms=100.0, origin_step_ms=3900.0, pass_gap_ms=5500.0,
        loss_base=0.68, loss_slope=1.10, range_offsets=(-5.5, -3.0, -1.0, 1.0, 3.0, 5.5),
        delay_pattern="monotone", asymmetry=0.8,
    )
