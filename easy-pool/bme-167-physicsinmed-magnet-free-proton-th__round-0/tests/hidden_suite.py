"""Independent deterministic hidden workload generator (3 edge audits + 12 acceptance cases across 6 regimes)."""
import numpy as np
from ref_engine import HU_TO_RSP_REF, validate_case_contract


def _make_hu_volume(mode, strength=1.0, flip_x=1.0):
    hu = np.zeros((41, 31, 100), dtype=np.int32)
    xs = (-40.0 + 2.0 * np.arange(41)) * flip_x
    ys = -30.0 + 2.0 * np.arange(31)
    zs = np.arange(100, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys, indexing="ij")

    if mode == "steep_wedge":
        ramp = np.clip((X + 4.0) / 18.0, 0.0, 1.0)
        for k in range(3, 33):
            hu[:, :, k] = np.rint((-150.0 + 950.0 * ramp) * strength).astype(np.int32)
        hu[:, :, 35:] = np.rint(
            30.0 + 55.0 * np.sin(X[:, :, None] / 10.0) * np.cos(Y[:, :, None] / 10.0)
        ).astype(np.int32)
    elif mode == "rib_notch":
        rib = 0.5 + 0.5 * np.tanh(2.8 * np.sin(2.0 * np.pi * (X + 3.0) / 16.0))
        for k in range(5, 30):
            hu[:, :, k] = np.rint((-180.0 + 820.0 * rib) * strength).astype(np.int32)
        hu[:, :, 35:] = 25
    elif mode == "curved_liver_het":
        for k in range(4, 32):
            hu[:, :, k] = np.rint(280.0 * np.tanh((X - 1.0) / 8.0) * strength).astype(np.int32)
        Z = zs[None, None, 35:]
        het = (
            45.0
            + 300.0 * np.exp(-((X[:, :, None] - 4.0) ** 2 + (Y[:, :, None] + 2.0) ** 2 + (Z - 58.0) ** 2) / 48.0)
            - 250.0 * np.exp(-((X[:, :, None] + 6.0) ** 2 + (Y[:, :, None] - 4.0) ** 2 + (Z - 64.0) ** 2) / 45.0)
        )
        hu[:, :, 35:] = np.rint(het).astype(np.int32)
    elif mode == "bimodal_bolus":
        step = np.clip((X + 0.35 * Y + 10.0) / 20.0, 0.0, 1.0)
        for k in range(4, 32):
            hu[:, :, k] = np.rint((-220.0 + 900.0 * step) * strength).astype(np.int32)
        hu[:, :, 35:] = np.rint(35.0 + 80.0 * np.cos(X[:, :, None] / 9.0)).astype(np.int32)
    elif mode == "dwell_wedge":
        slope = np.clip((X + 12.0) / 24.0, 0.0, 1.0)
        for k in range(4, 32):
            hu[:, :, k] = np.rint((-160.0 + 820.0 * slope) * strength).astype(np.int32)
        hu[:, :, 35:] = 25
    else:  # compound_2d
        w2d = 0.55 * np.tanh((X + 0.4 * Y) / 9.0) + 0.45 * np.sin(X / 6.5) * np.cos(Y / 8.5)
        for k in range(4, 32):
            hu[:, :, k] = np.rint((90.0 + 560.0 * w2d) * strength).astype(np.int32)
        Z = zs[None, None, 35:]
        het = 30.0 + 210.0 * np.sin((X[:, :, None] + Z) / 10.0) * np.cos(Y[:, :, None] / 10.0)
        hu[:, :, 35:] = np.rint(het).astype(np.int32)
    return hu


def _exact_wed(rsp, x_mm, y_mm, z_mm, dx=0.0):
    ix = int(round((x_mm + 40.0) / 2.0))
    iy = int(round((y_mm + 30.0) / 2.0))
    X = float(x_mm) + dx if z_mm >= 35 else float(x_mm)
    u = np.clip((X + 40.0) / 2.0, 0.0, 40.0)
    i0 = int(np.floor(u))
    i1 = min(i0 + 1, 40)
    fr = u - i0
    w_fix = (1.0 - fr) * np.sum(rsp[i0, iy, :35]) + fr * np.sum(rsp[i1, iy, :35])
    if z_mm <= 34:
        return float(np.sum(rsp[ix, iy, :z_mm + 1]))
    return float(w_fix + np.sum(rsp[ix, iy, 35:z_mm + 1]))


def build_edge_audit_cases():
    """Three adversarial unit/boundary physics audit cases covering all CONTRACT.md edge rules."""
    cases = []

    # Edge 1: Tied gates/ranges, exact start=0 and end=clock[-1], minimal L=2, grid corner [40, 30, 98]
    rng1 = np.random.default_rng(7001)
    hu1 = np.zeros((41, 31, 100), dtype=np.int32)
    hu1[:, :, :35] = np.linspace(-300, 500, 41, dtype=np.int32)[:, None, None]
    vox1 = np.array([[-40, -30, 1], [0, 0, 32], [-6, 4, 58], [6, -4, 72], [40, 30, 98]], dtype=np.int32)
    lab1 = np.array([2, 2, 0, 0, 1], dtype=np.int32)
    case1 = dict(
        hu=hu1, vox=vox1, lab=lab1,
        couch=np.array([[0.0, 0.0], [4.0, -2.0], [4.0, -2.0]], dtype=np.float64),
        gates=np.array([[0.0, 0.0, 500.0], [100.0, 100.0, 400.0], [0.0, 200.0, 200.0]], dtype=np.float64),
        delay=np.array([[0.0, 0.0, 200.0], [50.0, 50.0, 100.0], [0.0, 500.0, 500.0]], dtype=np.float64),
        ranges=np.array([[60.0, 60.0, 75.0], [55.0, 70.0, 70.0], [62.0, 62.0, 62.0]], dtype=np.float64),
        dwell=np.array([300.0, 500.0, 300.0], dtype=np.float64),
        clock=np.array([0.0, 1000.0], dtype=np.float64),
        traces=rng1.uniform(-9.0, 9.0, size=(3, 3, 2)),
    )
    validate_case_contract(case1)
    cases.append(("edge_ties_knots", case1))

    # Edge 2: Extreme HU clamping (below -1002.8 & above +1410.21), sharp air/bone step (RSP vs HU interp),
    # nearest-edge extension when X = x + dx exits [-40, +40], and strongly varying mobile volume factor
    hu2 = np.zeros((41, 31, 100), dtype=np.int32)
    hu2[0::2, :, :35] = -1200
    hu2[1::2, :, :35] = 1800
    hu2[:, :, 35::2] = -400
    hu2[:, :, 36::2] = 950
    vox2 = np.array([
        [-40, -30, 1], [-38, 28, 33], [40, 30, 20],
        [-40, 0, 37], [0, 0, 56], [2, 2, 57], [40, -28, 76], [38, 30, 98],
    ], dtype=np.int32)
    lab2 = np.array([2, 2, 2, 0, 0, 0, 1, 1], dtype=np.int32)
    clock2 = np.array([0.0, 120.0, 350.0, 900.0, 1500.0], dtype=np.float64)
    traces2 = np.array([
        [[-11.3, 1.7, 13.4, -7.2, 8.9], [14.5, -12.1, 0.3, 9.8, -14.2]],
        [[5.1, -9.4, 2.6, 12.7, -3.5], [-8.8, 11.2, -13.9, 4.4, 7.6]],
    ], dtype=np.float64)
    case2 = dict(
        hu=hu2, vox=vox2, lab=lab2,
        couch=np.array([[-38.5, 0.5], [39.2, -27.3]], dtype=np.float64),
        gates=np.array([[10.0, 400.0], [0.0, 750.0]], dtype=np.float64),
        delay=np.array([[25.0, 190.0], [0.0, 310.0]], dtype=np.float64),
        ranges=np.array([[48.5, 92.3], [35.0, 115.7]], dtype=np.float64),
        dwell=np.array([180.0, 440.0], dtype=np.float64),
        clock=clock2,
        traces=traces2,
    )
    validate_case_contract(case2)
    cases.append(("edge_wedge_clamp_vol", case2))

    # Edge 3: Extreme beam.dat clamping (z_eval < 0 and > 359) + rapid non-linear trace during long dwell
    hu3 = np.full((41, 31, 100), 150, dtype=np.int32)
    hu3[:, :, :35] = np.where((np.arange(41)[:, None, None] > 20), 600, -250)
    vox3 = np.array([
        [0, 0, 2], [-10, 10, 30], [-4, 0, 44], [0, 0, 62], [8, -6, 80], [0, 0, 98],
    ], dtype=np.int32)
    lab3 = np.array([2, 2, 0, 0, 1, 1], dtype=np.int32)
    clock3 = np.array([0.0, 200.0, 400.0, 600.0, 800.0, 1000.0], dtype=np.float64)
    traces3 = np.array([
        [[0.0, 11.5, 0.0, -9.5, 2.0, 6.0], [5.0, -7.0, 9.0, -8.0, 10.0, -5.0]],
        [[-4.0, 8.0, -6.0, 7.0, -3.0, 9.0], [2.0, 12.0, -10.0, 11.0, -6.0, 3.0]],
    ], dtype=np.float64)
    case3 = dict(
        hu=hu3, vox=vox3, lab=lab3,
        couch=np.array([[1.5, -0.5], [-5.5, 3.5]], dtype=np.float64),
        gates=np.array([[0.0, 200.0], [100.0, 400.0]], dtype=np.float64),
        delay=np.array([[0.0, 100.0], [50.0, 100.0]], dtype=np.float64),
        ranges=np.array([[220.0, -200.0], [65.0, 390.0]], dtype=np.float64),
        dwell=np.array([400.0, 400.0], dtype=np.float64),
        clock=clock3,
        traces=traces3,
    )
    validate_case_contract(case3)
    cases.append(("edge_beam_clamp_simpson", case3))

    return cases


REGIME_SPECS = [
    ("R1_steep_wedge_pullback", 0, 0, "R1_wedge_pos", 302600),
    ("R1_steep_wedge_pullback", 0, 1, "R1_wedge_neg", 302617),
    ("R2_latency_phase_trap", 1, 0, "R2_delay_bimodal_a", 302700),
    ("R2_latency_phase_trap", 1, 1, "R2_delay_bimodal_b", 302717),
    ("R3_curved_oar_heterogeneous", 2, 0, "R3_dome_oar_het_a", 302800),
    ("R3_curved_oar_heterogeneous", 2, 1, "R3_saddle_oar_het_b", 302817),
    ("R4_nominal_decoy_drift", 3, 0, "R4_cough_drift_a", 302900),
    ("R4_nominal_decoy_drift", 3, 1, "R4_asymmetric_drift_b", 302917),
    ("R5_dwell_blur_kinematic_shift", 4, 0, "R5_long_dwell_a", 303000),
    ("R5_dwell_blur_kinematic_shift", 4, 1, "R5_long_dwell_b", 303017),
    ("R6_compound_high_dim_stress", 5, 0, "R6_compound_scale_a", 303100),
    ("R6_compound_high_dim_stress", 5, 1, "R6_compound_scale_b", 303117),
]


def generate_acceptance_case(regime_id, variant, seed):
    rng = np.random.default_rng(seed)
    flip_x = 1.0 if variant == 0 else -1.0

    if regime_id == 0:  # R1: Steep wedge pullback + amplitude uncertainty
        hu = _make_hu_volume("steep_wedge", strength=1.0 + 0.08 * variant, flip_x=flip_x)
        tx = np.arange(-12, 14, 4)
        ty = np.arange(-10, 12, 4)
        tz = np.array([50, 54, 58, 62, 66]) + 2 * variant
        distal_dz = np.array([4, 6, 7])
        ent_z = np.array([12])
        S, G, R, L = 5, 5, 7, 81
        dwell_val = 45.0 + 15.0 * variant
    elif regime_id == 1:  # R2: Latency phase trap (delay-gate-range coupling)
        hu = _make_hu_volume("rib_notch", strength=0.52 + 0.05 * variant, flip_x=flip_x)
        tx = np.arange(-12, 14, 4)
        ty = np.arange(-10, 12, 4)
        tz = np.array([50, 54, 58, 62, 66]) + 2 * variant
        distal_dz = np.array([4, 6, 7])
        ent_z = np.array([12])
        S, G, R, L = 5, 5, 7, 101
        dwell_val = 50.0 + 15.0 * variant
    elif regime_id == 2:  # R3: Curved distal OAR + heterogeneous liver
        hu = _make_hu_volume("curved_liver_het", strength=1.0 + 0.08 * variant, flip_x=flip_x)
        tx = np.arange(-12, 14, 4)
        ty = np.arange(-10, 12, 4)
        tz = np.array([50, 54, 58, 62, 66]) + 2 * variant
        distal_dz = np.array([4, 6, 7])
        ent_z = np.array([14])
        S, G, R, L = 5, 5, 7, 81
        dwell_val = 45.0 + 10.0 * variant
    elif regime_id == 3:  # R4: Nominal decoy + irregular bimodal drift & cough
        hu = _make_hu_volume("bimodal_bolus", strength=0.98 + 0.08 * variant, flip_x=flip_x)
        tx = np.arange(-12, 14, 4)
        ty = np.arange(-10, 12, 4)
        tz = np.array([52, 56, 60, 64, 68]) - 2 * variant
        distal_dz = np.array([4, 6, 7])
        ent_z = np.array([12])
        S, G, R, L = 6, 5, 7, 97
        dwell_val = 60.0 + 15.0 * variant
    elif regime_id == 4:  # R5: Long dwell blur + kinematic-shift slot cooperation
        hu = _make_hu_volume("dwell_wedge", strength=0.92 + 0.10 * variant, flip_x=flip_x)
        tx = np.arange(-12, 14, 4)
        ty = np.arange(-10, 12, 4)
        tz = np.array([50, 54, 58, 62, 66]) + 2 * variant
        distal_dz = np.array([4, 6, 7])
        ent_z = np.array([10])
        S, G, R, L = 5, 5, 7, 121
        dwell_val = 260.0 + 40.0 * variant
    else:  # R6: Compound high-dim stress
        hu = _make_hu_volume("compound_2d", strength=0.85 + 0.08 * variant, flip_x=flip_x)
        tx = np.arange(-12, 14, 4)
        ty = np.arange(-10, 12, 4)
        tz = np.array([50, 54, 58, 62, 66]) + 2 * variant
        distal_dz = np.array([4, 6, 7])
        ent_z = np.array([12])
        S, G, R, L = 6, 5, 7, 129
        dwell_val = 120.0 + 30.0 * variant

    T_max = 4000.0
    vox_list, lab_list = [], []
    z_back_map = {}
    for x in tx:
        for y in ty:
            if regime_id in (2, 5):
                z_shift = int(round((3.0 if variant == 0 else -2.0) * np.cos(x / 8.0) - 2.0 * (y / 10.0) ** 2))
            else:
                z_shift = 0
            z_loc = tz + z_shift
            z_back_map[(int(x), int(y))] = int(np.max(z_loc))
            for z in z_loc:
                vox_list.append([int(x), int(y), int(z)])
                lab_list.append(0)
            for dz in distal_dz:
                vox_list.append([int(x), int(y), int(np.max(z_loc) + dz)])
                lab_list.append(1)
            for ez in ent_z:
                vox_list.append([int(x), int(y), int(ez)])
                lab_list.append(2)

    vox = np.array(vox_list, dtype=np.int32)
    lab = np.array(lab_list, dtype=np.int32)

    # Staggered overlapping couch grid: N = 63 slots (K = 63*5*7 = 2205 <= 2500)
    cx1 = np.linspace(tx[0] - 1.0, tx[-1] + 1.0, 7)
    cy1 = np.linspace(ty[0], ty[-1], 5)
    cx2 = np.linspace(tx[0] + 0.5, tx[-1] - 0.5, 7)
    cy2 = np.linspace(ty[0] + 1.5, ty[-1] - 1.5, 4)
    couch_list = [[cx, cy] for cx in cx1 for cy in cy1] + [[cx, cy] for cx in cx2 for cy in cy2]
    couch = np.array(couch_list, dtype=np.float64)
    N = couch.shape[0]

    clock = np.linspace(0.0, T_max, L)
    dwell = np.full(N, dwell_val, dtype=np.float64)
    traces = np.zeros((S, N, L), dtype=np.float64)
    gates = np.zeros((N, G), dtype=np.float64)
    delay = np.zeros((N, R), dtype=np.float64)
    ranges = np.zeros((N, R), dtype=np.float64)
    rsp = np.interp(hu.astype(np.float64) + 1000.0, HU_TO_RSP_REF[:, 0], HU_TO_RSP_REF[:, 1])

    for i in range(N):
        if regime_id == 4:
            dx_good = 3.5 if (i % 2 == 0) else -3.5
            dx_alt = dx_good + (2.5 if (i % 3 == 0) else -2.5)
            dx_trap = dx_good + 8.5 * flip_x
            couch[i, 0] += dx_good
        elif regime_id == 0:
            dx_good = -3.0 * flip_x + rng.uniform(-0.6, 0.6)
            dx_alt = dx_good + 2.5 * flip_x
            dx_trap = +4.5 * flip_x
            couch[i, 0] += dx_good
        else:
            dx_good = rng.uniform(-2.0, 2.0)
            dx_alt = dx_good + rng.choice([-2.8, 2.8])
            dx_trap = dx_good + 7.5 * flip_x
            couch[i, 0] += dx_good

        t_good = rng.uniform(750.0, 1550.0) if (i % 2 == 0) else rng.uniform(2250.0, 2950.0)
        t_alt = rng.uniform(1650.0, 2150.0)
        t_trap = rng.uniform(2250.0, 2950.0) if (i % 2 == 0) else rng.uniform(750.0, 1550.0)

        sig_good = 365.0 if regime_id in (1, 5) else 310.0
        w_good = np.exp(-0.5 * ((clock - t_good) / sig_good) ** 2)
        w_alt = np.exp(-0.5 * ((clock - t_alt) / 240.0) ** 2)
        w_trap = np.exp(-0.5 * ((clock - t_trap) / 240.0) ** 2)
        w_bg = np.clip(1.0 - w_good - w_alt - w_trap, 0.0, 1.0)
        w_sum = w_good + w_alt + w_trap + w_bg
        w_good, w_alt, w_trap, w_bg = w_good / w_sum, w_alt / w_sum, w_trap / w_sum, w_bg / w_sum

        period = rng.uniform(1600.0, 2400.0)
        m_sign = 1.0 if (i % 2 == 0) else -1.0
        for s in range(S):
            u_s = (s - (S - 1) / 2.0) / max(1.0, (S - 1) / 2.0)
            bg = dx_good + 7.5 * np.sin(2.0 * np.pi * clock / period + 0.6 * u_s) + 3.2 * u_s

            val_good = dx_good + 0.47 * m_sign * u_s
            val_alt = dx_alt - 0.90 * m_sign * u_s

            if regime_id == 0:
                val_trap = dx_trap + 0.05 * u_s
                traces[s, i] = w_good * val_good + w_alt * val_alt + w_trap * val_trap + w_bg * bg
            elif regime_id == 1:
                w_narrow = np.exp(-0.5 * ((clock - t_trap) / 55.0) ** 2)
                trap_wave = dx_good + 0.04 * u_s * w_narrow + 6.5 * u_s * (1.0 - w_narrow)
                traces[s, i] = w_good * val_good + w_alt * val_alt + w_trap * trap_wave + w_bg * bg
            elif regime_id == 2:
                val_trap = dx_trap + 0.06 * u_s
                traces[s, i] = w_good * val_good + w_alt * val_alt + w_trap * val_trap + w_bg * bg
            elif regime_id == 3:
                if s == 0:
                    bg0 = dx_good + 1.2 * np.sin(2.0 * np.pi * clock / period)
                    traces[s, i] = w_good * dx_good + w_alt * dx_alt + w_trap * dx_good + w_bg * bg0
                else:
                    sign = 1.0 if (s % 2 == 1) else -1.0
                    val_trap = dx_good + sign * (5.5 + 0.5 * s)
                    traces[s, i] = w_good * val_good + w_alt * val_alt + w_trap * val_trap + w_bg * bg
            elif regime_id == 4:
                val_trap = dx_trap + 0.05 * u_s
                fast_bg = dx_good + 7.0 * np.sin(2.0 * np.pi * clock / 750.0 + 0.5 * u_s) + 2.5 * u_s
                traces[s, i] = w_good * val_good + w_alt * val_alt + w_trap * val_trap + w_bg * fast_bg
            else:
                w_narrow = np.exp(-0.5 * ((clock - t_trap) / 60.0) ** 2)
                if s == 0:
                    trap_wave = dx_good
                else:
                    sign = 1.0 if (s % 2 == 1) else -1.0
                    trap_wave = dx_trap * w_narrow + (dx_good + sign * (5.0 + 0.4 * s)) * (1.0 - w_narrow)
                traces[s, i] = w_good * val_good + w_alt * val_alt + w_trap * trap_wave + w_bg * bg

        if regime_id in (1, 5):
            base_del = np.concatenate([
                np.linspace(40.0, 80.0, R // 2),
                np.linspace(320.0, 370.0, R - R // 2),
            ])
        else:
            base_del = np.linspace(35.0, 155.0, R) + rng.uniform(-5.0, 5.0, size=R)

        x_rest = float(couch[i, 0] - dx_good)
        y_rest = float(couch[i, 1])
        ix_t = tx[np.argmin(np.abs(tx - x_rest))]
        iy_t = ty[np.argmin(np.abs(ty - y_rest))]
        z_back = z_back_map[(int(ix_t), int(iy_t))]
        z_front = z_back - (tz[-1] - tz[0])

        wed_front = _exact_wed(rsp, ix_t, iy_t, z_front, dx=dx_good)
        wed_back = _exact_wed(rsp, ix_t, iy_t, z_back, dx=dx_good)

        r_vals = np.linspace(wed_front - 3.0, wed_back + 2.5, R)
        perm_r = rng.permutation(R)
        ranges[i] = r_vals[perm_r]
        delay[i] = base_del[perm_r]

        max_del = float(np.max(delay[i]))
        max_gate = T_max - max_del - dwell[i] - 5.0

        del_shallow = float(np.mean(base_del[:R // 2]))
        del_deep = float(np.mean(base_del[R // 2:]))
        mean_del = float(np.mean(base_del))
        g_good1 = np.clip(t_good - del_deep - 0.5 * dwell[i], 40.0, max_gate)
        g_good2 = np.clip(t_good - del_shallow - 0.5 * dwell[i], 40.0, max_gate)
        g_alt = np.clip(t_alt - mean_del - 0.5 * dwell[i], 40.0, max_gate)
        g_trap = np.clip(t_trap - mean_del - 0.5 * dwell[i], 40.0, max_gate)
        other_g = rng.uniform(40.0, max_gate, size=G - 4)
        g_all = np.concatenate([[g_good1, g_good2, g_alt, g_trap], other_g])
        rng.shuffle(g_all)
        gates[i] = g_all

    case = dict(
        hu=hu, vox=vox, lab=lab, couch=couch, gates=gates,
        delay=delay, ranges=ranges, dwell=dwell, clock=clock, traces=traces,
    )
    validate_case_contract(case)
    return case


def build_acceptance_suite():
    """Return the 12 independent hidden cases grouped across 6 distinct clinical/physical regimes."""
    suite = []
    for family, reg_id, var, name, seed in REGIME_SPECS:
        suite.append((family, name, generate_acceptance_case(reg_id, var, seed)))
    return suite
