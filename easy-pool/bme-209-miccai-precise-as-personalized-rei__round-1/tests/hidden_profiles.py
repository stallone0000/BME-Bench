"""Deterministic hidden clinical/physical scanner calibration profiles.

12 independent profiles grouped into 6 two-profile adversarial regimes:
  Regime 0 (P00, P01): thermal_slip       - Probe/site thermal load & contact-slip order coupling
  Regime 1 (P02, P03): serial_lag         - Serial processor lag, pipelining & zero-lag queueing
  Regime 2 (P04, P05): pop_minimax        - Polarized unobserved populations & minimax hedging
  Regime 3 (P06, P07): motion_interior    - Strong tilt, interior-peaked Bernstein strain & z-safety
  Regime 4 (P08, P09): overtime_cliff     - Asymmetric window drift, repositioning & overtime cliff
  Regime 5 (P10, P11): transformer_fusion - Multi-view nonlinear frozen-reader disambiguation
"""
import numpy as np

REGIME_NAMES = [
    "regime_0_thermal_slip",
    "regime_1_serial_lag",
    "regime_2_pop_minimax",
    "regime_3_motion_interior",
    "regime_4_overtime_cliff",
    "regime_5_transformer_fusion",
]

CALIBRATED_BUDGETS = np.array([
    [[0.336414, 0.049886, 0.899913, 45.270344],
     [0.306692, 0.052658, 0.899878, 44.768031],
     [0.344985, 0.049068, 0.895810, 45.243369]],
    [[0.250521, 0.055399, 0.941608, 36.513758],
     [0.252482, 0.055556, 0.941608, 36.699671],
     [0.258195, 0.052794, 0.933340, 36.862486]],
    [[0.142254, 0.045062, 0.857436, 43.439717],
     [0.132067, 0.045062, 0.859955, 41.092231],
     [0.146270, 0.045062, 0.859955, 43.133239]],
    [[0.169697, 0.045062, 0.821735, 38.210754],
     [0.188722, 0.045062, 0.821735, 41.718207],
     [0.190266, 0.045062, 0.818466, 41.361847]],
    [[0.133829, 0.046127, 0.892545, 25.738223],
     [0.134696, 0.045135, 0.892545, 25.712990],
     [0.141941, 0.045074, 0.891736, 25.823801]],
    [[0.232649, 0.049672, 0.879065, 34.450235],
     [0.238265, 0.045250, 0.879065, 37.767756],
     [0.245230, 0.045250, 0.872208, 37.691458]],
    [[0.204141, 0.348615, 0.896438, 41.275538],
     [0.203413, 0.304453, 0.896438, 41.706785],
     [0.206953, 0.336953, 0.891528, 41.358530]],
    [[0.170432, 0.107069, 0.878197, 41.473513],
     [0.159274, 0.106138, 0.878197, 40.622046],
     [0.156646, 0.101325, 0.870981, 40.783949]],
    [[0.095727, 0.049325, 0.904829, 23.657558],
     [0.100680, 0.047928, 0.906862, 23.770459],
     [0.101123, 0.048130, 0.906862, 23.755519]],
    [[0.096755, 0.046778, 0.903387, 24.931326],
     [0.092352, 0.049104, 0.903387, 24.975650],
     [0.095693, 0.047411, 0.901228, 25.084986]],
    [[0.129882, 0.048870, 0.901650, 28.189335],
     [0.130666, 0.047284, 0.901650, 27.596651],
     [0.137563, 0.047417, 0.901650, 28.194287]],
    [[0.134365, 0.045621, 0.880803, 28.385224],
     [0.139056, 0.046788, 0.880803, 28.953377],
     [0.142714, 0.045294, 0.876489, 28.991315]],
], dtype=np.float64)


def _norm_last(arr):
    arr = np.maximum(arr, 1e-4)
    return arr / arr.sum(axis=-1, keepdims=True)


def _make_bank(rng, variant=0):
    bank = np.full((4, 5, 40), 0.5, dtype=np.float32)
    if variant == 0:
        amps = [
            [0.72, 0.72, 0.72, 0.64],
            [0.70, 0.74, 0.70, 0.63],
            [0.73, 0.70, 0.74, 0.65],
            [0.69, 0.73, 0.71, 0.62],
        ]
        for j in range(4):
            for k in range(4):
                bank[j, k, k * 10 : (k + 1) * 10] = amps[j][k] + rng.uniform(-0.02, 0.02, size=10)
    elif variant == 1:
        for j in range(4):
            bank[j, 0, 0:10] = (0.74 if j < 2 else 0.66) + rng.uniform(-0.015, 0.015, size=10)
            bank[j, 1, 10:20] = 0.72 + rng.uniform(-0.015, 0.015, size=10)
            bank[j, 2, 20:30] = (0.64 if j < 2 else 0.78) + rng.uniform(-0.015, 0.015, size=10)
            bank[j, 3, 30:40] = 0.66 + rng.uniform(-0.015, 0.015, size=10)
            if j < 2:
                bank[j, 2, 10:20] = 0.56
    elif variant == 2:
        for j in range(4):
            bank[j, 0, 0:10] = 0.70 + rng.uniform(-0.02, 0.02, size=10)
            bank[j, 1, 10:20] = (0.75 if j % 2 == 0 else 0.68) + rng.uniform(-0.02, 0.02, size=10)
            bank[j, 2, 20:30] = (0.67 if j % 2 == 0 else 0.79) + rng.uniform(-0.02, 0.02, size=10)
            bank[j, 3, 30:40] = 0.68 + rng.uniform(-0.02, 0.02, size=10)
            if j in (0, 2):
                bank[j, 2, 10:20] = 0.58
    bank[:, 4, :] = 0.5
    return bank.astype(np.float32)


def _build_emit(rng, acc_clear=0.90, acc_imp=0.14, drop_clear=0.02, drop_imp=0.50,
                amb_clear=0.04, amb_imp=0.22, slip_acc=0.18, slip_drop=0.44, slip_amb=0.20,
                slot_bonus=None):
    emit = np.zeros((4, 3, 4, 3, 3, 5), dtype=np.float64)
    slip_emit = np.zeros((4, 3, 4, 3, 3, 5), dtype=np.float64)
    if slot_bonus is None:
        slot_bonus = [0.0, 0.0, 0.0, 0.0]
    for d in range(4):
        for p in range(3):
            for j in range(4):
                b = 1 + j // 2
                d_pen = 0.015 * d
                for y in range(3):
                    for w in range(3):
                        impaired = (w == b)
                        acc = np.clip((acc_imp if impaired else acc_clear) + slot_bonus[j] - d_pen, 0.15, 0.92)
                        drop = np.clip((drop_imp if impaired else drop_clear) + 0.01 * d, 0.02, 0.55)
                        amb = np.clip(amb_imp if impaired else amb_clear, 0.03, 0.40)
                        rem = max(0.02, 1.0 - acc - drop - amb)
                        probs = np.zeros(5)
                        probs[y] = acc
                        for y2 in range(3):
                            if y2 != y:
                                probs[y2] = rem * (0.65 if abs(y2 - y) == 1 else 0.35)
                        probs[3] = amb
                        probs[4] = drop
                        probs *= rng.uniform(0.95, 1.05, size=5)
                        emit[d, p, j, y, w] = _norm_last(probs)

                        sa = np.clip(slip_acc - (0.06 if impaired else 0.0), 0.10, 0.50)
                        sd = np.clip(slip_drop + (0.08 if impaired else 0.0), 0.10, 0.65)
                        sm = slip_amb
                        srem = max(0.02, 1.0 - sa - sd - sm)
                        sprobs = np.zeros(5)
                        sprobs[y] = sa
                        for y2 in range(3):
                            if y2 != y:
                                sprobs[y2] = srem * 0.5
                        sprobs[3] = sm
                        sprobs[4] = sd
                        sprobs *= rng.uniform(0.95, 1.05, size=5)
                        slip_emit[d, p, j, y, w] = _norm_last(sprobs)
    return emit, slip_emit


def _build_move(stay_clear=0.80, recover=0.14, slip_degrade=0.68):
    move = np.zeros((4, 3, 4, 5, 3, 3), dtype=np.float64)
    slip_move = np.zeros((4, 3, 4, 5, 3, 3), dtype=np.float64)
    for d in range(4):
        for p in range(3):
            for j in range(4):
                b = 1 + j // 2
                other = 3 - b
                for k in range(5):
                    for w in range(3):
                        if w == 0:
                            sc = stay_clear - (0.08 if k == 4 else 0.0)
                            v = np.array([sc, 0.0, 0.0])
                            v[b] = (1.0 - sc) * 0.7
                            v[other] = (1.0 - sc) * 0.3
                        else:
                            rec = recover + (0.06 if (w != b and k < 3) else 0.0)
                            v = np.array([rec, 0.0, 0.0])
                            v[w] = 1.0 - rec - 0.05
                            v[3 - w] = 0.05
                        move[d, p, j, k, w] = _norm_last(v)

                        if w == 0:
                            sv = np.array([1.0 - slip_degrade, 0.0, 0.0])
                            sv[b] = slip_degrade * 0.75
                            sv[other] = slip_degrade * 0.25
                        else:
                            sv = np.array([0.08, 0.0, 0.0])
                            sv[w] = 0.78
                            sv[3 - w] = 0.14
                        slip_move[d, p, j, k, w] = _norm_last(sv)
    return move, slip_move


def build_profile(profile_idx):
    regime_id = profile_idx // 2
    sub_id = profile_idx % 2
    seed = 3100 + regime_id * 71 + sub_id * 19
    rng = np.random.default_rng(seed)
    bank = _make_bank(rng, variant=0)

    if sub_id == 0:
        prior = np.array([
            [[0.04, 0.01, 0.43], [0.03, 0.01, 0.22], [0.03, 0.01, 0.22]],
            [[0.04, 0.36, 0.01], [0.03, 0.21, 0.01], [0.04, 0.29, 0.01]],
            [[0.06, 0.02, 0.32], [0.06, 0.02, 0.28], [0.06, 0.02, 0.16]],
        ], dtype=np.float64)
    else:
        prior = np.array([
            [[0.04, 0.01, 0.33], [0.03, 0.01, 0.22], [0.04, 0.01, 0.31]],
            [[0.04, 0.42, 0.01], [0.03, 0.22, 0.01], [0.03, 0.23, 0.01]],
            [[0.06, 0.30, 0.02], [0.06, 0.28, 0.02], [0.06, 0.18, 0.02]],
        ], dtype=np.float64)
    prior /= prior.sum(axis=(1, 2), keepdims=True)

    tilt = np.array([
        [[-0.45, -0.30, -0.25], [-0.05, 0.15, 0.20], [0.35, 0.45, 0.40]],
        [[-0.35, 0.20, 0.15], [0.20, 0.40, 0.30], [0.55, 0.70, 0.50]],
        [[0.25, 0.35, 0.55], [0.35, 0.50, 0.65], [0.45, 0.60, 0.75]],
    ], dtype=np.float64)

    strain = np.array([
        [[0.05, 0.22, 0.42], [0.07, 0.25, 0.46], [0.05, 0.22, 0.42], [0.07, 0.25, 0.46]],
        [[0.08, 0.26, 0.48], [0.06, 0.20, 0.40], [0.10, 0.30, 0.54], [0.11, 0.32, 0.56]],
        [[0.10, 0.30, 0.54], [0.11, 0.32, 0.56], [0.08, 0.26, 0.48], [0.06, 0.20, 0.40]],
    ], dtype=np.float64)

    emit, slip_emit = _build_emit(
        rng, acc_clear=0.90, acc_imp=0.14, drop_clear=0.02, drop_imp=0.50,
        amb_clear=0.04, amb_imp=0.22, slip_acc=0.18, slip_drop=0.44, slip_amb=0.20
    )
    move, slip_move = _build_move(stay_clear=0.80, recover=0.14, slip_degrade=0.68)

    seconds = np.zeros((4, 3, 4, 5), dtype=np.float64)
    for d in range(4):
        for p in range(3):
            for j in range(4):
                b = 1 + j // 2
                rep = 4.5 if (p != 0 and p != b) else 0.0
                base = 7.5 + 0.5 * (j % 2) + rep
                seconds[d, p, j, 0:3] = base
                seconds[d, p, j, 3] = base + 1.2
                seconds[d, p, j, 4] = base + 3.0

    energy = np.array([
        [0.44, 0.44, 0.44, 0.48, 0.56],
        [0.38, 0.38, 0.38, 0.42, 0.50],
        [0.44, 0.44, 0.44, 0.48, 0.56],
        [0.38, 0.38, 0.38, 0.42, 0.50],
    ], dtype=np.float64)
    tau = np.array([22.0, 14.0], dtype=np.float64)
    lag = np.array([4.0, 3.0, 4.0, 3.0], dtype=np.float64)
    regular = np.array(12.5, dtype=np.float64)
    limit = np.array(25.65, dtype=np.float64)

    if regime_id == 0:
        energy = np.array([
            [0.72, 0.72, 0.72, 0.76, 0.82],
            [0.60, 0.60, 0.60, 0.64, 0.70],
            [0.72, 0.72, 0.72, 0.76, 0.82],
            [0.60, 0.60, 0.60, 0.64, 0.70],
        ], dtype=np.float64) if sub_id == 0 else np.array([
            [0.68, 0.68, 0.68, 0.74, 0.82],
            [0.65, 0.65, 0.65, 0.70, 0.76],
            [0.68, 0.68, 0.68, 0.74, 0.82],
            [0.65, 0.65, 0.65, 0.70, 0.76],
        ], dtype=np.float64)
        tau = np.array([30.0, 15.0] if sub_id == 0 else [27.0, 13.0], dtype=np.float64)
        lag = np.array([3.6, 2.4, 3.6, 2.4], dtype=np.float64)
        regular = np.array(12.2, dtype=np.float64)
        limit = np.array(29.35, dtype=np.float64)

    elif regime_id == 1:
        lag = np.array([11.2, 9.1, 11.2, 9.1] if sub_id == 0 else [14.2, 0.0, 14.2, 0.0], dtype=np.float64)
        for d in range(4):
            for p in range(3):
                for j in range(4):
                    b = 1 + j // 2
                    rep = 3.5 if (p != 0 and p != b) else 0.0
                    base = 6.0 + rep + (0.6 if j in (1, 3) else 0.0)
                    seconds[d, p, j, 0:3] = base
                    seconds[d, p, j, 3] = base + 1.0
                    seconds[d, p, j, 4] = base + 2.5
        energy = np.array([
            [0.42, 0.42, 0.42, 0.46, 0.54],
            [0.37, 0.37, 0.37, 0.41, 0.49],
            [0.42, 0.42, 0.42, 0.46, 0.54],
            [0.37, 0.37, 0.37, 0.41, 0.49],
        ], dtype=np.float64)
        regular = np.array(17.5 if sub_id == 0 else 16.0, dtype=np.float64)
        limit = np.array(23.15, dtype=np.float64)

    elif regime_id == 2:
        for d in range(4):
            for p in range(3):
                for j in range(4):
                    b = 1 + j // 2
                    rep = 5.5 if (p != 0 and p != b) else 0.0
                    base = 7.5 + 0.4 * (j % 2) + rep
                    seconds[d, p, j, 0:3] = base
                    seconds[d, p, j, 3] = base + 1.2
                    seconds[d, p, j, 4] = base + 3.5
        emit, slip_emit = _build_emit(
            rng, acc_clear=0.88, acc_imp=0.14, drop_clear=0.02, drop_imp=0.52,
            amb_clear=0.05, amb_imp=0.22, slip_acc=0.16, slip_drop=0.46, slip_amb=0.20
        )
        lag = np.array([3.6, 2.1, 3.6, 2.1], dtype=np.float64)
        regular = np.array(11.5, dtype=np.float64)
        limit = np.array(24.65, dtype=np.float64)

    elif regime_id == 3:
        tilt = np.array([
            [[-0.78, -0.70, -0.65], [0.05, 0.12, 0.18], [0.80, 0.85, 0.82]],
            [[-0.82, -0.74, -0.78], [-0.08, 0.12, 0.20], [0.82, 0.86, 0.84]],
            [[0.75, 0.70, 0.72], [-0.12, -0.05, 0.10], [-0.80, -0.85, -0.78]],
        ], dtype=np.float64)
        if sub_id == 0:
            strain = np.array([
                [[0.02, 0.96, 0.02], [0.04, 0.16, 0.55], [0.02, 0.96, 0.02], [0.55, 0.16, 0.04]],
                [[0.03, 0.94, 0.03], [0.05, 0.18, 0.52], [0.03, 0.94, 0.03], [0.52, 0.18, 0.05]],
                [[0.03, 0.94, 0.03], [0.52, 0.18, 0.05], [0.03, 0.94, 0.03], [0.05, 0.18, 0.52]],
            ], dtype=np.float64)
        else:
            strain = np.array([
                [[0.02, 0.94, 0.02], [0.28, 0.04, 0.28], [0.02, 0.94, 0.02], [0.28, 0.04, 0.28]],
                [[0.03, 0.92, 0.03], [0.26, 0.05, 0.26], [0.03, 0.92, 0.03], [0.26, 0.05, 0.26]],
                [[0.03, 0.92, 0.03], [0.26, 0.05, 0.26], [0.03, 0.92, 0.03], [0.26, 0.05, 0.26]],
            ], dtype=np.float64)
        emit, slip_emit = _build_emit(
            rng, acc_clear=0.89, acc_imp=0.22, drop_clear=0.03, drop_imp=0.36,
            amb_clear=0.05, amb_imp=0.20, slip_acc=0.32, slip_drop=0.20, slip_amb=0.14
        )
        for d in range(4):
            for p in range(3):
                for j in range(4):
                    for w in range(3):
                        slip_emit[d, p, j, 2, w] = np.array([0.28, 0.22, 0.28, 0.10, 0.12])
                        slip_emit[d, p, j, 0, w] = np.array([0.44, 0.20, 0.12, 0.10, 0.14])
        move, slip_move = _build_move(stay_clear=0.84, recover=0.15, slip_degrade=0.72)
        energy = np.array([
            [0.42, 0.42, 0.42, 0.46, 0.54],
            [0.37, 0.37, 0.37, 0.41, 0.49],
            [0.42, 0.42, 0.42, 0.46, 0.54],
            [0.37, 0.37, 0.37, 0.41, 0.49],
        ], dtype=np.float64)
        regular = np.array(14.0, dtype=np.float64)
        limit = np.array(27.15, dtype=np.float64)

    elif regime_id == 4:
        for d in range(4):
            for p in range(3):
                for j in range(4):
                    b = 1 + j // 2
                    rep = 6.0 if (p != 0 and p != b) else 0.0
                    base = (6.5 if j in (0, 2) else 7.2) + rep
                    seconds[d, p, j, 0:3] = base
                    seconds[d, p, j, 3] = base + 1.5
                    seconds[d, p, j, 4] = base + (4.5 if sub_id == 0 else 5.2)
        move, slip_move = _build_move(stay_clear=0.52, recover=0.08, slip_degrade=0.78)
        lag = np.array([4.1, 2.6, 4.1, 2.6], dtype=np.float64)
        regular = np.array(12.0 if sub_id == 0 else 11.5, dtype=np.float64)
        limit = np.array(25.15 if sub_id == 0 else 24.65, dtype=np.float64)

    elif regime_id == 5:
        bank = _make_bank(rng, variant=1 if sub_id == 0 else 2)
        energy = np.array([
            [0.53, 0.53, 0.53, 0.57, 0.63],
            [0.47, 0.47, 0.47, 0.51, 0.57],
            [0.53, 0.53, 0.53, 0.57, 0.63],
            [0.47, 0.47, 0.47, 0.51, 0.57],
        ], dtype=np.float64)
        tau = np.array([22.5, 12.5], dtype=np.float64)
        lag = np.array([6.1, 2.6, 6.1, 2.6], dtype=np.float64)
        regular = np.array(13.0, dtype=np.float64)
        limit = np.array(24.65, dtype=np.float64)

    budget = CALIBRATED_BUDGETS[profile_idx].copy()
    return {
        "bank": bank,
        "prior": prior,
        "tilt": tilt,
        "strain": strain,
        "emit": emit,
        "slip_emit": slip_emit,
        "move": move,
        "slip_move": slip_move,
        "seconds": seconds,
        "energy": energy,
        "tau": tau,
        "lag": lag,
        "regular": regular,
        "limit": limit,
        "budget": budget,
    }


def build_all_profiles():
    return [build_profile(i) for i in range(12)]
