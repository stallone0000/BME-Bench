"""Deterministic hidden scanner profile suite across six clinical/physical regimes."""
import numpy as np

REGIME_SPECS = [
    ("regime_window_recovery", "Asymmetric acoustic window impairment with probe-motion recovery"),
    ("regime_high_dropout_fatigue", "Elevated clip dropout and depth-dependent probe fatigue"),
    ("regime_multipop_risk_shift", "Severe multi-population prevalence and risk-barrier shift"),
    ("regime_deadline_overtime_cliff", "Tight hard deadline with steep overtime cliff"),
    ("regime_ambiguous_conflicting_readout", "Ambiguous and conflicting prototype readouts"),
    ("regime_deep_lookahead_minimax", "Deep multi-step horizon and minimax randomization coupling"),
]

PROFILE_BUMPS = [1, 0, 2, 13, 6, 0, 0, 3, 2, 0, 0, 2]

PROFILE_BUDGETS = np.array([
    [
        [0.191563814403, 0.0333313632252, 0.276956256428, 22.9283316845],
        [0.177123893208, 0.0313507481212, 0.281550009451, 23.4041016623],
        [0.173524042857, 0.0290141099293, 0.287928498214, 23.3918068463],
    ],
    [
        [0.202332423525, 0.0219121330668, 0.300086771518, 24.2820541943],
        [0.195965093276, 0.0210159109236, 0.308437900021, 25.1552009981],
        [0.192120819804, 0.0194945615849, 0.313743351765, 25.2078300564],
    ],
    [
        [0.20958118089, 0.0285475916292, 0.293826564441, 24.7602612708],
        [0.192519677413, 0.0286031961576, 0.314534166016, 25.7012724233],
        [0.19022992174, 0.0266340988252, 0.322389888531, 25.7264390118],
    ],
    [
        [0.21188067057, 0.0303022996618, 0.325307489022, 26.9740867843],
        [0.211231936249, 0.0277394083704, 0.326441485785, 26.5860944391],
        [0.202795099126, 0.0262369983467, 0.329879537374, 28.1754957206],
    ],
    [
        [0.198595897036, 0.0141777978992, 0.2923837637, 24.7635885561],
        [0.192173940398, 0.013344916384, 0.30098803535, 24.4825786494],
        [0.194170550947, 0.012785303657, 0.306279388648, 24.9337318062],
    ],
    [
        [0.220394106559, 0.0214100521322, 0.329401725522, 26.1200908932],
        [0.207276693305, 0.0194997730313, 0.330345663084, 27.6633309763],
        [0.203686629095, 0.0188662175633, 0.336148094378, 27.3024404908],
    ],
    [
        [0.204929116042, 0.0251700273374, 0.310919426254, 25.0670020746],
        [0.195741395776, 0.0247647056579, 0.304568855936, 25.323340078],
        [0.196122643298, 0.0233048643288, 0.313751628059, 25.0977618679],
    ],
    [
        [0.211311832843, 0.0261732775963, 0.321385006889, 26.259222524],
        [0.200768671713, 0.0253402161796, 0.331880139377, 26.7747069299],
        [0.20482922282, 0.0243903079056, 0.338252528138, 27.5039604969],
    ],
    [
        [0.189998579036, 0.0330959491165, 0.278724703099, 23.1413056868],
        [0.175934279461, 0.032149680556, 0.275318125118, 23.556596029],
        [0.170435770789, 0.0295693680348, 0.295076861318, 23.5664621237],
    ],
    [
        [0.204026721825, 0.0262767568009, 0.313819509737, 25.0063604868],
        [0.198677383839, 0.0249171347185, 0.315176173886, 25.2364151605],
        [0.190971638677, 0.0238905733781, 0.321283656558, 25.6831489456],
    ],
    [
        [0.192328264782, 0.0261239931734, 0.275680953807, 22.5387678257],
        [0.179279886072, 0.024996458734, 0.291503887942, 23.5372589751],
        [0.179353584018, 0.0228223182944, 0.299719405544, 23.5622201389],
    ],
    [
        [0.192433908429, 0.0229157298587, 0.297823472657, 23.697050123],
        [0.185110249862, 0.0216544129739, 0.296359090159, 24.9517651288],
        [0.183657893896, 0.0210630755839, 0.298349007131, 25.2806017637],
    ],
], dtype=np.float64)


def _softmax_last(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _make_bank(rng: np.random.Generator, profile_id: int) -> np.ndarray:
    bank = np.full((4, 5, 40), 0.5, dtype=np.float32)
    regime = profile_id // 2
    sub = profile_id % 2
    for slot in range(4):
        for k in range(4):
            v = np.full(40, 0.47, dtype=np.float32) + rng.uniform(-0.018, 0.018, size=40).astype(np.float32)
            if k == 0:
                v[0:10] += rng.uniform(0.17, 0.23, size=10).astype(np.float32)
            elif k == 1:
                v[10:20] += rng.uniform(0.16, 0.22, size=10).astype(np.float32)
            elif k == 2:
                v[20:30] += rng.uniform(0.17, 0.23, size=10).astype(np.float32)
            elif k == 3:
                v[30:40] += rng.uniform(0.12, 0.17, size=10).astype(np.float32)
                if regime == 4:
                    if (slot < 2) ^ (sub == 1):
                        v[10:20] += 0.065
                    else:
                        v[20:30] += 0.065
                else:
                    v[10:20] += 0.035 if (slot % 2 == 0) else 0.012
                    v[20:30] += 0.012 if (slot % 2 == 0) else 0.042
            bank[slot, k] = np.clip(v, 0.05, 0.95)
    return bank


def generate_profile(profile_id: int) -> dict:
    bump = PROFILE_BUMPS[profile_id]
    seed_base = 31415 + bump * 1009
    rng = np.random.default_rng(seed_base + profile_id * 79)
    regime = profile_id // 2
    sub = profile_id % 2
    bank = _make_bank(rng, profile_id)

    long_scout = 0 if (profile_id % 4 in (1, 2)) else 1
    long_other = 1 - long_scout
    short_scout = 2 if (profile_id % 4 in (0, 1)) else 3
    short_other = 5 - short_scout

    if sub == 0:
        py = np.array([[0.64, 0.24, 0.12], [0.28, 0.42, 0.30], [0.10, 0.22, 0.68]], dtype=np.float64)
        pw = np.array([[0.03, 0.03, 0.94], [0.04, 0.04, 0.92], [0.03, 0.94, 0.03]], dtype=np.float64)
    else:
        py = np.array([[0.62, 0.24, 0.14], [0.24, 0.42, 0.34], [0.10, 0.22, 0.68]], dtype=np.float64)
        pw = np.array([[0.03, 0.94, 0.03], [0.03, 0.03, 0.94], [0.04, 0.92, 0.04]], dtype=np.float64)

    if regime == 2:
        py = np.array([[0.74, 0.17, 0.09], [0.26, 0.46, 0.28], [0.08, 0.18, 0.74]], dtype=np.float64)

    prior = np.einsum("gy,gw->gyw", py, pw)
    for g in range(3):
        prior[g, 2, 1] *= 1.12
        prior[g, 0, 0] *= 1.08
    prior /= prior.sum(axis=(1, 2), keepdims=True)

    emit = np.zeros((4, 3, 4, 3, 3, 5), dtype=np.float64)
    for d in range(4):
        for p in range(3):
            for j in range(4):
                plane = 1 if j < 2 else 2
                for y in range(3):
                    for w in range(3):
                        if regime == 5:
                            sig = 1.10 if d == 0 else (1.55 if d == 1 else 2.40)
                        elif regime == 1:
                            sig = 1.55
                        elif regime == 3:
                            sig = 1.70
                        elif regime == 4:
                            sig = 1.35 + 0.30 * d
                        else:
                            sig = 1.45 + 0.25 * d

                        L = np.array([-1.25, -1.25, -1.25, -0.35, -1.70], dtype=np.float64)
                        L[y] = sig
                        if y == 0:
                            L[1] = -0.05
                        elif y == 1:
                            L[0] = -0.05
                            L[2] = 0.0
                        else:
                            L[1] = 0.05

                        impaired = (w == 1 and plane == 1) or (w == 2 and plane == 2)
                        if impaired:
                            L[y] -= 3.15
                            L[3] += 1.25
                            L[4] += 3.25

                        if plane == 1 and y == 0:
                            L[0] += 0.40
                        if plane == 2 and y == 2:
                            L[2] += 0.50
                        if j == long_other:
                            L[y] -= 0.50
                            L[4] += 0.65
                        if j in (long_scout, short_other):
                            L[y] += 0.38

                        if regime == 1:
                            L[4] += 0.85 + 0.20 * d
                            if j in (long_other, short_scout):
                                L[4] += 0.40
                        elif regime == 4:
                            L[3] += 1.00 if d == 0 else (0.30 if d == 1 else -0.30)
                        elif regime == 5:
                            if d == 0:
                                L[3] += 0.65
                            if d >= 2 and w == 0:
                                L[y] += 0.75

                        L += rng.normal(0, 0.06, size=5)
                        emit[d, p, j, y, w] = _softmax_last(L)

    move = np.zeros((4, 3, 4, 5, 3, 3), dtype=np.float64)
    for d in range(4):
        for p in range(3):
            for j in range(4):
                plane = 1 if j < 2 else 2
                for k in range(5):
                    for w in range(3):
                        M = np.full(3, -2.2, dtype=np.float64)
                        M[w] = 1.9
                        if (j == short_scout and w == 1) or (j == long_scout and w == 2):
                            M = np.array([3.2, -2.0, -2.0], dtype=np.float64)
                        if j == long_other and w == 0:
                            M = np.array([-1.5, -1.8, 2.8], dtype=np.float64)
                        if j == short_other and w == 0 and sub == 1:
                            M = np.array([-1.5, 2.8, -1.8], dtype=np.float64)
                        if k == 4 and w == plane:
                            M[w] += 1.5
                        M += rng.normal(0, 0.06, size=3)
                        move[d, p, j, k, w] = _softmax_last(M)

    seconds = np.zeros((4, 3, 4, 5), dtype=np.float64)
    slot_base = [0.0] * 4
    slot_base[long_scout] = 4.0 if sub == 0 else 4.2
    slot_base[long_other] = 6.9 if sub == 0 else 6.7
    slot_base[short_scout] = 3.8 if sub == 0 else 4.1
    slot_base[short_other] = 4.6 if sub == 0 else 4.4
    for d in range(4):
        for p in range(3):
            for j in range(4):
                plane = 1 if j < 2 else 2
                sw = 6.5 if regime != 3 else 7.4
                switch = sw if (p != 0 and p != plane) else 0.0
                for k in range(5):
                    fail_extra = (5.8 if regime == 1 else 5.0) if k == 4 else (0.7 if k == 3 else 0.0)
                    seconds[d, p, j, k] = round(slot_base[j] + switch + fail_extra + 0.25 * d, 3)

    if regime == 3:
        regular = np.array(13.5 if sub == 0 else 14.0, dtype=np.float64)
        limit = np.array((27.0 if sub == 0 else 28.0) + 0.037, dtype=np.float64)
    elif regime == 1:
        regular = np.array(16.0, dtype=np.float64)
        limit = np.array(37.0 + 0.037, dtype=np.float64)
    else:
        regular = np.array(14.0 + 0.4 * sub, dtype=np.float64)
        limit = np.array(33.5 + 1.0 * sub + 0.037, dtype=np.float64)

    return {
        "bank": bank,
        "prior": prior,
        "emit": emit,
        "move": move,
        "seconds": seconds,
        "regular": regular,
        "limit": limit,
        "budget": PROFILE_BUDGETS[profile_id].copy(),
    }


def generate_probe_bank() -> np.ndarray:
    """Distinct valid bank used solely for counterfactual forward-path verification."""
    rng = np.random.default_rng(987654)
    bank = np.full((4, 5, 40), 0.5, dtype=np.float32)
    for slot in range(4):
        for k in range(4):
            v = np.full(40, 0.46, dtype=np.float32) + rng.uniform(-0.02, 0.02, size=40).astype(np.float32)
            v[k * 10:(k + 1) * 10] += 0.19
            bank[slot, k] = np.clip(v, 0.05, 0.95)
    return bank


def generate_all_profiles() -> list[dict]:
    return [generate_profile(pid) for pid in range(12)]
