"""Independent hidden profile generator for the 6 adversarial biomedical/physical regimes (12 profiles).

Strictly complies with CONTRACT.md:
- 12 independent profiles grouped into 6 two-profile regimes:
    Regime 0 (0, 1): pending_energy_thermal_cliff
    Regime 1 (2, 3): z_tilt_endpoint_posterior_adversary
    Regime 2 (4, 5): relapse_exposure_cascade
    Regime 3 (6, 7): plax_psax_window_drift_repositioning
    Regime 4 (8, 9): multi_population_minimax_conflict
    Regime 5 (10, 11): coupled_deadline_dropout_multihop
- All arrays are float64 (except bank: float32 (4,5,40) with bank[:,4,:]==0.5 and no usable row all-0.5).
- Strict positivity of all probability tables, exact normalization, seconds/energy identical on k=0,1,2.
- Calibrated budgets provide fair oracle headroom (~16-20%) below 1.000 pooled / 1.018 regime.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np


REGIME_NAMES: Tuple[str, ...] = (
    "pending_energy_thermal_cliff",
    "z_tilt_endpoint_posterior_adversary",
    "relapse_exposure_cascade",
    "plax_psax_window_drift_repositioning",
    "multi_population_minimax_conflict",
    "coupled_deadline_dropout_multihop",
)

# Pre-calibrated per-profile budget scale factors (refined during calibration).
# Each entry is (4,) column scales applied after base budget template, OR full (3,4) matrix.
# Initially None -> uses raw uncalibrated base budgets; filled with exact calibrated scales below.
CALIBRATED_BUDGETS: Dict[int, List[List[float]]] = {
    0: [[0.209812, 0.041636, 0.398585, 26.134379], [0.321206, 0.043334, 0.504752, 28.015154], [0.246301, 0.044338, 0.458921, 29.817809]],
    1: [[0.320763, 0.046252, 0.493780, 22.473085], [0.363571, 0.046973, 0.571366, 21.275159], [0.257081, 0.049155, 0.477098, 21.378268]],
    2: [[0.266649, 0.074210, 0.387630, 25.329736], [0.300021, 0.074390, 0.438419, 26.785734], [0.250636, 0.074401, 0.471575, 27.865824]],
    3: [[0.303700, 0.054398, 0.413997, 26.830522], [0.317183, 0.059661, 0.459251, 28.881431], [0.247692, 0.056000, 0.498431, 29.452738]],
    4: [[0.176538, 0.030488, 0.913651, 16.472399], [0.239690, 0.030488, 0.939725, 16.642123], [0.160295, 0.030488, 0.896090, 16.813702]],
    5: [[0.528160, 0.060460, 0.829965, 26.050570], [0.307638, 0.060589, 0.726078, 27.057131], [0.222910, 0.061918, 0.701377, 27.821842]],
    6: [[0.246189, 0.047649, 0.399118, 25.346443], [0.272333, 0.052561, 0.445015, 25.908315], [0.211791, 0.052715, 0.437628, 26.296327]],
    7: [[0.271798, 0.044354, 0.443075, 30.769140], [0.347507, 0.046277, 0.546083, 31.645165], [0.266078, 0.046717, 0.504648, 32.217702]],
    8: [[0.142943, 0.035309, 0.331967, 24.124141], [0.276647, 0.036841, 0.434731, 24.915709], [0.177322, 0.036680, 0.380263, 25.686296]],
    9: [[0.156375, 0.036729, 0.349535, 22.532244], [0.150810, 0.033972, 0.332882, 22.262554], [0.242655, 0.035544, 0.381315, 22.532244]],
    10: [[0.174413, 0.036847, 0.326422, 20.448232], [0.235166, 0.038091, 0.389110, 21.814093], [0.193599, 0.039643, 0.388028, 22.992837]],
    11: [[0.344991, 0.030488, 0.596650, 16.059568], [0.379672, 0.030488, 0.566374, 17.356754], [0.228668, 0.030488, 0.478223, 18.527450]],
}


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def _build_realistic_bank(rng: np.random.Generator, variant: int) -> np.ndarray:
    """Build a (4, 5, 40) float32 prototype-similarity bank compatible with the frozen StudyReader.

    Code 4 is identically 0.5 (absent/dropout). Usable codes k=0,1,2,3 have structured
    prototype similarity signatures producing rich, non-degenerate grade predictions across
    single-view and multi-view combinations (and never all-0.5).
    """
    bank = np.full((4, 5, 40), 0.5, dtype=np.float32)

    # Prototype subspaces inspired by the 40-prototype echocardiographic similarity space:
    # Different slots emphasize different prototype subsets and view-specific biases so that
    # PLAX (j=0,1) and PSAX (j=2,3) provide complementary diagnostic evidence.
    base_patterns = np.zeros((4, 40), dtype=np.float64)
    # k=0: strongly low-AS prototypes
    base_patterns[0, 0:10] = 0.78
    base_patterns[0, 10:20] = 0.34
    base_patterns[0, 20:30] = 0.28
    base_patterns[0, 30:40] = 0.45
    # k=1: early-AS intermediate prototypes
    base_patterns[1, 0:10] = 0.36
    base_patterns[1, 10:20] = 0.76
    base_patterns[1, 20:30] = 0.48
    base_patterns[1, 30:40] = 0.56
    # k=2: significant-AS prototypes
    base_patterns[2, 0:10] = 0.24
    base_patterns[2, 10:20] = 0.42
    base_patterns[2, 20:30] = 0.82
    base_patterns[2, 30:40] = 0.62
    # k=3: ambiguous quality prototypes
    base_patterns[3, 0:10] = 0.46
    base_patterns[3, 10:20] = 0.54
    base_patterns[3, 20:30] = 0.52
    base_patterns[3, 30:40] = 0.70

    # Inject per-slot and per-variant perturbations so every profile has distinct reader boundaries
    # Keep perturbations moderate so all three grades (0, 1, 2) have rich coverage in the 625 lattice.
    perm = rng.permutation(40)
    shift_scale = 0.09 + 0.015 * (variant % 3)
    for j in range(4):
        slot_bias = rng.normal(0.0, 0.035, size=(40,))
        for k in range(4):
            pat = base_patterns[k].copy()
            mix = 0.14 + 0.04 * ((variant + j) % 3)
            vec = (1.0 - mix) * pat + mix * pat[perm] + slot_bias + rng.normal(0.0, shift_scale * 0.45, size=(40,))
            vec = np.clip(vec, 0.06, 0.94).astype(np.float32)
            # Guarantee no usable row is all-0.5
            if np.all(vec == 0.5):
                vec[0] = np.float32(0.55)
            bank[j, k, :] = vec

    bank[:, 4, :] = np.float32(0.5)
    return bank


def _build_emit_tables(
    rng: np.random.Generator,
    slot_clarity: np.ndarray,       # (4,) higher = cleaner view
    window_penalty: np.ndarray,     # (4, 3) penalty by (j, w)
    dropout_base: np.ndarray,       # (4,) baseline dropout logit shift
    slip_degrade: float,            # extra noise/dropout under slip
    depth_fatigue: float,           # accuracy decay with depth d
) -> Tuple[np.ndarray, np.ndarray]:
    """Build strictly positive emit and slip_emit tables of shape (4, 3, 4, 3, 3, 5)."""
    emit = np.zeros((4, 3, 4, 3, 3, 5), dtype=np.float64)
    slip_emit = np.zeros((4, 3, 4, 3, 3, 5), dtype=np.float64)

    for d in range(4):
        for p in range(3):
            for j in range(4):
                b = 1 + (j // 2)
                # Slight bonus if staying on same plane vs switching plane
                plane_bonus = 0.12 if (p == b) else (-0.08 if p > 0 else 0.0)
                for y in range(3):
                    for w in range(3):
                        sharp = max(0.35, slot_clarity[j] - window_penalty[j, w] - depth_fatigue * d + plane_bonus)
                        # Stable emission logits for k = 0,1,2,3,4
                        logits = np.zeros(5, dtype=np.float64)
                        for k in range(3):
                            dist = abs(k - y)
                            logits[k] = sharp * (2.2 - 1.55 * dist)
                        # Ambiguous k=3 increases with window impairment
                        logits[3] = 0.25 + 0.85 * window_penalty[j, w] + 0.10 * d
                        # Dropout k=4 increases with window impairment and base dropout
                        logits[4] = dropout_base[j] + 0.95 * window_penalty[j, w] + 0.12 * d
                        logits += rng.normal(0.0, 0.08, size=5)
                        probs = _softmax(logits)
                        probs = np.clip(probs, 1e-4, 1.0)
                        emit[d, p, j, y, w] = probs / probs.sum()

                        # Slip emission: strongly degraded signal, much higher k=3 (ambiguous) and k=4 (dropout)
                        s_sharp = max(0.15, sharp * (1.0 - slip_degrade))
                        s_logits = np.zeros(5, dtype=np.float64)
                        for k in range(3):
                            dist = abs(k - y)
                            s_logits[k] = s_sharp * (1.3 - 1.0 * dist) - 0.55 * slip_degrade
                        s_logits[3] = 0.95 + 0.75 * slip_degrade + 0.5 * window_penalty[j, w]
                        s_logits[4] = dropout_base[j] + 1.15 + 0.9 * slip_degrade + 0.6 * window_penalty[j, w]
                        s_logits += rng.normal(0.0, 0.08, size=5)
                        s_probs = _softmax(s_logits)
                        s_probs = np.clip(s_probs, 1e-4, 1.0)
                        slip_emit[d, p, j, y, w] = s_probs / s_probs.sum()

    return emit, slip_emit


def _build_move_tables(
    rng: np.random.Generator,
    persist_stable: float,
    slip_impair_shift: float,
    cross_plane_recover: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build strictly positive move and slip_move tables of shape (4, 3, 4, 5, 3, 3)."""
    move = np.zeros((4, 3, 4, 5, 3, 3), dtype=np.float64)
    slip_move = np.zeros((4, 3, 4, 5, 3, 3), dtype=np.float64)

    for d in range(4):
        for p in range(3):
            for j in range(4):
                b = 1 + (j // 2)  # 1=PLAX (impairment w=1), 2=PSAX (impairment w=2)
                other_w = 2 if b == 1 else 1
                for k in range(5):
                    # Dropout / ambiguous codes mildly worsen window stability
                    k_bad = 0.35 if k == 4 else (0.18 if k == 3 else 0.0)
                    for w in range(3):
                        # Stable move logits
                        ml = np.full(3, -0.8, dtype=np.float64)
                        ml[w] = persist_stable - k_bad
                        # Clear window recovery when switching planes
                        if p > 0 and p != b:
                            ml[0] += cross_plane_recover
                        # Dropout pushes toward plane-specific impairment
                        ml[b] += 0.45 * k_bad
                        ml[other_w] -= 0.15
                        ml += rng.normal(0.0, 0.06, size=3)
                        mp = _softmax(ml)
                        mp = np.clip(mp, 1e-3, 1.0)
                        move[d, p, j, k, w] = mp / mp.sum()

                        # Slip move: pushes sharply toward plane-specific impairment w=b
                        sl = np.full(3, -0.9, dtype=np.float64)
                        sl[w] = 0.55
                        sl[b] = 1.15 + slip_impair_shift + 0.4 * k_bad
                        sl[0] = -0.65 - 0.5 * slip_impair_shift
                        sl += rng.normal(0.0, 0.06, size=3)
                        sp = _softmax(sl)
                        sp = np.clip(sp, 1e-3, 1.0)
                        slip_move[d, p, j, k, w] = sp / sp.sum()

    return move, slip_move


def _validate_profile_contract(data: Dict[str, np.ndarray]) -> None:
    """Assert every single CONTRACT.md precondition on a generated profile."""
    assert data["bank"].shape == (4, 5, 40) and data["bank"].dtype == np.float32
    assert np.all(data["bank"][:, 4, :] == 0.5)
    for j in range(4):
        for k in range(4):
            assert not np.all(data["bank"][j, k, :] == 0.5), (j, k)
    for key, shape in [
        ("prior", (3, 3, 3)),
        ("tilt", (3, 3, 3)),
        ("strain", (3, 4, 3)),
        ("emit", (4, 3, 4, 3, 3, 5)),
        ("slip_emit", (4, 3, 4, 3, 3, 5)),
        ("move", (4, 3, 4, 5, 3, 3)),
        ("slip_move", (4, 3, 4, 5, 3, 3)),
        ("seconds", (4, 3, 4, 5)),
        ("energy", (4, 5)),
        ("tau", (2,)),
        ("lag", (4,)),
        ("extra", (4, 5)),
        ("gain", (4, 5)),
        ("relapse", (3, 4)),
        ("reserve", (3,)),
        ("regular", ()),
        ("limit", ()),
        ("budget", (3, 4)),
    ]:
        arr = data[key]
        assert isinstance(arr, np.ndarray) and arr.dtype == np.float64, (key, type(arr), getattr(arr, "dtype", None))
        assert arr.shape == shape, (key, arr.shape, shape)
        assert np.all(np.isfinite(arr)), key

    assert np.all(data["prior"] > 0) and np.allclose(data["prior"].sum(axis=(1, 2)), 1.0, atol=1e-12)
    assert np.all(np.abs(data["tilt"]) < 1.0)
    assert np.all((data["strain"] >= 0.0) & (data["strain"] <= 1.0))
    assert np.all(data["emit"] > 0) and np.allclose(data["emit"].sum(axis=-1), 1.0, atol=1e-12)
    assert np.all(data["slip_emit"] > 0) and np.allclose(data["slip_emit"].sum(axis=-1), 1.0, atol=1e-12)
    assert np.all(data["move"] > 0) and np.allclose(data["move"].sum(axis=-1), 1.0, atol=1e-12)
    assert np.all(data["slip_move"] > 0) and np.allclose(data["slip_move"].sum(axis=-1), 1.0, atol=1e-12)
    # seconds and energy identical across k = 0,1,2
    assert np.array_equal(data["seconds"][..., 0], data["seconds"][..., 1])
    assert np.array_equal(data["seconds"][..., 0], data["seconds"][..., 2])
    assert np.array_equal(data["energy"][:, 0], data["energy"][:, 1])
    assert np.array_equal(data["energy"][:, 0], data["energy"][:, 2])
    assert np.all(data["seconds"] >= 0) and np.all(data["energy"] >= 0)
    assert np.all(data["tau"] > 0) and np.all(data["lag"] >= 0) and np.all(data["extra"] >= 0)
    assert np.all(data["gain"] > 0)
    assert np.all((data["relapse"] >= 0.0) & (data["relapse"] <= 1.0))
    assert np.all(data["reserve"] > 0) and float(data["regular"]) >= 0.0 and float(data["limit"]) >= 0.0
    assert np.all(data["budget"] > 0)
    # At least one initial acquisition legal
    any_init = False
    for j in range(4):
        s_j = data["seconds"][0, 0, j, :]
        e_j = data["energy"][j, :] * data["gain"][j, :]
        if np.all(s_j <= float(data["limit"]) + 1e-9) and np.all(e_j <= 1.0 + 1e-9):
            any_init = True
            break
    assert any_init, "No legal initial acquisition"


def build_hidden_profiles(banks_override: List[np.ndarray] | None = None) -> List[Dict[str, np.ndarray]]:
    """Generate the 12 deterministic hidden calibration profiles across 6 adversarial regimes."""
    profiles: List[Dict[str, np.ndarray]] = []

    for idx in range(12):
        regime = idx // 2
        sub = idx % 2
        rng = np.random.default_rng(20900 + 97 * idx + 13 * regime)

        bank = banks_override[idx].copy() if banks_override is not None else _build_realistic_bank(rng, idx)

        # Base priors across 3 populations:
        # g=0: screening-heavy (high y=0, low y=2)
        # g=1: intermediate / borderline (high y=1)
        # g=2: tertiary / referral clinic (high y=2)
        if regime == 4:
            # Regime 4: extreme multi-population prevalence shift & opposing initial windows
            raw_prior = np.array([
                [[0.52, 0.09, 0.05], [0.16, 0.05, 0.04], [0.05, 0.02, 0.02]],  # g=0: 9% y=2
                [[0.14, 0.08, 0.05], [0.24, 0.14, 0.12], [0.11, 0.06, 0.06]],  # g=1: 50% y=1
                [[0.06, 0.04, 0.04], [0.10, 0.09, 0.09], [0.26, 0.17, 0.15]],  # g=2: 58% y=2
            ], dtype=np.float64)
            if sub == 1:
                raw_prior = raw_prior[[2, 0, 1]]
                raw_prior[1] = raw_prior[1][:, [0, 2, 1]]
        else:
            raw_prior = np.array([
                [[0.44, 0.08, 0.06], [0.18, 0.06, 0.05], [0.07, 0.03, 0.03]],  # g=0: 13% y=2
                [[0.18, 0.07, 0.06], [0.22, 0.10, 0.09], [0.14, 0.07, 0.07]],  # g=1: 28% y=2
                [[0.09, 0.05, 0.05], [0.12, 0.09, 0.08], [0.24, 0.15, 0.13]],  # g=2: 52% y=2
            ], dtype=np.float64)
            jitter = rng.uniform(0.85, 1.15, size=(3, 3, 3))
            raw_prior = raw_prior * jitter
        prior = raw_prior / raw_prior.sum(axis=(1, 2), keepdims=True)

        # Tilt parameters |tilt| < 1
        if regime == 1:
            # Regime 1: strong opposing tilts across grades & populations
            tilt = np.array([
                [[-0.86, -0.72, -0.60], [0.15, -0.25, 0.35], [0.88, 0.82, 0.76]],
                [[0.82, 0.68, 0.55], [-0.40, 0.30, -0.15], [-0.86, -0.78, -0.70]],
                [[-0.78, 0.65, -0.55], [0.45, -0.45, 0.25], [0.85, -0.75, 0.80]],
            ], dtype=np.float64)
            if sub == 1:
                tilt = -tilt * 0.96
        else:
            tilt = rng.uniform(-0.55, 0.55, size=(3, 3, 3))
            if regime in (2, 5):
                tilt[:, 2, :] = rng.uniform(0.45, 0.78, size=(3, 3))
                tilt[:, 0, :] = rng.uniform(-0.75, -0.40, size=(3, 3))

        # Strain (3, 4, 3): Bernstein coefficients c0, c1, c2 in [0, 1]
        if regime == 1:
            # Sharp interior-peak (c1 high) AND endpoint-peak (c0/c2 high) Bernstein curves
            strain = np.zeros((3, 4, 3), dtype=np.float64)
            patterns = [
                [0.04, 0.78, 0.06],  # peaks strongly near z=0.5
                [0.05, 0.08, 0.84],  # peaks at z=1
                [0.82, 0.08, 0.05],  # peaks at z=0
                [0.10, 0.68, 0.14],  # interior peak
            ]
            for p in range(3):
                for j in range(4):
                    pat = patterns[(j + p + sub) % 4]
                    strain[p, j] = np.clip(np.array(pat) + rng.uniform(-0.03, 0.03, 3), 0.01, 0.95)
        elif regime == 2:
            # Moderate-to-high baseline strain driving M=0 -> M=1 transitions
            strain = rng.uniform(0.14, 0.48, size=(3, 4, 3))
            strain[:, 1, 2] = 0.68 + 0.08 * sub
            strain[:, 3, 1] = 0.64 + 0.06 * sub
        else:
            strain = rng.uniform(0.06, 0.40, size=(3, 4, 3))
            strain[:, 0, 2] += 0.18
            strain[:, 2, 1] += 0.22
            strain = np.clip(strain, 0.02, 0.88)

        # Slot clarity, window penalties, dropout base, slip degrade, fatigue
        if regime == 0:
            # PLAX fast/moderate clarity, PSAX high clarity but heavy queue/energy
            slot_clarity = np.array([1.25, 1.50, 1.75, 1.60])
            window_penalty = np.array([
                [0.0, 0.65, 0.12],
                [0.0, 0.55, 0.15],
                [0.0, 0.14, 0.62],
                [0.0, 0.16, 0.58],
            ])
            dropout_base = np.array([-1.55, -1.35, -1.25, -1.40])
            slip_degrade, depth_fatigue = 0.55, 0.06
        elif regime == 1:
            slot_clarity = np.array([1.40, 1.55, 1.48, 1.68])
            window_penalty = np.array([
                [0.0, 0.60, 0.15],
                [0.0, 0.52, 0.18],
                [0.0, 0.18, 0.58],
                [0.0, 0.15, 0.50],
            ])
            dropout_base = np.array([-1.60, -1.45, -1.50, -1.35])
            slip_degrade, depth_fatigue = 0.62, 0.05
        elif regime == 2:
            # High-energy aggressive slots (j=1,3) have high clarity; gentle slots (j=0,2) lower clarity
            slot_clarity = np.array([1.18, 1.85, 1.24, 1.80])
            window_penalty = np.array([
                [0.0, 0.50, 0.15],
                [0.0, 0.45, 0.12],
                [0.0, 0.14, 0.52],
                [0.0, 0.12, 0.48],
            ])
            dropout_base = np.array([-1.45, -1.20, -1.40, -1.18])
            slip_degrade, depth_fatigue = 0.58, 0.06
        elif regime == 3:
            # Strong window-dependent clarity & asymmetric PLAX/PSAX
            slot_clarity = np.array([1.65, 1.50, 1.72, 1.55])
            window_penalty = np.array([
                [0.0, 0.92, 0.10],
                [0.0, 0.85, 0.12],
                [0.0, 0.10, 0.90],
                [0.0, 0.12, 0.82],
            ])
            dropout_base = np.array([-1.50, -1.35, -1.45, -1.30])
            slip_degrade, depth_fatigue = 0.65, 0.07
        elif regime == 4:
            # Complementary PLAX vs PSAX clarity across populations
            slot_clarity = np.array([1.45, 1.62, 1.70, 1.52])
            window_penalty = np.array([
                [0.0, 0.62, 0.15],
                [0.0, 0.55, 0.15],
                [0.0, 0.14, 0.60],
                [0.0, 0.15, 0.55],
            ])
            dropout_base = np.array([-1.60, -1.50, -1.45, -1.55])
            slip_degrade, depth_fatigue = 0.52, 0.05
        else:
            # Regime 5: high dropout on fast slots (j=0,2), cleaner slow slots (j=1,3)
            slot_clarity = np.array([1.42, 1.78, 1.46, 1.74])
            window_penalty = np.array([
                [0.0, 0.68, 0.14],
                [0.0, 0.54, 0.14],
                [0.0, 0.14, 0.66],
                [0.0, 0.14, 0.52],
            ])
            dropout_base = np.array([-0.85, -1.55, -0.80, -1.50])
            slip_degrade, depth_fatigue = 0.60, 0.07

        emit, slip_emit = _build_emit_tables(
            rng, slot_clarity, window_penalty, dropout_base, slip_degrade, depth_fatigue
        )

        # Window move tables
        if regime == 3:
            move, slip_move = _build_move_tables(rng, persist_stable=1.85, slip_impair_shift=1.15, cross_plane_recover=1.05)
        else:
            move, slip_move = _build_move_tables(rng, persist_stable=1.35, slip_impair_shift=0.75, cross_plane_recover=0.45)

        # Scan durations seconds (4, 3, 4, 5): identical on k = 0, 1, 2
        base_sec = np.array([4.8, 6.2, 5.4, 6.8], dtype=np.float64) + rng.uniform(-0.3, 0.3, 4)
        seconds = np.zeros((4, 3, 4, 5), dtype=np.float64)
        for d in range(4):
            for p in range(3):
                for j in range(4):
                    b = 1 + (j // 2)
                    # Repositioning penalty when switching planes
                    repop = 0.0
                    if p > 0 and p != b:
                        repop = 3.8 if regime == 3 else (2.4 if regime == 5 else 1.5)
                    elif p == 0:
                        repop = 0.4
                    s0 = base_sec[j] + repop + 0.35 * d
                    seconds[d, p, j, 0:3] = s0
                    seconds[d, p, j, 3] = s0 + 0.9 + 0.2 * sub
                    seconds[d, p, j, 4] = max(2.2, s0 - 1.2)

        # Nominal energy (4, 5): identical on k = 0, 1, 2
        if regime == 0:
            base_eng = np.array([0.34, 0.42, 0.38, 0.44], dtype=np.float64)
        elif regime == 2:
            # Gentle slots (0,2) vs aggressive high-energy slots (1,3)
            base_eng = np.array([0.16, 0.38, 0.18, 0.40], dtype=np.float64)
        elif regime == 3:
            # High enough energy so staying on the same plane triggers local thermal barrier L[b]
            base_eng = np.array([0.46, 0.50, 0.45, 0.52], dtype=np.float64)
        elif regime == 5:
            base_eng = np.array([0.36, 0.44, 0.38, 0.46], dtype=np.float64)
        else:
            base_eng = np.array([0.28, 0.36, 0.30, 0.38], dtype=np.float64)
        energy = np.zeros((4, 5), dtype=np.float64)
        for j in range(4):
            e0 = base_eng[j] * (1.0 + 0.04 * (sub - 0.5))
            energy[j, 0:3] = e0
            energy[j, 3] = e0 * 1.12
            energy[j, 4] = e0 * 0.85

        # Gain (4, 5): varies across k = 0, 1, 2!
        if regime == 0:
            # Sharp gain spike on k=2 -> pending k in {0,1,2} hides huge thermal load!
            gain = np.array([
                [0.85, 1.15, 1.75, 1.25, 0.95],
                [0.82, 1.20, 1.82, 1.30, 0.92],
                [0.88, 1.18, 1.78, 1.28, 0.95],
                [0.84, 1.22, 1.85, 1.32, 0.94],
            ], dtype=np.float64)
            if sub == 1:
                gain[:, 0], gain[:, 2] = gain[:, 2].copy(), gain[:, 0].copy()
        elif regime == 2:
            gain = np.array([
                [0.85, 1.05, 1.25, 1.15, 0.90],
                [0.95, 1.25, 1.55, 1.35, 1.05],
                [0.88, 1.08, 1.28, 1.18, 0.92],
                [0.98, 1.28, 1.60, 1.38, 1.08],
            ], dtype=np.float64)
        else:
            gain = np.array([
                [0.90, 1.05, 1.28, 1.12, 0.92],
                [0.92, 1.10, 1.35, 1.18, 0.95],
                [0.88, 1.08, 1.32, 1.15, 0.90],
                [0.94, 1.12, 1.38, 1.20, 0.96],
            ], dtype=np.float64) + rng.uniform(-0.04, 0.04, size=(4, 5))
        gain = np.maximum(gain, 0.2)

        # Cooling constants tau (2,): [probe H, local site L]
        if regime == 0:
            tau = np.array([16.0, 22.0], dtype=np.float64)
        elif regime == 3:
            # Fast probe cooling, VERY slow local site cooling -> punishes staying on same plane!
            tau = np.array([9.0, 38.0], dtype=np.float64)
        else:
            tau = np.array([14.0 + 2.0 * sub, 20.0 - 2.0 * sub], dtype=np.float64)

        # Processor queue lag (4,) and k-dependent extra (4, 5)
        if regime == 0:
            # Heavy pending queue where k=0 finishes faster than k=1,2 (timing leaks k!)
            lag = np.array([3.6, 4.2, 4.8, 3.9], dtype=np.float64)
            extra = np.array([
                [0.4, 2.8, 5.4, 1.8, 0.0],
                [0.5, 3.1, 5.8, 2.1, 0.0],
                [0.6, 2.9, 5.2, 1.9, 0.0],
                [0.4, 3.2, 5.6, 2.0, 0.0],
            ], dtype=np.float64)
            if sub == 1:
                extra[:, [0, 1, 2]] = extra[:, [2, 0, 1]]
        elif regime == 5:
            # Slot 0 has ZERO-length job for k=0 (tests "A zero-length job still queues behind earlier work"!)
            lag = np.array([0.0, 3.8, 2.2, 4.5], dtype=np.float64)
            extra = np.array([
                [0.0, 1.4, 3.2, 0.8, 0.0],
                [0.6, 2.4, 4.6, 1.5, 0.0],
                [0.3, 1.9, 3.8, 1.2, 0.0],
                [0.8, 2.6, 4.9, 1.7, 0.0],
            ], dtype=np.float64)
        else:
            lag = np.array([2.2, 3.4, 2.8, 3.8], dtype=np.float64) + rng.uniform(-0.3, 0.3, 4)
            lag = np.maximum(lag, 0.0)
            extra = np.array([
                [0.4, 1.6, 3.0, 1.1, 0.0],
                [0.5, 1.9, 3.4, 1.3, 0.0],
                [0.3, 1.5, 2.9, 1.0, 0.0],
                [0.6, 2.1, 3.6, 1.4, 0.0],
            ], dtype=np.float64)

        # Relapse (3, 4) in [0, 1]
        if regime == 2:
            # High relapse on aggressive slots (1, 3), low on gentle slots (0, 2)
            relapse = np.array([
                [0.18, 0.72, 0.22, 0.76],
                [0.24, 0.82, 0.20, 0.74],
                [0.20, 0.75, 0.26, 0.84],
            ], dtype=np.float64)
        else:
            relapse = rng.uniform(0.18, 0.52, size=(3, 4))

        # Prospective exposure reserves (3,) for depths d = 1, 2, 3
        if regime == 2:
            reserve = np.array([0.82, 0.52, 0.34], dtype=np.float64) + (0.04 if sub == 1 else 0.0)
        elif regime == 0:
            reserve = np.array([1.28, 0.86, 0.58], dtype=np.float64)
        elif regime == 5:
            reserve = np.array([0.96, 0.66, 0.44], dtype=np.float64)
        else:
            reserve = np.array([1.12, 0.78, 0.52], dtype=np.float64)

        # Turnaround regular allowance & hard scan deadline limit
        if regime == 0:
            regular = np.array(16.5 + 0.5 * sub, dtype=np.float64)
            limit = np.array(21.5 + 0.5 * sub, dtype=np.float64)
        elif regime == 3:
            regular = np.array(16.0 + 0.5 * sub, dtype=np.float64)
            limit = np.array(22.5 + 0.5 * sub, dtype=np.float64)
        elif regime == 5:
            # Tight scan deadline forcing order-dependent 3/4-view paths
            regular = np.array(14.5 + 0.5 * sub, dtype=np.float64)
            limit = np.array(19.2 + 0.6 * sub, dtype=np.float64)
        else:
            regular = np.array(17.0 + 0.4 * sub, dtype=np.float64)
            limit = np.array(23.5 + 0.5 * sub, dtype=np.float64)

        # Budget (3, 4)
        if idx in CALIBRATED_BUDGETS:
            budget = np.array(CALIBRATED_BUDGETS[idx], dtype=np.float64)
        else:
            # Placeholder base scales before calibration
            budget = np.array([
                [0.26, 0.14, 0.28, 18.0],
                [0.28, 0.12, 0.30, 19.0],
                [0.25, 0.10, 0.32, 20.0],
            ], dtype=np.float64)

        profile = dict(
            bank=bank,
            prior=prior,
            tilt=tilt,
            strain=strain,
            emit=emit,
            slip_emit=slip_emit,
            move=move,
            slip_move=slip_move,
            seconds=seconds,
            energy=energy,
            tau=tau,
            lag=lag,
            extra=extra,
            gain=gain,
            relapse=relapse,
            reserve=reserve,
            regular=regular,
            limit=limit,
            budget=budget,
        )
        _validate_profile_contract(profile)
        profiles.append(profile)

    return profiles
