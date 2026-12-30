"""Independent hidden 12-regime cohort generator strictly following CONTRACT.md."""
import numpy as np

# 12 distinct clinical / physiological regimes (40 cases each = 480 total)
# Varying chamber mechanics, pericardial constraint, resistance, compliance,
# valve disease, rhythm, and the beat-2 loading transition.
REGIME_SPECS = [
    (
        "normotensive_baseline",
        {},
        {"HR": (1.10, 1.22), "R_SA": (1.08, 1.22), "R_PA": (1.05, 1.18)},
    ),
    (
        "systolic_hf",
        {"k_act_LV": 0.72, "k_pas_LV": 1.15, "Vw_LV": 0.92, "R_SA": 1.12},
        {"HR": (1.12, 1.24), "R_SA": (0.80, 0.92), "R_PA": (1.06, 1.20)},
    ),
    (
        "diastolic_stiff",
        {"k_pas_LV": 1.65, "k_act_LV": 1.10, "LEp": 1.35, "C_SA": 0.85},
        {"HR": (1.10, 1.22), "R_SA": (1.16, 1.30), "R_PA": (1.04, 1.16)},
    ),
    (
        "pulm_hypertension",
        {"R_PA": 1.95, "C_PA": 0.68, "k_act_RV": 1.38, "Vw_RV": 1.18, "k_pas_RV": 1.25},
        {"HR": (1.08, 1.20), "R_SA": (0.95, 1.12), "R_PA": (1.14, 1.28)},
    ),
    (
        "pericardial_constriction",
        {"K1": 2.80, "expPeri": 1.25, "Vh0": 0.96, "k_pas_RV": 1.20},
        {"HR": (1.14, 1.26), "R_SA": (1.06, 1.20), "R_PA": (1.08, 1.22)},
    ),
    (
        "mitral_regurg",
        {"R_m_c": 0.45, "k_act_LV": 1.08, "C_PV": 1.15, "LEp": 0.90},
        {"HR": (1.06, 1.18), "R_SA": (1.14, 1.28), "R_PA": (1.06, 1.18)},
    ),
    (
        "tricuspid_regurg",
        {"R_t_c": 0.45, "k_act_RV": 1.12, "C_SV": 1.10, "R_PA": 1.20},
        {"HR": (1.08, 1.22), "R_SA": (1.02, 1.16), "R_PA": (1.14, 1.28)},
    ),
    (
        "aortic_stenosis",
        {"R_a_o": 2.60, "k_act_LV": 1.22, "Vw_LV": 1.16, "k_pas_LV": 1.25},
        {"HR": (1.14, 1.26), "R_SA": (0.82, 0.94), "R_PA": (1.04, 1.16)},
    ),
    (
        "systemic_hypertension",
        {"R_SA": 1.38, "C_SA": 0.72, "k_act_LV": 1.18, "k_pas_LV": 1.15},
        {"HR": (0.84, 0.96), "R_SA": (1.12, 1.26), "R_PA": (1.02, 1.14)},
    ),
    (
        "tachycardia_stress",
        {"HR": 1.32, "tau_TS": 1.06, "tau_TR": 1.06, "k_act_LV": 1.12, "k_act_RV": 1.10},
        {"HR": (1.08, 1.20), "R_SA": (0.80, 0.92), "R_PA": (1.08, 1.22)},
    ),
    (
        "bradycardia_high_sv",
        {"HR": 0.78, "tau_TS": 0.94, "tau_TR": 0.94, "C_SA": 1.22, "C_PA": 1.18},
        {"HR": (1.20, 1.34), "R_SA": (1.10, 1.24), "R_PA": (1.06, 1.18)},
    ),
    (
        "biventricular_mixed",
        {"k_act_LV": 0.82, "k_act_RV": 0.82, "R_PA": 1.45, "K1": 2.10, "R_m_c": 0.65, "R_t_c": 0.65},
        {"HR": (1.12, 1.24), "R_SA": (1.12, 1.26), "R_PA": (1.12, 1.26)},
    ),
]

CASES_PER_REGIME = 40
U_DRIFT = 2.0 * np.arange(24, dtype=np.float64) / 23.0 - 1.0
INSTRUMENT_FOR_CHANNEL = (0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 2, 2)


def _linear_interp_beat1(y_beat1: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Linearly interpolate first-beat channels 0..11 at real frame coords in [1, 96]."""
    idx = coords - 1.0
    lo = np.clip(np.floor(idx).astype(np.int64), 0, 95)
    hi = np.clip(np.ceil(idx).astype(np.int64), 0, 95)
    w = idx - lo
    out = np.empty((12, 24), dtype=np.float64)
    for c in range(12):
        out[c] = (1.0 - w[c]) * y_beat1[lo[c], c] + w[c] * y_beat1[hi[c], c]
    return out


def generate_cohort(ref_engine, master_seed: int = 20260719):
    """Generate 480 independent hidden cases (12 regimes x 40 cases)."""
    rng = np.random.default_rng(master_seed)
    p0, x0 = ref_engine.phantom()

    regime_bases = []
    for name, mults, load_ranges in REGIME_SPECS:
        p = p0.copy()
        for k, m in mults.items():
            p[k] = float(p[k] * m)
        x = x0.copy()
        for _ in range(12):
            xs, _ = ref_engine.simulate(p, x)
            x = xs[-1].copy()
        regime_bases.append((name, p, x, load_ranges))

    rel_sigma = np.array(
        [0.040] * 6
        + [0.046] * 2
        + [0.054] * 4,
        dtype=np.float64,
    )

    base_grid = np.linspace(5.0, 92.0, 24, dtype=np.float64)
    cohort = []
    case_id = 0

    for reg_idx, (reg_name, reg_p, reg_init, load_ranges) in enumerate(regime_bases):
        for _ in range(CASES_PER_REGIME):
            p_base = reg_p.copy()
            for k in ("HR", "C_SV", "C_PV", "R_tSA", "R_tPA", "LEa", "REa"):
                p_base[k] = float(p_base[k] * np.exp(rng.uniform(-0.04, 0.04)))

            x_init = reg_init.copy()
            for _ in range(2):
                xs, _ = ref_engine.simulate(p_base, x_init)
                x_init = xs[-1].copy()

            load = {
                k: float(rng.uniform(lo, hi))
                for k, (lo, hi) in load_ranges.items()
            }

            z_true = rng.uniform(-0.30, 0.30, size=11).astype(np.float64)
            tmp_case = {"base": p_base, "init": x_init, "load": load}
            states_true, obs_true = ref_engine.predict(tmp_case, z_true)

            assert np.all(np.isfinite(states_true)) and np.all(np.isfinite(obs_true))
            assert np.all(states_true[:, 0] < 0.0)
            assert np.all(states_true[:, 2:] > 0.0)
            assert np.all(obs_true[:, :6] > 0.0)

            _, obs_nom = ref_engine.simulate(p_base, x_init)
            nom_std = np.maximum(obs_nom[:, :12].std(axis=0), 1e-3)
            sigma = (rel_sigma * nom_std * rng.uniform(0.92, 1.08, size=12)).astype(np.float64)

            time_arr = np.empty((12, 24), dtype=np.float64)
            for c in range(12):
                jitter = rng.uniform(-0.45, 0.45, size=24)
                t_c = np.sort(np.clip(base_grid + jitter, 4.5, 92.5))
                for j in range(1, 24):
                    if t_c[j] <= t_c[j - 1] + 1e-3:
                        t_c[j] = min(92.5, t_c[j - 1] + 1e-3)
                time_arr[c] = t_c

            a_inst = rng.uniform(-2.4, 2.4, size=3)
            b_inst = rng.uniform(-0.6, 0.6, size=3)
            actual_time = np.empty((12, 24), dtype=np.float64)
            for c in range(12):
                inst = INSTRUMENT_FOR_CHANNEL[c]
                actual_time[c] = time_arr[c] + a_inst[inst] + b_inst[inst] * U_DRIFT
            assert np.all(actual_time >= 1.0) and np.all(actual_time <= 96.0)

            clean = _linear_interp_beat1(obs_true[:96], actual_time)

            modes = np.empty((12, 24, 3), dtype=np.float64)
            for c in range(12):
                ph1 = rng.uniform(0.0, 2.0 * np.pi)
                ph2 = rng.uniform(0.0, 2.0 * np.pi)
                modes[c, :, 0] = rng.uniform(1.8, 3.0) * np.ones(24)
                modes[c, :, 1] = rng.uniform(1.8, 3.0) * U_DRIFT
                modes[c, :, 2] = (
                    rng.uniform(1.6, 2.8) * np.cos(np.pi * U_DRIFT + ph1)
                    + 0.35 * np.sin(2.0 * np.pi * U_DRIFT + ph2)
                )

            motion = (
                rng.choice([-1.0, 1.0], size=12) * rng.uniform(1.6, 2.8, size=12)
            ).astype(np.float64)

            noise = rng.standard_normal((12, 24))
            g_modes = rng.standard_normal((12, 3))
            noise += np.einsum("cjm,cm->cj", modes, g_modes)
            m_gate = rng.standard_normal(24)
            noise += motion[:, None] * m_gate[None, :]

            for pair in range(6):
                w = int(rng.integers(6, 11))
                s = int(rng.integers(1, 24 - w))
                for c in (2 * pair, 2 * pair + 1):
                    sign = -1.0 if rng.random() < 0.5 else 1.0
                    mag = float(rng.uniform(6.0, 13.0))
                    noise[c, s : s + w] += sign * mag

            value = clean + sigma[:, None] * noise
            for c in range(12):
                picked = rng.choice(24, size=6, replace=False)
                for j_imp in picked[:2]:
                    sign = -1.0 if rng.random() < 0.5 else 1.0
                    mag = float(rng.uniform(9.0, 19.0))
                    value[c, j_imp] += sigma[c] * sign * mag
                for j_nan in picked[2:]:
                    value[c, j_nan] = np.nan

            public = {
                "base": p_base,
                "init": x_init.astype(np.float64),
                "load": load,
                "time": time_arr,
                "value": value.astype(np.float64),
                "sigma": sigma,
                "modes": modes,
                "motion": motion,
            }
            cohort.append({
                "case_id": case_id,
                "regime_idx": reg_idx,
                "regime": reg_name,
                "public": public,
                "z_true": z_true,
                "states_true": states_true,
                "obs_true": obs_true,
            })
            case_id += 1

    return cohort
