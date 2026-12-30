"""Independent hidden benchmark scenario generator for 12 clinical/physical regimes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

from ref_physiology import RefPhysioParams

N_STEPS = 288
EPISODES_PER_REGIME = 20
MASTER_SEED = 202614301

REGIME_NAMES: Tuple[str, ...] = (
    "R01_nominal_mixed_cohort",
    "R02_unannounced_meals",
    "R03_misreported_delayed_meals",
    "R04_biphasic_slow_gut",
    "R05_rapid_sensitization_shift",
    "R06_acute_insulin_resistance",
    "R07_bidirectional_regime_switches",
    "R08_sensor_offsets_abrupt_gradual",
    "R09_dropouts_glitches_high_ar1",
    "R10_extreme_kinetics_and_lag",
    "R11_pediatric_and_extreme_habitus",
    "R12_compound_adversarial_stress",
)


@dataclass(frozen=True)
class EpisodeSpec:
    regime: str
    episode_idx: int
    bw: float
    tdi: float
    cr: float
    basal_rate: float
    tau_i: float
    tau_int: float
    tau_m: float
    tau_i_true: float
    tau_m_true: float
    isf_eff: np.ndarray        # shape (288,)
    u_basal_true: np.ndarray   # shape (288,)
    true_carbs_g: np.ndarray   # shape (288,)
    ann_carbs_g: np.ndarray    # shape (288,)
    cgm_noise: np.ndarray      # shape (288,) AR(1) + glitch + offset
    cgm_dropout: np.ndarray    # shape (288,) bool


def _sample_profile(
    rng: np.random.Generator,
    mode: str = "standard",
    ep_idx: int = 0,
) -> Tuple[float, float, float, float, float, float, float]:
    if mode == "extreme_habitus":
        if ep_idx % 2 == 0:
            # Pediatric / lean high-sensitivity patient
            bw = float(rng.uniform(25.5, 38.0))
            tdi = float(np.clip(bw * rng.uniform(0.45, 0.62), 12.0, 22.0))
            cr = float(np.clip(rng.uniform(430.0, 520.0) / tdi, 20.0, 40.0))
            basal_rate = float(np.clip(rng.uniform(0.40, 0.50) * tdi / 1440.0, 0.003, 0.009))
        else:
            # Large insulin-resistant adult
            bw = float(rng.uniform(88.0, 110.0))
            tdi = float(np.clip(bw * rng.uniform(0.65, 0.82), 62.0, 85.0))
            cr = float(np.clip(rng.uniform(380.0, 470.0) / tdi, 5.0, 8.5))
            basal_rate = float(np.clip(rng.uniform(0.45, 0.55) * tdi / 1440.0, 0.020, 0.035))
        tau_i = float(rng.uniform(36.0, 68.0))
        tau_int = float(rng.uniform(6.0, 18.5))
        tau_m = float(rng.uniform(22.0, 52.0))
    else:
        bw = float(rng.uniform(42.0, 96.0))
        tdi = float(np.clip(bw * rng.uniform(0.46, 0.72), 15.0, 78.0))
        cr = float(np.clip(rng.uniform(420.0, 500.0) / tdi, 5.5, 36.0))
        basal_rate = float(np.clip(rng.uniform(0.43, 0.53) * tdi / 1440.0, 0.004, 0.032))
        tau_i = float(rng.uniform(40.0, 64.0))
        if mode == "large_lag":
            tau_int = float(rng.uniform(14.0, 20.0))
        elif mode == "compound":
            tau_int = float(rng.uniform(11.0, 18.5))
        else:
            tau_int = float(rng.uniform(7.0, 15.0))
        tau_m = float(rng.uniform(25.0, 46.0))

    return bw, tdi, cr, basal_rate, tau_i, tau_int, tau_m


def _make_ar1(rng: np.random.Generator, sigma: float, rho: float) -> np.ndarray:
    e = np.empty(N_STEPS, dtype=np.float64)
    innov_std = sigma * np.sqrt(max(1.0 - rho * rho, 1e-6))
    e[0] = rng.normal(0.0, sigma)
    z = rng.normal(0.0, innov_std, size=N_STEPS)
    for k in range(1, N_STEPS):
        e[k] = rho * e[k - 1] + z[k]
    return e


def _add_ramp(arr: np.ndarray, k_start: int, delta: float, ramp_steps: int) -> None:
    ramp_steps = max(1, int(ramp_steps))
    for i in range(ramp_steps):
        idx = k_start + i
        if idx < N_STEPS:
            frac = float(i + 1) / float(ramp_steps)
            arr[idx] += delta * frac
    if k_start + ramp_steps < N_STEPS:
        arr[k_start + ramp_steps:] += delta


def _add_glitches(
    rng: np.random.Generator,
    noise: np.ndarray,
    dropout: np.ndarray,
    n_glitches: int,
    mag_lo: float,
    mag_hi: float,
    avoid_mask: np.ndarray | None = None,
) -> None:
    placed = 0
    attempts = 0
    while placed < n_glitches and attempts < 200:
        attempts += 1
        k = int(rng.integers(6, N_STEPS - 4))
        if dropout[k]:
            continue
        if avoid_mask is not None and avoid_mask[k]:
            continue
        sign = 1.0 if rng.random() < 0.5 else -1.0
        noise[k] += sign * float(rng.uniform(mag_lo, mag_hi))
        placed += 1


def _add_dropouts(
    rng: np.random.Generator,
    dropout: np.ndarray,
    n_windows: int,
    len_lo: int,
    len_hi: int,
) -> None:
    centers = np.linspace(26, N_STEPS - 24, n_windows) if n_windows > 1 else [rng.integers(36, 230)]
    for c in centers:
        dur = int(rng.integers(len_lo, len_hi + 1))
        k0 = int(np.clip(int(c) + int(rng.integers(-18, 19)), 8, N_STEPS - dur - 4))
        dropout[k0 : k0 + dur] = True


def _add_offset(
    rng: np.random.Generator,
    noise: np.ndarray,
    offset_mask: np.ndarray,
    k0: int,
    dur: int,
    amp: float,
    gradual: bool,
) -> None:
    k_end = min(N_STEPS, k0 + dur)
    if gradual and dur >= 5:
        rec = int(rng.integers(2, 4))  # 2 or 3 steps recovery
        hold_end = max(k0 + 1, k_end - rec)
        noise[k0:hold_end] += amp
        for j in range(rec):
            idx = hold_end + j
            if idx < N_STEPS:
                frac = float(rec - j) / float(rec + 1)
                noise[idx] += amp * frac
        offset_mask[k0:min(N_STEPS, hold_end + rec)] = True
    else:
        noise[k0:k_end] += amp
        offset_mask[k0:k_end] = True


def _place_meals(
    rng: np.random.Generator,
    k_carb: float,
    n_primary: int,
    load_lo: float,
    load_hi: float,
    announced: bool,
    err_lo: float,
    err_hi: float,
    delay_lo: int,
    delay_hi: int,
    biphasic_indices: Tuple[int, ...] = (),
    unannounced_indices: Tuple[int, ...] = (),
    extreme_misreport: bool = False,
    add_snack: bool = True,
    snack_lo: float = 38.0,
    snack_hi: float = 68.0,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    true_carbs = np.zeros(N_STEPS, dtype=np.float64)
    ann_carbs = np.zeros(N_STEPS, dtype=np.float64)

    windows = [(26, 52), (104, 134), (192, 224)]
    meal_times: List[int] = []

    for idx in range(n_primary):
        lo, hi = windows[idx]
        k_on = int(rng.integers(lo, hi + 1))
        meal_times.append(k_on)
        total_load = float(rng.uniform(load_lo, load_hi))
        total_g = total_load / k_carb

        if idx in biphasic_indices:
            f1 = float(rng.uniform(0.55, 0.68))
            g1 = total_g * f1
            g2 = total_g * (1.0 - f1)
            k2 = k_on + int(rng.integers(8, 16))  # 40..75 min later
            true_carbs[k_on] += g1
            if k2 < N_STEPS:
                true_carbs[k2] += g2
        else:
            true_carbs[k_on] += total_g

        if announced and (idx not in unannounced_indices):
            if extreme_misreport:
                if rng.random() < 0.5:
                    ratio = float(rng.uniform(0.55, 0.74))
                else:
                    ratio = float(rng.uniform(1.35, 1.70))
            else:
                ratio = float(rng.uniform(err_lo, err_hi))
            delay = int(rng.integers(delay_lo, delay_hi + 1))
            k_ann = min(N_STEPS - 1, k_on + delay)
            ann_carbs[k_ann] += total_g * ratio

    if add_snack:
        k_sn = int(rng.integers(156, 178))
        sn_load = float(rng.uniform(snack_lo, snack_hi))
        true_carbs[k_sn] += sn_load / k_carb

    return true_carbs, ann_carbs, meal_times


def _build_episode(regime: str, ep_idx: int, rng: np.random.Generator) -> EpisodeSpec:
    # 1. Sample nominal patient profile
    if regime == "R11_pediatric_and_extreme_habitus":
        prof_mode = "extreme_habitus"
    elif regime == "R10_extreme_kinetics_and_lag":
        prof_mode = "large_lag"
    elif regime == "R12_compound_adversarial_stress":
        prof_mode = "compound"
    else:
        prof_mode = "standard"

    bw, tdi, cr, basal_rate, tau_i, tau_int, tau_m = _sample_profile(rng, prof_mode, ep_idx)
    p = RefPhysioParams.from_clinical(tdi=tdi, cr=cr, cf=1800.0 / tdi, bw=bw, basal_rate=basal_rate)
    p.tau_i = tau_i
    p.tau_int = tau_int
    p.tau_m = tau_m

    t_hours = np.arange(N_STEPS, dtype=np.float64) * (5.0 / 60.0)
    phase = float(rng.uniform(0.0, 2.0 * np.pi))

    # Defaults for true hidden physiology
    isf_mult = np.ones(N_STEPS, dtype=np.float64)
    basal_mult = np.ones(N_STEPS, dtype=np.float64)
    tau_i_mult = float(rng.uniform(0.82, 1.20))
    tau_m_mult = float(rng.uniform(0.82, 1.20))

    # Defaults for CGM artifacts
    sigma = float(rng.uniform(2.3, 3.6))
    rho = float(rng.uniform(0.42, 0.62))
    dropout = np.zeros(N_STEPS, dtype=bool)
    offset_mask = np.zeros(N_STEPS, dtype=bool)

    if regime == "R01_nominal_mixed_cohort":
        isf_base = float(rng.uniform(0.84, 1.18))
        basal_base = float(rng.uniform(0.85, 1.16))
        isf_mult[:] = isf_base * (1.0 + float(rng.uniform(0.04, 0.09)) * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        basal_mult[:] = basal_base * (1.0 - float(rng.uniform(0.03, 0.08)) * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        true_carbs, ann_carbs, _ = _place_meals(
            rng, p.k_carb, 3, 112.0, 195.0,
            announced=True, err_lo=0.80, err_hi=1.24, delay_lo=0, delay_hi=1,
            add_snack=(rng.random() < 0.7), snack_lo=34.0, snack_hi=58.0,
        )
        noise = _make_ar1(rng, sigma, rho)
        if rng.random() < 0.6:
            _add_dropouts(rng, dropout, 1, 2, 3)
        _add_glitches(rng, noise, dropout, 1, 22.0, 34.0)

    elif regime == "R02_unannounced_meals":
        isf_base = float(rng.uniform(0.82, 1.20))
        basal_base = float(rng.uniform(0.84, 1.18))
        isf_mult[:] = isf_base * (1.0 + 0.08 * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        basal_mult[:] = basal_base * (1.0 - 0.07 * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        true_carbs, ann_carbs, _ = _place_meals(
            rng, p.k_carb, 3, 102.0, 172.0,
            announced=False, err_lo=1.0, err_hi=1.0, delay_lo=0, delay_hi=0,
            add_snack=(rng.random() < 0.5), snack_lo=30.0, snack_hi=52.0,
        )
        noise = _make_ar1(rng, float(rng.uniform(2.2, 3.4)), float(rng.uniform(0.45, 0.64)))
        if rng.random() < 0.6:
            _add_dropouts(rng, dropout, 1, 2, 4)
        _add_glitches(rng, noise, dropout, 1, 25.0, 42.0)

    elif regime == "R03_misreported_delayed_meals":
        isf_base = float(rng.uniform(0.80, 1.22))
        basal_base = float(rng.uniform(0.82, 1.20))
        isf_mult[:] = isf_base * (1.0 + 0.09 * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        basal_mult[:] = basal_base * (1.0 - 0.08 * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        true_carbs, ann_carbs, _ = _place_meals(
            rng, p.k_carb, 3, 112.0, 198.0,
            announced=True, err_lo=0.55, err_hi=1.70, delay_lo=1, delay_hi=4,
            extreme_misreport=True, add_snack=(rng.random() < 0.7), snack_lo=34.0, snack_hi=58.0,
        )
        noise = _make_ar1(rng, float(rng.uniform(2.5, 3.8)), float(rng.uniform(0.45, 0.65)))
        _add_dropouts(rng, dropout, 1, 2, 5)
        _add_glitches(rng, noise, dropout, 2, 26.0, 46.0)

    elif regime == "R04_biphasic_slow_gut":
        isf_base = float(rng.uniform(0.80, 1.22))
        basal_base = float(rng.uniform(0.82, 1.20))
        isf_mult[:] = isf_base * (1.0 + 0.08 * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        basal_mult[:] = basal_base * (1.0 - 0.07 * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        tau_m_mult = float(rng.uniform(1.12, 1.42))
        tau_i_mult = float(rng.uniform(0.80, 1.25))
        true_carbs, ann_carbs, _ = _place_meals(
            rng, p.k_carb, 3, 130.0, 212.0,
            announced=True, err_lo=0.75, err_hi=1.30, delay_lo=0, delay_hi=2,
            biphasic_indices=(0, 1, 2), add_snack=(rng.random() < 0.5), snack_lo=32.0, snack_hi=54.0,
        )
        noise = _make_ar1(rng, float(rng.uniform(2.3, 3.6)), float(rng.uniform(0.45, 0.65)))
        if rng.random() < 0.6:
            _add_dropouts(rng, dropout, 1, 2, 4)
        _add_glitches(rng, noise, dropout, 1, 25.0, 44.0)

    elif regime == "R05_rapid_sensitization_shift":
        isf_base = float(rng.uniform(0.86, 1.12))
        basal_base = float(rng.uniform(0.90, 1.14))
        isf_mult[:] = isf_base * (1.0 + 0.06 * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        basal_mult[:] = basal_base * (1.0 - 0.05 * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        k_shift = int(rng.integers(72, 168))
        ramp = int(rng.integers(1, 4))
        d_isf = float(rng.uniform(0.38, 0.56))
        d_bas = -float(rng.uniform(0.22, 0.34))
        _add_ramp(isf_mult, k_shift, d_isf, ramp)
        _add_ramp(basal_mult, k_shift, d_bas, ramp)
        # Optional partial recovery later
        k_rec = k_shift + int(rng.integers(48, 84))
        if k_rec < N_STEPS - 20:
            _add_ramp(isf_mult, k_rec, -0.45 * d_isf, 3)
            _add_ramp(basal_mult, k_rec, -0.45 * d_bas, 3)
        true_carbs, ann_carbs, _ = _place_meals(
            rng, p.k_carb, 3, 110.0, 188.0,
            announced=True, err_lo=0.75, err_hi=1.35, delay_lo=0, delay_hi=2,
            add_snack=(rng.random() < 0.7), snack_lo=32.0, snack_hi=55.0,
        )
        noise = _make_ar1(rng, float(rng.uniform(2.4, 3.8)), float(rng.uniform(0.45, 0.65)))
        _add_dropouts(rng, dropout, 1, 2, 4)
        _add_glitches(rng, noise, dropout, 1, 25.0, 45.0)

    elif regime == "R06_acute_insulin_resistance":
        isf_base = float(rng.uniform(0.86, 1.10))
        basal_base = float(rng.uniform(0.92, 1.14))
        # Dawn phenomenon + acute resistance shift
        isf_mult[:] = isf_base * (1.0 - 0.08 * np.cos(2.0 * np.pi * (t_hours - 6.0) / 24.0))
        basal_mult[:] = basal_base * (1.0 + 0.08 * np.cos(2.0 * np.pi * (t_hours - 6.0) / 24.0))
        k_shift = int(rng.integers(42, 132))
        ramp = int(rng.integers(1, 4))
        d_isf = -float(rng.uniform(0.28, 0.42))
        d_bas = float(rng.uniform(0.20, 0.34))
        _add_ramp(isf_mult, k_shift, d_isf, ramp)
        _add_ramp(basal_mult, k_shift, d_bas, ramp)
        true_carbs, ann_carbs, _ = _place_meals(
            rng, p.k_carb, 3, 104.0, 174.0,
            announced=True, err_lo=0.72, err_hi=1.25, delay_lo=0, delay_hi=2,
            add_snack=(rng.random() < 0.6), snack_lo=32.0, snack_hi=54.0,
        )
        noise = _make_ar1(rng, float(rng.uniform(2.4, 3.8)), float(rng.uniform(0.45, 0.65)))
        _add_dropouts(rng, dropout, 1, 2, 4)
        _add_glitches(rng, noise, dropout, 1, 25.0, 45.0)

    elif regime == "R07_bidirectional_regime_switches":
        isf_base = float(rng.uniform(0.88, 1.12))
        basal_base = float(rng.uniform(0.88, 1.12))
        isf_mult[:] = isf_base * (1.0 + 0.07 * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        basal_mult[:] = basal_base * (1.0 - 0.06 * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        k1 = int(rng.integers(48, 96))
        k2 = int(rng.integers(156, 210))
        r1 = int(rng.integers(1, 4))
        r2 = int(rng.integers(1, 4))
        if ep_idx % 2 == 0:
            # Resistance first, then sensitization
            _add_ramp(isf_mult, k1, -float(rng.uniform(0.26, 0.38)), r1)
            _add_ramp(basal_mult, k1, float(rng.uniform(0.18, 0.30)), r1)
            _add_ramp(isf_mult, k2, float(rng.uniform(0.55, 0.78)), r2)
            _add_ramp(basal_mult, k2, -float(rng.uniform(0.38, 0.52)), r2)
        else:
            # Sensitization first, then resistance
            _add_ramp(isf_mult, k1, float(rng.uniform(0.32, 0.48)), r1)
            _add_ramp(basal_mult, k1, -float(rng.uniform(0.18, 0.28)), r1)
            _add_ramp(isf_mult, k2, -float(rng.uniform(0.55, 0.76)), r2)
            _add_ramp(basal_mult, k2, float(rng.uniform(0.36, 0.52)), r2)
        true_carbs, ann_carbs, _ = _place_meals(
            rng, p.k_carb, 3, 108.0, 182.0,
            announced=True, err_lo=0.75, err_hi=1.30, delay_lo=0, delay_hi=2,
            biphasic_indices=(1,), add_snack=(rng.random() < 0.7), snack_lo=32.0, snack_hi=54.0,
        )
        noise = _make_ar1(rng, float(rng.uniform(2.4, 3.8)), float(rng.uniform(0.45, 0.65)))
        _add_dropouts(rng, dropout, 1, 2, 4)
        _add_glitches(rng, noise, dropout, 2, 25.0, 46.0)

    elif regime == "R08_sensor_offsets_abrupt_gradual":
        isf_base = float(rng.uniform(0.84, 1.18))
        basal_base = float(rng.uniform(0.85, 1.16))
        isf_mult[:] = isf_base * (1.0 + 0.07 * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        basal_mult[:] = basal_base * (1.0 - 0.06 * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        true_carbs, ann_carbs, _ = _place_meals(
            rng, p.k_carb, 3, 110.0, 188.0,
            announced=True, err_lo=0.80, err_hi=1.25, delay_lo=0, delay_hi=2,
            add_snack=(rng.random() < 0.7), snack_lo=32.0, snack_hi=55.0,
        )
        noise = _make_ar1(rng, float(rng.uniform(2.2, 3.5)), float(rng.uniform(0.45, 0.65)))
        # Two sustained offsets: one positive, one negative; mix of abrupt and gradual recovery
        signs = (1.0, -1.0) if (ep_idx % 2 == 0) else (-1.0, 1.0)
        k_o1 = int(rng.integers(58, 100))
        d_o1 = int(rng.integers(8, 17))
        a_o1 = signs[0] * float(rng.uniform(28.0, 52.0))
        _add_offset(rng, noise, offset_mask, k_o1, d_o1, a_o1, gradual=(ep_idx % 3 == 0))

        k_o2 = int(rng.integers(168, 224))
        d_o2 = int(rng.integers(8, 17))
        a_o2 = signs[1] * float(rng.uniform(28.0, 52.0))
        _add_offset(rng, noise, offset_mask, k_o2, d_o2, a_o2, gradual=(ep_idx % 3 != 0))

        _add_glitches(rng, noise, dropout, 2, 30.0, 62.0, avoid_mask=offset_mask)

    elif regime == "R09_dropouts_glitches_high_ar1":
        isf_base = float(rng.uniform(0.82, 1.20))
        basal_base = float(rng.uniform(0.84, 1.18))
        isf_mult[:] = isf_base * (1.0 + 0.08 * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        basal_mult[:] = basal_base * (1.0 - 0.07 * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        true_carbs, ann_carbs, _ = _place_meals(
            rng, p.k_carb, 3, 110.0, 188.0,
            announced=True, err_lo=0.76, err_hi=1.28, delay_lo=0, delay_hi=2,
            add_snack=(rng.random() < 0.7), snack_lo=32.0, snack_hi=55.0,
        )
        noise = _make_ar1(rng, float(rng.uniform(3.6, 5.0)), float(rng.uniform(0.62, 0.75)))
        _add_dropouts(rng, dropout, 3, 5, 8)
        _add_glitches(rng, noise, dropout, 5, 35.0, 78.0)

    elif regime == "R10_extreme_kinetics_and_lag":
        isf_base = float(rng.uniform(0.76, 1.28))
        basal_base = float(rng.uniform(0.78, 1.26))
        isf_mult[:] = isf_base * (1.0 + 0.09 * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        basal_mult[:] = basal_base * (1.0 - 0.08 * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        tau_i_mult = float(rng.uniform(0.65, 0.76)) if (ep_idx % 2 == 0) else float(rng.uniform(1.28, 1.45))
        tau_m_mult = float(rng.uniform(0.68, 0.78)) if ((ep_idx // 2) % 2 == 0) else float(rng.uniform(1.26, 1.42))
        true_carbs, ann_carbs, _ = _place_meals(
            rng, p.k_carb, 3, 112.0, 190.0,
            announced=True, err_lo=0.75, err_hi=1.32, delay_lo=0, delay_hi=3,
            add_snack=(rng.random() < 0.7), snack_lo=32.0, snack_hi=55.0,
        )
        noise = _make_ar1(rng, float(rng.uniform(2.5, 4.0)), float(rng.uniform(0.50, 0.68)))
        _add_dropouts(rng, dropout, 1, 3, 5)
        _add_glitches(rng, noise, dropout, 2, 28.0, 50.0)

    elif regime == "R11_pediatric_and_extreme_habitus":
        isf_base = float(rng.uniform(0.74, 1.32))
        basal_base = float(rng.uniform(0.76, 1.28))
        isf_mult[:] = isf_base * (1.0 + 0.10 * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        basal_mult[:] = basal_base * (1.0 - 0.09 * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        tau_i_mult = float(rng.uniform(0.75, 1.30))
        tau_m_mult = float(rng.uniform(0.75, 1.30))
        true_carbs, ann_carbs, _ = _place_meals(
            rng, p.k_carb, 3, 110.0, 190.0,
            announced=True, err_lo=0.72, err_hi=1.38, delay_lo=0, delay_hi=2,
            biphasic_indices=(2,), add_snack=(rng.random() < 0.7), snack_lo=32.0, snack_hi=55.0,
        )
        noise = _make_ar1(rng, float(rng.uniform(2.5, 3.9)), float(rng.uniform(0.45, 0.66)))
        _add_dropouts(rng, dropout, 1, 3, 6)
        k_off = int(rng.integers(140, 210))
        amp = (1.0 if rng.random() < 0.5 else -1.0) * float(rng.uniform(24.0, 40.0))
        _add_offset(rng, noise, offset_mask, k_off, int(rng.integers(6, 11)), amp, gradual=(ep_idx % 2 == 0))
        _add_glitches(rng, noise, dropout, 2, 26.0, 50.0, avoid_mask=offset_mask)

    elif regime == "R12_compound_adversarial_stress":
        isf_base = float(rng.uniform(0.80, 1.22))
        basal_base = float(rng.uniform(0.82, 1.20))
        isf_mult[:] = isf_base * (1.0 + 0.09 * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        basal_mult[:] = basal_base * (1.0 - 0.08 * np.sin(2.0 * np.pi * t_hours / 24.0 + phase))
        k_shift = int(rng.integers(78, 174))
        ramp = int(rng.integers(1, 4))
        if ep_idx % 2 == 0:
            _add_ramp(isf_mult, k_shift, float(rng.uniform(0.28, 0.42)), ramp)
            _add_ramp(basal_mult, k_shift, -float(rng.uniform(0.16, 0.26)), ramp)
        else:
            _add_ramp(isf_mult, k_shift, -float(rng.uniform(0.24, 0.36)), ramp)
            _add_ramp(basal_mult, k_shift, float(rng.uniform(0.16, 0.28)), ramp)
        tau_i_mult = float(rng.uniform(0.72, 1.35))
        tau_m_mult = float(rng.uniform(0.74, 1.35))
        true_carbs, ann_carbs, _ = _place_meals(
            rng, p.k_carb, 3, 108.0, 182.0,
            announced=True, err_lo=0.60, err_hi=1.62, delay_lo=1, delay_hi=4,
            biphasic_indices=(0,), unannounced_indices=(1,),
            add_snack=(rng.random() < 0.6), snack_lo=32.0, snack_hi=54.0,
        )
        noise = _make_ar1(rng, float(rng.uniform(3.0, 4.4)), float(rng.uniform(0.55, 0.72)))
        _add_dropouts(rng, dropout, 1, 5, 7)
        k_off = int(rng.integers(150, 226))
        amp = (1.0 if rng.random() < 0.5 else -1.0) * float(rng.uniform(28.0, 46.0))
        _add_offset(rng, noise, offset_mask, k_off, int(rng.integers(8, 14)), amp, gradual=(ep_idx % 2 == 1))
        _add_glitches(rng, noise, dropout, 2, 30.0, 58.0, avoid_mask=offset_mask)

    else:
        raise ValueError(f"Unknown regime: {regime}")

    # Strictly enforce contract bounds on true hidden physiology
    isf_eff = np.clip(isf_mult, 0.55, 1.65) * p.isf_0
    u_basal_true = np.clip(basal_mult, 0.65, 1.42) * p.u_basal
    tau_i_true = float(np.clip(tau_i_mult * tau_i, 30.0, 84.0))
    tau_m_true = float(np.clip(tau_m_mult * tau_m, 18.0, 66.0))

    return EpisodeSpec(
        regime=regime,
        episode_idx=ep_idx,
        bw=bw,
        tdi=tdi,
        cr=cr,
        basal_rate=basal_rate,
        tau_i=tau_i,
        tau_int=tau_int,
        tau_m=tau_m,
        tau_i_true=tau_i_true,
        tau_m_true=tau_m_true,
        isf_eff=isf_eff,
        u_basal_true=u_basal_true,
        true_carbs_g=true_carbs,
        ann_carbs_g=ann_carbs,
        cgm_noise=noise,
        cgm_dropout=dropout,
    )


def generate_all_episodes() -> Tuple[List[EpisodeSpec], List[Tuple[str, int]]]:
    """Generate 12 regimes x 20 independent episodes and 12 out-of-order replay keys."""
    episodes: List[EpisodeSpec] = []
    for r_idx, regime in enumerate(REGIME_NAMES):
        ss = np.random.SeedSequence([MASTER_SEED, r_idx])
        child_seeds = ss.spawn(EPISODES_PER_REGIME)
        for ep_idx, cs in enumerate(child_seeds):
            rng = np.random.default_rng(cs)
            episodes.append(_build_episode(regime, ep_idx, rng))

    # One replay episode per regime, scheduled in reverse/permuted order
    rng_rep = np.random.default_rng(MASTER_SEED + 99991)
    replay_keys: List[Tuple[str, int]] = []
    for r_idx, regime in enumerate(REGIME_NAMES):
        ep_pick = int(rng_rep.integers(0, EPISODES_PER_REGIME))
        replay_keys.append((regime, ep_pick))
    # Reverse and rotate so order is guaranteed completely different from original run
    replay_keys = list(reversed(replay_keys))
    replay_keys = replay_keys[5:] + replay_keys[:5]
    return episodes, replay_keys
