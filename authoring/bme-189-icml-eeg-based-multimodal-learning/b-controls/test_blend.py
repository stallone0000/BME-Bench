"""Fast 4-regime test of balanced PSG motif geometry + uncertainty calibration."""
import numpy as np
import torch
from nets.HMultimodalNet import HMultimodalNet
from verify_math import exact_loglik_and_posterior
from calibrate_regimes import (
    CEILINGS, patch_model_exact, make_structured_cov, make_source_transitions,
    compute_tables, score_tracks,
    solve_reference_two_track, solve_single_track_mmse, solve_wave_only_two_track
)
from sweep_calibrate import solve_greedy_two_track, build_calibrated_12_configs


def make_balanced_psg_waves(rng, blend_alpha=0.55, variant=0):
    """Physiological 100Hz sleep EEG/EOG/EMG motifs with balanced RMS and transitional motif-1."""
    t = np.arange(100, dtype=np.float64) / 100.0
    f_jit = rng.uniform(0.92, 1.08, size=10)
    ph = rng.uniform(0, 2 * np.pi, size=10)

    def unit_rms(v):
        return v / np.sqrt(np.mean(v ** 2))

    waves = np.zeros((3, 3, 100), dtype=np.float64)

    # Lead 0 (EEG): 0=delta/K-complex, 2=alpha/beta/sawtooth, 1=transitional theta+spindle blend
    e0 = unit_rms(1.1 * np.sin(2 * np.pi * 1.5 * f_jit[0] * t + ph[0])
                  + 0.6 * np.sin(2 * np.pi * 3.2 * f_jit[1] * t + ph[1]))
    e2 = unit_rms(0.9 * np.sin(2 * np.pi * 9.5 * f_jit[2] * t + ph[2])
                  + 0.6 * np.sin(2 * np.pi * 16.0 * f_jit[3] * t + ph[3]))
    env_sp = np.exp(-0.5 * ((t - rng.uniform(0.38, 0.62)) / 0.16) ** 2)
    e1_uniq = unit_rms(env_sp * np.sin(2 * np.pi * 13.0 * f_jit[4] * t + ph[4]))
    # Transitional motif 1: blend of (e0 + e2)/2 + unique spindle component
    e1 = unit_rms(blend_alpha * 0.5 * (e0 + e2) + (1.0 - blend_alpha) * e1_uniq)
    waves[0] = np.stack([e0, e1, e2]) * rng.uniform(0.92, 1.08, size=(3, 1))

    # Lead 1 (EOG): 0=slow drift A, 2=rapid saccade deflection, 1=rolling eye movement blend
    o0 = unit_rms(np.sin(2 * np.pi * 0.6 * f_jit[5] * t + ph[5])
                  + 0.35 * np.cos(2 * np.pi * 1.5 * t + ph[6]))
    c1 = rng.uniform(0.25, 0.42)
    c2 = c1 + rng.uniform(0.20, 0.32)
    o2 = unit_rms(np.exp(-0.5 * ((t - c1) / 0.065) ** 2)
                  - 0.9 * np.exp(-0.5 * ((t - c2) / 0.075) ** 2))
    o1_uniq = unit_rms(np.sin(2 * np.pi * 2.2 * f_jit[6] * t + ph[7]))
    o1 = unit_rms(blend_alpha * 0.5 * (o0 + o2) + (1.0 - blend_alpha) * o1_uniq)
    waves[1] = np.stack([o0, o1, o2]) * rng.uniform(0.92, 1.08, size=(3, 1))

    # Lead 2 (EMG): 0=low-freq tonic, 2=high-freq phasic burst, 1=mixed tonic blend
    m0 = unit_rms(np.sin(2 * np.pi * 14.0 * f_jit[7] * t + ph[8])
                  + 0.6 * np.sin(2 * np.pi * 21.0 * t + ph[9]))
    env_tw = np.exp(-0.5 * ((t - rng.uniform(0.32, 0.68)) / 0.14) ** 2)
    m2 = unit_rms(env_tw * (np.sin(2 * np.pi * 28.0 * f_jit[8] * t + 0.3)
                            + 0.8 * np.sin(2 * np.pi * 37.0 * f_jit[9] * t + 1.1)))
    m1_uniq = unit_rms(np.sin(2 * np.pi * 24.0 * t + 0.7) + 0.7 * np.cos(2 * np.pi * 32.0 * t + 1.9))
    m1 = unit_rms(blend_alpha * 0.5 * (m0 + m2) + (1.0 - blend_alpha) * m1_uniq)
    waves[2] = np.stack([m0, m1, m2]) * rng.uniform(0.92, 1.08, size=(3, 1))

    for m in range(3):
        waves[m] /= np.sqrt(np.mean(waves[m] ** 2))
    return waves


def sample_regime_v2(cfg, seed, blend_alpha=0.55):
    rng = np.random.default_rng(seed)
    B = cfg["B"]
    T = cfg["T"]
    waves = make_balanced_psg_waves(rng, blend_alpha=blend_alpha, variant=cfg["idx"])
    curvature = np.array(cfg["curvature"], dtype=np.float64)
    delay = np.array(cfg["delay"], dtype=np.int64)

    mix = np.zeros((4, 3, 3), dtype=np.float64)
    for h in range(4):
        M = np.eye(3) + rng.normal(0.0, cfg["mix_offdiag"], size=(3, 3))
        np.fill_diagonal(M, rng.uniform(cfg["mix_diag"][0], cfg["mix_diag"][1], size=3))
        if cfg.get("invert_h3") and h == 3:
            M[0] *= -1.0
            M[1, 0] += 0.45
        if cfg.get("heavy_xtalk") and h >= 2:
            M[0, 1] += 0.55
            M[0, 2] -= 0.40
            M[1, 2] += 0.35
        mix[h] = M

    cov = np.empty((4, 300, 300), dtype=np.float64)
    for h in range(4):
        std_h = cfg["noise_std"] * cfg["hw_noise_mult"][h]
        cov[h] = make_structured_cov(rng, std_h, cfg["rho_t"], cfg["cross_corr"], cfg.get("hum_amp", 0.0))

    retain = np.array(cfg["retain"], dtype=np.float64)
    retain = retain / retain.sum(axis=1, keepdims=True)
    p0 = rng.dirichlet(np.full(5, 3.0))
    renew = np.array(cfg["renew"], dtype=np.float64)
    renew = renew / renew.sum(axis=1, keepdims=True)
    dwell = np.array(cfg["dwell"], dtype=np.float64)
    dwell = dwell / dwell.sum(axis=1, keepdims=True)

    init, source = make_source_transitions(rng, cfg["stay_prob"], cfg.get("coupling", 0.7))

    h0 = np.array([0.45, 0.25, 0.20, 0.10], dtype=np.float64)
    contact = np.zeros((5, 4, 4), dtype=np.float64)
    for s in range(5):
        base = np.full((4, 4), (1.0 - cfg["hw_stay"]) / 3.0)
        np.fill_diagonal(base, cfg["hw_stay"])
        bias = np.array([0.7, 0.9, 1.3, 1.5]) if s >= 3 else np.array([1.4, 1.1, 0.8, 0.6])
        base = base * bias[None, :]
        base /= base.sum(axis=1, keepdims=True)
        contact[s] = base

    gain = rng.uniform(cfg["gain_range"][0], cfg["gain_range"][1], size=(B, T, 3))

    C = np.empty((B, T + 1), dtype=np.int64)
    mask = np.empty((B, T), dtype=np.int64)
    y = np.zeros((B, T, 3, 100), dtype=np.float64)
    chol = [np.linalg.cholesky(cov[h]) for h in range(4)]

    for b in range(B):
        s = int(rng.choice(5, p=p0))
        rem = int(rng.choice(4, p=dwell[s])) + 1
        c_prev = int(rng.choice(27, p=init[s]))
        h_prev = int(rng.choice(4, p=h0))
        C[b, 0] = c_prev
        for t in range(T):
            h = int(rng.choice(4, p=contact[s, h_prev]))
            c_curr = int(rng.choice(27, p=source[s, c_prev]))
            mv = int(rng.choice(8, p=retain[h]))
            C[b, t + 1] = c_curr
            mask[b, t] = mv
            src = np.empty((3, 100), dtype=np.float64)
            u_prev = (c_prev // 9, (c_prev // 3) % 3, c_prev % 3)
            u_curr = (c_curr // 9, (c_curr // 3) % 3, c_curr % 3)
            for m in range(3):
                d = int(delay[h, m])
                src[m, :d] = waves[m, u_prev[m], 100 - d:]
                src[m, d:] = waves[m, u_curr[m], :100 - d]
                src[m] *= gain[b, t, m]
            mu = mix[h] @ src
            eps = chol[h] @ rng.standard_normal(300)
            obs = mu + eps.reshape(3, 100)
            for o in range(3):
                y[b, t, o] = obs[o] if ((mv >> o) & 1) else 0.0
            c_prev = c_curr
            h_prev = h
            rem -= 1
            if rem == 0:
                s = int(rng.choice(5, p=renew[s]))
                rem = int(rng.choice(4, p=dwell[s])) + 1

    case = dict(
        waves=waves, curvature=curvature, y=y, gain=gain, mask=mask,
        delay=delay, mix=mix, cov=cov, retain=retain,
        p0=p0, renew=renew, dwell=dwell, init=init, source=source,
        h0=h0, contact=contact,
    )
    return case, C


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.set_grad_enabled(False)
    patch_model_exact()

    cfgs = build_calibrated_12_configs()
    # Test 4 representative regimes across sweet-spot (blend, nmult, stay_add)
    for blend, nmult, stay_add in [(0.45, 0.92, 0.04), (0.48, 0.90, 0.06), (0.52, 0.85, 0.06)]:
        print(f"\n=== blend={blend}, nmult={nmult}, stay_add={stay_add} ===")
        solvers = ["ref", "single", "wave_only", "greedy"]
        res = {s: [] for s in solvers}
        for idx in [0, 2, 7, 11]:
            cfg = dict(cfgs[idx])
            cfg["B"] = 96
            cfg["T"] = 32
            cfg["noise_std"] = cfg["noise_std"] * nmult
            cfg["stay_prob"] = min(0.85, cfg["stay_prob"] + stay_add)
            case, C_true = sample_regime_v2(cfg, seed=189000 + idx * 97, blend_alpha=blend)
            model = HMultimodalNet(case["curvature"])
            bank = tuple(x.numpy() for x in model(case["waves"]))
            tabs = compute_tables(case, bank)
            _, q = exact_loglik_and_posterior(case)
            tr = {
                "ref": solve_reference_two_track(case, bank, q, tabs, beam_k=10),
                "single": solve_single_track_mmse(case, bank, q, tabs),
                "wave_only": solve_wave_only_two_track(case, bank, q, tabs),
                "greedy": solve_greedy_two_track(case, bank, q, tabs),
            }
            for s in solvers:
                res[s].append(score_tracks(tr[s], C_true, case["mask"], q, tabs))
        for k in ["wave", "gap", "change", "routing", "latent", "readout"]:
            pc, rc = CEILINGS[k]
            rp = np.mean([x[k] for x in res["ref"]])
            rm = np.max([x[k] for x in res["ref"]])
            hrp = 100 * (pc - rp) / pc
            hrm = 100 * (rc - rm) / rc
            sp = np.mean([x[k] for x in res["single"]])
            wp = np.mean([x[k] for x in res["wave_only"]])
            gp = np.mean([x[k] for x in res["greedy"]])
            print(f"{k:8s} ({pc:.4f}/{rc:.4f}): ref={rp:.4f}({hrp:4.1f}%) max={rm:.4f}({hrm:4.1f}%) | single={sp:.4f} wave_only={wp:.4f} greedy={gp:.4f}")


if __name__ == "__main__":
    main()
