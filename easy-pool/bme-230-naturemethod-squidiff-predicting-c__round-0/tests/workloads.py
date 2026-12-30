"""Independent hidden workload generator and reference atlas calibration."""
import sys
import numpy as np
import torch as th

REF_DIR = "/opt/panel"
REGIME_N = 120
REGIME_T = 10

POOLED_LIMITS = {
    "expression": 0.080,
    "phase": 0.390,
    "activity": 0.146,
    "capture": 0.0995,
    "state": 1.31,
}

REGIME_LIMITS = {
    "expression": 0.106,
    "phase": 0.525,
    "activity": 0.201,
    "capture": 0.169,
    "state": 1.60,
}


def load_reference_model():
    """Load the immutable reference modules and weights from /opt/panel."""
    old_path = list(sys.path)
    old_mods = {k: sys.modules.pop(k) for k in ("engine", "network", "diffusion") if k in sys.modules}
    try:
        sys.path.insert(0, REF_DIR)
        import engine as ref_engine
        return ref_engine.load()
    finally:
        sys.path[:] = old_path
        for k in ("engine", "network", "diffusion"):
            sys.modules.pop(k, None)
        sys.modules.update(old_mods)


def estimate_center(model):
    sd = model.state_dict()
    w1 = sd["encoder.fc1.weight"].detach().cpu().numpy()
    b1 = sd["encoder.fc1.bias"].detach().cpu().numpy()
    rm1 = sd["encoder.bn1.running_mean"].detach().cpu().numpy()
    center, *_ = np.linalg.lstsq(w1, rm1 - b1, rcond=None)
    return center.astype(np.float64)


@th.no_grad()
def reference_atlas(model, clock, start_np, finish_np):
    """Compute exact calibrated float32 atlas matching CONTRACT.md."""
    n_wells = start_np.shape[0]
    start = th.from_numpy(np.ascontiguousarray(start_np, dtype=np.float32)).reshape(3 * n_wells, 24)
    finish = th.from_numpy(np.ascontiguousarray(finish_np, dtype=np.float32)).reshape(3 * n_wells, 24)
    z0 = model.encoder(start)
    z1 = model.encoder(finish)
    w = th.linspace(0.0, 1.0, 11, dtype=th.float32)
    codes = z0[:, None, :] * (1.0 - w[None, :, None]) + z1[:, None, :] * w[None, :, None]

    def wrapped(x, t, **kw):
        return model(x, (t * 40).to(th.int64), **kw)

    x = start.clone()
    for j in range(12):
        tj = th.full((3 * n_wells,), j, dtype=th.int64)
        x = clock.ddim_reverse_sample(
            wrapped,
            x,
            tj,
            clip_denoised=False,
            denoised_fn=None,
            model_kwargs={"z_mod": codes[:, 0, :]},
            eta=0.0,
        )["sample"]

    x_all = x[:, None, :].expand(3 * n_wells, 11, 24).reshape(3 * n_wells * 11, 24).clone()
    z_all = codes.reshape(3 * n_wells * 11, 60)
    for j in range(12, -1, -1):
        tj = th.full((3 * n_wells * 11,), j, dtype=th.int64)
        x_all = clock.ddim_sample(
            wrapped,
            x_all,
            tj,
            clip_denoised=False,
            denoised_fn=None,
            cond_fn=None,
            model_kwargs={"z_mod": z_all},
            eta=0.0,
        )["sample"]

    return x_all.reshape(n_wells, 3, 11, 24).cpu().numpy().astype(np.float64)


def _make_step_matrix(
    p_adv_active=(0.02, 0.58, 0.40),
    p_adv_quiescent=(0.93, 0.06, 0.01),
    p_back_quiescent=0.0,
    v_persist=(0.905, 0.905),
    non_absorbing_end=False,
):
    mat = np.zeros((22, 22), dtype=np.float64)
    for p in range(11):
        for v in (0, 1):
            row = 2 * p + v
            stay_v = v_persist[v]
            v_probs = (stay_v, 1.0 - stay_v) if v == 0 else (1.0 - stay_v, stay_v)
            phase_dist = np.zeros(11, dtype=np.float64)
            if v == 1:
                s0, s1, s2 = p_adv_active
                if p == 10 and non_absorbing_end:
                    phase_dist[10] += 0.65
                    phase_dist[9] += 0.25
                    phase_dist[8] += 0.10
                else:
                    phase_dist[p] += s0
                    phase_dist[min(10, p + 1)] += s1
                    phase_dist[min(10, p + 2)] += s2
            else:
                s0, s1, s2 = p_adv_quiescent
                sb = p_back_quiescent
                rem = 1.0 - sb
                if p == 10 and non_absorbing_end:
                    phase_dist[10] += 0.45
                    phase_dist[9] += 0.35
                    phase_dist[8] += 0.20
                else:
                    phase_dist[max(0, p - 1)] += sb
                    phase_dist[p] += rem * s0
                    phase_dist[min(10, p + 1)] += rem * s1
                    phase_dist[min(10, p + 2)] += rem * s2
            for p2 in range(11):
                if phase_dist[p2] > 0.0:
                    mat[row, 2 * p2] += phase_dist[p2] * v_probs[0]
                    mat[row, 2 * p2 + 1] += phase_dist[p2] * v_probs[1]
            mat[row] /= mat[row].sum()
    return mat


def _sample_anchors(rng, n_wells, center, mode="standard"):
    start = np.empty((n_wells, 3, 24), dtype=np.float32)
    finish = np.empty((n_wells, 3, 24), dtype=np.float32)
    shared_up = np.array([0, 4, 8, 12, 16, 20])
    shared_dn = np.array([2, 6, 10, 14, 18, 22])
    for n in range(n_wells):
        base = center + rng.normal(0.0, 0.20, size=24)
        for c in range(3):
            s = base + rng.normal(0.0, 0.22, size=24)
            f = base + rng.normal(0.0, 0.22, size=24)
            up_idx = np.arange(c * 8, c * 8 + 8)
            dn_idx = np.arange(((c + 1) % 3) * 8, ((c + 1) % 3) * 8 + 8)
            if mode == "collinear":
                amp = 1.18
                s[shared_up] -= 0.72 * amp
                f[shared_up] += 0.88 * amp
                s[shared_dn] += 0.72 * amp
                f[shared_dn] -= 0.62 * amp
                s[up_idx] -= 0.48 * amp
                f[up_idx] += 0.58 * amp
                s[dn_idx] += 0.42 * amp
                f[dn_idx] -= 0.38 * amp
            elif mode == "curved":
                amp = 1.32
                s[up_idx] -= 0.82 * amp
                f[up_idx] += 1.02 * amp
                s[dn_idx] += 0.75 * amp
                f[dn_idx] -= 0.70 * amp
                s[shared_up] -= 0.45
                f[shared_up] += 0.55
            else:
                amp = 1.24
                s[up_idx] -= 0.70 * amp
                f[up_idx] += 0.88 * amp
                s[dn_idx] += 0.65 * amp
                f[dn_idx] -= 0.58 * amp
                s[shared_up] -= 0.45
                f[shared_up] += 0.55
                s[shared_dn] += 0.45
                f[shared_dn] -= 0.40
            start[n, c] = np.clip(s, 0.05, 4.7).astype(np.float32)
            finish[n, c] = np.clip(f, 0.05, 4.7).astype(np.float32)
    return start, finish


def _const_switch(diag):
    off = (1.0 - diag) / 2.0
    mat = np.full((3, 3), off, dtype=np.float64)
    np.fill_diagonal(mat, diag)
    return lambda T: np.tile(mat[None, :, :], (T, 1, 1))


def _asym_mix(hi, mid, lo):
    hi2 = hi - 0.01
    mid2 = mid + 0.005
    lo2 = lo + 0.005
    mat = np.array([[hi2, mid2, lo2], [lo2, hi2, mid2], [mid2, lo2, hi2]], dtype=np.float64)
    return lambda T: np.tile(mat[None, :, :], (T, 1, 1))


def _base_step(v_pers=(0.905, 0.905), non_abs=False, act=(0.02, 0.58, 0.40), qui=(0.93, 0.06, 0.01)):
    def fn(T):
        out = np.empty((T, 3, 22, 22), dtype=np.float64)
        out[:] = _make_step_matrix(
            p_adv_active=act,
            p_adv_quiescent=qui,
            v_persist=v_pers,
            non_absorbing_end=non_abs,
        )
        return out
    return fn


def _rotating_panel(k_size):
    def fn(T, _rng):
        out = np.empty((T, k_size), dtype=np.int64)
        for t in range(T):
            base = (t * k_size) % 24
            out[t] = (np.arange(k_size) + base) % 24
        return out
    return fn


def _fixed_panel(genes):
    arr = np.array(genes, dtype=np.int64)
    return lambda T, _rng: np.tile(arr[None, :], (T, 1))


def regime_specs():
    """12 hidden regimes spanning 6 distinct clinical/assay families."""
    return [
        # Family 1: Capture-Expression Confounding
        {
            "name": "confound_switch",
            "family": "capture_confounding",
            "seed": 7101,
            "anchor_mode": "collinear",
            "prior_mode": "mid_entry",
            "step_fn": _base_step((0.90, 0.90)),
            "switch_fn": _const_switch(0.75),
            "mix_fn": _asym_mix(0.685, 0.195, 0.12),
            "panel_fn": _fixed_panel([0, 2, 4, 8, 12, 16, 20]),
            "gain_fn": lambda T, K: np.full((T, K), 5.1),
            "bg_fn": lambda T, K: np.full((T, K), 0.7),
        },
        {
            "name": "confound_reversal",
            "family": "capture_confounding",
            "seed": 7102,
            "anchor_mode": "collinear",
            "prior_mode": "staggered",
            "step_fn": _base_step((0.90, 0.90)),
            "switch_fn": _const_switch(0.72),
            "mix_fn": lambda T: np.array([
                [[0.695, 0.185, 0.12], [0.12, 0.695, 0.185], [0.185, 0.12, 0.695]]
                if t < T // 2
                else [[0.12, 0.185, 0.695], [0.695, 0.12, 0.185], [0.185, 0.695, 0.12]]
                for t in range(T)
            ], dtype=np.float64),
            "panel_fn": _rotating_panel(7),
            "gain_fn": lambda T, K: np.full((T, K), 5.2),
            "bg_fn": lambda T, K: np.full((T, K), 0.7),
        },
        # Family 2: Partially Observed & Rotating Panels
        {
            "name": "panel_rotating",
            "family": "partial_panel",
            "seed": 7201,
            "anchor_mode": "standard",
            "prior_mode": "mid_entry",
            "step_fn": _base_step((0.905, 0.905)),
            "switch_fn": _const_switch(0.77),
            "mix_fn": _asym_mix(0.685, 0.195, 0.12),
            "panel_fn": _rotating_panel(6),
            "gain_fn": lambda T, K: np.full((T, K), 5.5),
            "bg_fn": lambda T, K: np.full((T, K), 0.6),
        },
        {
            "name": "panel_sparse_unmeasured",
            "family": "partial_panel",
            "seed": 7202,
            "anchor_mode": "curved",
            "prior_mode": "early_mid",
            "step_fn": _base_step((0.905, 0.905)),
            "switch_fn": _const_switch(0.78),
            "mix_fn": _asym_mix(0.695, 0.185, 0.12),
            "panel_fn": _rotating_panel(5),
            "gain_fn": lambda T, K: np.full((T, K), 6.2),
            "bg_fn": lambda T, K: np.full((T, K), 0.6),
        },
        # Family 3: Non-Stationary Burst & Quiescence Kinetics
        {
            "name": "kinetics_burst_pause",
            "family": "nonstationary_kinetics",
            "seed": 7301,
            "anchor_mode": "standard",
            "prior_mode": "early_mid",
            "step_fn": lambda T: np.array([
                [
                    _make_step_matrix(
                        p_adv_active=(0.02, 0.43, 0.55) if 3 <= t <= 6 else (0.04, 0.60, 0.36),
                        p_adv_quiescent=(0.93, 0.06, 0.01),
                        v_persist=(0.905, 0.905),
                    )
                    for _ in range(3)
                ]
                for t in range(T)
            ], dtype=np.float64),
            "switch_fn": _const_switch(0.75),
            "mix_fn": _asym_mix(0.675, 0.20, 0.125),
            "panel_fn": _fixed_panel([0, 3, 6, 9, 13, 17, 21]),
            "gain_fn": lambda T, K: np.full((T, K), 5.1),
            "bg_fn": lambda T, K: np.full((T, K), 0.7),
        },
        {
            "name": "kinetics_bistable_arrest",
            "family": "nonstationary_kinetics",
            "seed": 7302,
            "anchor_mode": "standard",
            "prior_mode": "staggered",
            "step_fn": lambda T: np.array([
                [
                    _make_step_matrix(
                        p_adv_active=(0.02, 0.58, 0.40),
                        p_adv_quiescent=(0.93, 0.06, 0.01),
                        p_back_quiescent=0.20 if t >= 4 else 0.07,
                        v_persist=(0.905, 0.905),
                    )
                    for _ in range(3)
                ]
                for t in range(T)
            ], dtype=np.float64),
            "switch_fn": _const_switch(0.75),
            "mix_fn": _asym_mix(0.685, 0.195, 0.12),
            "panel_fn": _rotating_panel(7),
            "gain_fn": lambda T, K: np.full((T, K), 5.5),
            "bg_fn": lambda T, K: np.full((T, K), 0.7),
        },
        # Family 4: Low-SNR Gain Dips & High Ambient Background
        {
            "name": "low_snr_gain_dip",
            "family": "low_snr_background",
            "seed": 7401,
            "anchor_mode": "standard",
            "prior_mode": "mid_entry",
            "step_fn": _base_step((0.91, 0.91)),
            "switch_fn": _const_switch(0.79),
            "mix_fn": _asym_mix(0.695, 0.185, 0.12),
            "panel_fn": _fixed_panel([1, 4, 7, 10, 14, 18, 22]),
            "gain_fn": lambda T, K: np.array([
                np.full(K, 0.75 if t in (3, 4, 7) else 6.7) for t in range(T)
            ], dtype=np.float64),
            "bg_fn": lambda T, K: np.full((T, K), 0.7),
        },
        {
            "name": "high_background_drift",
            "family": "low_snr_background",
            "seed": 7402,
            "anchor_mode": "curved",
            "prior_mode": "early_mid",
            "step_fn": _base_step((0.905, 0.905)),
            "switch_fn": _const_switch(0.77),
            "mix_fn": _asym_mix(0.685, 0.195, 0.12),
            "panel_fn": _rotating_panel(7),
            "gain_fn": lambda T, K: np.array([
                np.linspace(4.7, 7.1, K) * (0.85 + 0.03 * t) for t in range(T)
            ], dtype=np.float64),
            "bg_fn": lambda T, K: np.array([
                np.full(K, 0.8 + 0.55 * t) for t in range(T)
            ], dtype=np.float64),
        },
        # Family 5: Mid-Trajectory Asynchronous Entry & Non-Absorbing Endpoint
        {
            "name": "async_entry_coupled",
            "family": "async_endpoint",
            "seed": 7501,
            "anchor_mode": "collinear",
            "prior_mode": "staggered",
            "step_fn": _base_step((0.90, 0.90)),
            "switch_fn": _const_switch(0.75),
            "mix_fn": _asym_mix(0.685, 0.195, 0.12),
            "panel_fn": _fixed_panel([0, 4, 8, 12, 16, 20, 23]),
            "gain_fn": lambda T, K: np.full((T, K), 5.1),
            "bg_fn": lambda T, K: np.full((T, K), 0.7),
        },
        {
            "name": "endpoint_nonabsorbing",
            "family": "async_endpoint",
            "seed": 7502,
            "anchor_mode": "standard",
            "prior_mode": "high_entry",
            "step_fn": _base_step((0.91, 0.91), non_abs=True),
            "switch_fn": _const_switch(0.74),
            "mix_fn": _asym_mix(0.685, 0.195, 0.12),
            "panel_fn": _rotating_panel(7),
            "gain_fn": lambda T, K: np.full((T, K), 5.9),
            "bg_fn": lambda T, K: np.full((T, K), 0.7),
        },
        # Family 6: Multi-Perturbation Stress & Skewed Capture
        {
            "name": "stress_combo_shift",
            "family": "multi_perturbation",
            "seed": 7601,
            "anchor_mode": "curved",
            "prior_mode": "staggered",
            "step_fn": lambda T: np.array([
                [
                    _make_step_matrix(
                        p_adv_active=(0.02, 0.48, 0.50) if t >= 5 else (0.03, 0.57, 0.40),
                        p_adv_quiescent=(0.93, 0.06, 0.01),
                        v_persist=(0.91, 0.91),
                        non_absorbing_end=True,
                    )
                    for _ in range(3)
                ]
                for t in range(T)
            ], dtype=np.float64),
            "switch_fn": lambda T: np.array([
                np.array([[0.78, 0.11, 0.11], [0.11, 0.78, 0.11], [0.11, 0.11, 0.78]])
                if t < 5
                else np.array([[0.68, 0.16, 0.16], [0.16, 0.68, 0.16], [0.16, 0.16, 0.68]])
                for t in range(T)
            ], dtype=np.float64),
            "mix_fn": _asym_mix(0.695, 0.185, 0.12),
            "panel_fn": _rotating_panel(7),
            "gain_fn": lambda T, K: np.array([
                np.full(K, 0.9 if t == 5 else 6.2) for t in range(T)
            ], dtype=np.float64),
            "bg_fn": lambda T, K: np.full((T, K), 0.8),
        },
        {
            "name": "stress_skewed_capture",
            "family": "multi_perturbation",
            "seed": 7602,
            "anchor_mode": "collinear",
            "prior_mode": "mid_entry",
            "step_fn": _base_step((0.90, 0.90)),
            "switch_fn": _const_switch(0.74),
            "mix_fn": _asym_mix(0.705, 0.185, 0.11),
            "panel_fn": _fixed_panel([0, 3, 6, 10, 14, 18, 22]),
            "gain_fn": lambda T, K: np.full((T, K), 5.2),
            "bg_fn": lambda T, K: np.full((T, K), 0.7),
        },
    ]


def generate_regime(model, clock, center, spec, n_wells=REGIME_N, n_visits=REGIME_T):
    rng = np.random.default_rng(spec["seed"])
    start, finish = _sample_anchors(rng, n_wells, center, mode=spec["anchor_mode"])
    atlas_ref = reference_atlas(model, clock, start, finish)

    prior = np.zeros((n_wells, 3, 22), dtype=np.float64)
    p_mode = spec["prior_mode"]
    for n in range(n_wells):
        for c in range(3):
            if p_mode == "early_mid":
                ph = np.exp(-0.5 * ((np.arange(11) - 1.2) / 1.5) ** 2)
                vp = np.array([0.48, 0.52])
            elif p_mode == "staggered":
                ctr = rng.uniform(0.8, 5.2)
                ph = np.exp(-0.5 * ((np.arange(11) - ctr) / 1.5) ** 2)
                vp = np.array([0.45, 0.55])
            elif p_mode == "high_entry":
                ctr = rng.uniform(3.5, 7.2)
                ph = np.exp(-0.5 * ((np.arange(11) - ctr) / 1.6) ** 2)
                vp = np.array([0.48, 0.52])
            else:
                ph = np.exp(-0.5 * ((np.arange(11) - 2.0) / 1.9) ** 2)
                vp = np.array([0.48, 0.52])
            ph /= ph.sum()
            prior[n, c] = np.outer(ph, vp).reshape(22)

    initial = np.array([0.34, 0.33, 0.33], dtype=np.float64)
    initial /= initial.sum()

    step = spec["step_fn"](n_visits)
    switch = spec["switch_fn"](n_visits)
    mix = spec["mix_fn"](n_visits)
    panel = spec["panel_fn"](n_visits, rng).astype(np.int64)
    gain = spec["gain_fn"](n_visits, panel.shape[1]).astype(np.float64)
    background = spec["bg_fn"](n_visits, panel.shape[1]).astype(np.float64)

    true_s = np.empty((n_wells, n_visits, 3), dtype=np.int64)
    true_m = np.empty((n_wells, n_visits), dtype=np.int64)
    y = np.empty((n_wells, n_visits, panel.shape[1]), dtype=np.int64)
    abund_all = np.expm1(atlas_ref)

    for n in range(n_wells):
        sc = np.array([rng.choice(22, p=prior[n, c]) for c in range(3)], dtype=np.int64)
        mc = int(rng.choice(3, p=initial))
        for t in range(n_visits):
            for c in range(3):
                sc[c] = rng.choice(22, p=step[t, c, sc[c]])
            mc = int(rng.choice(3, p=switch[t, mc]))
            true_s[n, t] = sc
            true_m[n, t] = mc
            g = panel[t]
            abund = (
                mix[t, mc, 0] * abund_all[n, 0, sc[0] // 2, g]
                + mix[t, mc, 1] * abund_all[n, 1, sc[1] // 2, g]
                + mix[t, mc, 2] * abund_all[n, 2, sc[2] // 2, g]
            )
            lam = background[t] + gain[t] * abund
            y[n, t] = rng.poisson(lam)

    batch = {
        "start": start,
        "finish": finish,
        "prior": prior,
        "initial": initial,
        "step": step,
        "switch": switch,
        "mix": mix,
        "panel": panel,
        "gain": gain,
        "background": background,
        "y": y,
    }
    return batch, atlas_ref, true_s, true_m


def generate_edge_cases(model, clock, center):
    """Boundary, numerical stability, and determinism workloads."""
    cases = []

    # 1. Minimum dimensions N=1, T=1, K=1 with zero counts and non-absorbing phase 10
    rng1 = np.random.default_rng(9001)
    s1, f1 = _sample_anchors(rng1, 1, center, mode="standard")
    a1 = reference_atlas(model, clock, s1, f1)
    prior1 = np.zeros((1, 3, 22), dtype=np.float64)
    prior1[:, :, 20] = 0.5
    prior1[:, :, 21] = 0.5
    step1 = np.tile(_make_step_matrix(non_absorbing_end=True)[None, None, :, :], (1, 3, 1, 1))
    b1 = {
        "start": s1,
        "finish": f1,
        "prior": prior1,
        "initial": np.array([0.2, 0.5, 0.3], dtype=np.float64),
        "step": step1,
        "switch": np.array([[[0.7, 0.2, 0.1], [0.1, 0.7, 0.2], [0.2, 0.1, 0.7]]], dtype=np.float64),
        "mix": np.array([[[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]], dtype=np.float64),
        "panel": np.array([[17]], dtype=np.int64),
        "gain": np.array([[2.5]], dtype=np.float64),
        "background": np.array([[0.2]], dtype=np.float64),
        "y": np.array([[[0]]], dtype=np.int64),
    }
    cases.append(("edge_min_dims", b1, a1))

    # 2. Full 24-gene panel, delta priors, extreme low gain + high background + large counts
    rng2 = np.random.default_rng(9002)
    s2, f2 = _sample_anchors(rng2, 2, center, mode="curved")
    a2 = reference_atlas(model, clock, s2, f2)
    prior2 = np.zeros((2, 3, 22), dtype=np.float64)
    prior2[0, :, 0] = 1.0
    prior2[1, :, 21] = 1.0
    step2 = np.tile(_make_step_matrix(non_absorbing_end=True)[None, None, :, :], (2, 3, 1, 1))
    panel2 = np.vstack([np.arange(24, dtype=np.int64), np.arange(23, -1, -1, dtype=np.int64)])
    b2 = {
        "start": s2,
        "finish": f2,
        "prior": prior2,
        "initial": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        "step": step2,
        "switch": np.tile(np.array([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5]]), (2, 1, 1)),
        "mix": np.tile(np.array([[0.6, 0.25, 0.15], [0.15, 0.6, 0.25], [0.25, 0.15, 0.6]]), (2, 1, 1)),
        "panel": panel2,
        "gain": np.vstack([np.full(24, 1e-3), np.full(24, 15.0)]),
        "background": np.vstack([np.full(24, 50.0), np.full(24, 0.5)]),
        "y": np.vstack([
            np.full((1, 2, 24), 55, dtype=np.int64),
            np.full((1, 2, 24), 120, dtype=np.int64),
        ]),
    }
    cases.append(("edge_full_panel", b2, a2))

    # 3. Determinism & immutability check batch
    rng3 = np.random.default_rng(9003)
    s3, f3 = _sample_anchors(rng3, 3, center, mode="collinear")
    a3 = reference_atlas(model, clock, s3, f3)
    prior3 = np.full((3, 3, 22), 1.0 / 22.0, dtype=np.float64)
    step3 = np.tile(_make_step_matrix()[None, None, :, :], (3, 3, 1, 1))
    b3 = {
        "start": s3,
        "finish": f3,
        "prior": prior3,
        "initial": np.array([0.3, 0.4, 0.3], dtype=np.float64),
        "step": step3,
        "switch": np.tile(np.array([[0.7, 0.15, 0.15], [0.15, 0.7, 0.15], [0.15, 0.15, 0.7]]), (3, 1, 1)),
        "mix": np.tile(np.array([[0.7, 0.2, 0.1], [0.1, 0.7, 0.2], [0.2, 0.1, 0.7]]), (3, 1, 1)),
        "panel": np.array([[0, 5, 10, 15, 20], [1, 6, 11, 16, 21], [2, 7, 12, 17, 22]], dtype=np.int64),
        "gain": np.full((3, 5), 5.0, dtype=np.float64),
        "background": np.full((3, 5), 0.7, dtype=np.float64),
        "y": rng3.poisson(12.0, size=(3, 3, 5)).astype(np.int64),
    }
    cases.append(("edge_determinism", b3, a3))

    return cases
