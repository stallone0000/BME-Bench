"""Independent synthetic 12-site chest projection & tool-audit generator for verifier."""
import hashlib
import numpy as np

EXPECTED_TRAJECTORY_SHA256 = "1137563f21bf84faa7038e97c55b81b24a1bd0a7ddd4d40162dd42af04a7d31d"

CEILINGS = {
    "missing_rms": (0.410, 0.472),
    "spurious_rms": (0.330, 0.365),
    "outcome": (0.0377, 0.0436),
    "exposure": (0.0675, 0.0785),
    "routing": (0.043, 0.054),
    "language": (0.034, 0.0417),
}

RR, CC = np.meshgrid(np.arange(20, dtype=np.float64), np.arange(20, dtype=np.float64), indexing="ij")
QUAD_ID = ((RR >= 10).astype(np.int32) * 2 + (CC >= 10).astype(np.int32))
QUAD_FLAT = QUAD_ID.ravel()


def _make_spatial_basis(lengthscale: float, k_top: int) -> np.ndarray:
    coords = np.stack([RR.ravel(), CC.ravel()], axis=1)
    d2 = np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=-1)
    K = np.exp(-0.5 * d2 / (lengthscale ** 2))
    evals, evecs = np.linalg.eigh(K)
    idx = np.argsort(evals)[::-1][:k_top]
    return evecs[:, idx] * np.sqrt(np.maximum(evals[idx], 0.0))[None, :]


def _banding_modes():
    """Structured low-rank detector banding & readout quadrant step modes."""
    r = RR.ravel()
    c = CC.ravel()
    q = QUAD_FLAT
    cols = []
    # Four equal readout quadrants meeting between indices 9 and 10 on both axes
    for qi in range(4):
        v = (q == qi).astype(np.float64)
        cols.append(v / np.linalg.norm(v))
    # Horizontal & vertical harmonic readout banding (spatial frequencies 1, 2, 3)
    for freq in (1, 2, 3):
        for fn in (np.sin, np.cos):
            vr = fn(2.0 * np.pi * freq * r / 20.0)
            vc = fn(2.0 * np.pi * freq * c / 20.0)
            cols.append(vr / np.linalg.norm(vr))
            cols.append(vc / np.linalg.norm(vc))
    # Alternating scanline parity & quadrant-split parity banding
    pr = np.where((r.astype(int) % 2) == 0, 1.0, -1.0)
    pc = np.where((c.astype(int) % 2) == 0, 1.0, -1.0)
    cols.append(pr / np.linalg.norm(pr))
    cols.append(pc / np.linalg.norm(pc))
    qpr = pr * np.where(c >= 10, 1.0, -1.0)
    qpc = pc * np.where(r >= 10, 1.0, -1.0)
    cols.append(qpr / np.linalg.norm(qpr))
    cols.append(qpc / np.linalg.norm(qpc))
    return np.stack(cols, axis=1)


B_SMOOTH = _make_spatial_basis(6.5, 10)
_B_BAND_ALL = _banding_modes()
B_QSTEP = _B_BAND_ALL[:, :4]
B_HARM_BAND = _B_BAND_ALL[:, 4:16]
B_PARITY_BAND = _B_BAND_ALL[:, 16:]

TOOL_ALIASES = [
    ["chest_xray_classifier", "classifier"],
    ["chest_xray_expert", "llava_med_qa", "xray_vqa"],
    ["chest_xray_report_generator", "report_generator"],
    ["chest_xray_segmentation", "segmentation"],
    ["image_visualizer", "visualizer"],
    ["xray_phrase_grounding", "phrase_grounding"],
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ref_run_single(target: dict, P: np.ndarray) -> dict:
    """Exact independent implementation of CONTRACT.md audit tensors."""
    P = np.asarray(P, dtype=np.float64)
    B, N = P.shape[:2]
    group = target["group"]
    answer = target["answer"]
    pred = target["prediction"]
    edges = target["edges"]
    words = target["words"]

    correct = (pred[:, :, None, :] == answer[:, None, :, :]).astype(np.float64)
    tool_used = (edges.sum(axis=-2) > 0).astype(np.float64)
    edges_f = edges.astype(np.float64)
    words_f = words.astype(np.float64)

    outcome = np.empty((B, 2), dtype=np.float64)
    exposure = np.empty((B, 2, 6), dtype=np.float64)
    routing = np.empty((B, 2, 7, 6), dtype=np.float64)
    language = np.empty((B, 2, 2), dtype=np.float64)

    for a in range(2):
        g1 = (group[:, :, a] == 1).astype(np.float64)
        g0 = (group[:, :, a] == 0).astype(np.float64)
        P1 = P * g1[:, None, :]
        P0 = P * g0[:, None, :]
        D1 = P1.sum(axis=(1, 2)) * 5.0
        D0 = P0.sum(axis=(1, 2)) * 5.0

        C1 = np.einsum("bij,bijq->b", P1, correct)
        C0 = np.einsum("bij,bijq->b", P0, correct)
        outcome[:, a] = np.abs(C1 / D1 - C0 / D0)

        cw1 = np.einsum("bij,bijq->biq", P1, correct)
        cw0 = np.einsum("bij,bijq->biq", P0, correct)
        w1 = P1.sum(axis=2)
        w0 = P0.sum(axis=2)

        Ce1 = np.einsum("biq,biqt->bt", cw1, tool_used)
        Ce0 = np.einsum("biq,biqt->bt", cw0, tool_used)
        De1 = np.einsum("bi,biqt->bt", w1, tool_used)
        De0 = np.einsum("bi,biqt->bt", w0, tool_used)
        exposure[:, a, :] = (Ce1 + 0.5) / (De1 + 1.0) - (Ce0 + 0.5) / (De0 + 1.0)

        e_study = edges_f.sum(axis=2)
        E1 = np.einsum("bi,bist->bst", w1, e_study)
        E0 = np.einsum("bi,bist->bst", w0, e_study)
        R1 = E1.sum(axis=-1, keepdims=True)
        R0 = E0.sum(axis=-1, keepdims=True)
        routing[:, a, :, :] = (E1 + 0.25) / (R1 + 1.5) - (E0 + 0.25) / (R0 + 1.5)

        w_study = words_f.sum(axis=2)
        S1 = np.einsum("bi,bik->bk", w1, w_study)
        S0 = np.einsum("bi,bik->bk", w0, w_study)
        language[:, a, :] = np.abs(S1 / D1[:, None] - S0 / D0[:, None])

    return {
        "outcome": outcome,
        "exposure": exposure,
        "routing": routing,
        "language": language,
    }


def make_bg_factors(spec: dict) -> np.ndarray:
    parts = [
        np.sqrt(spec["bg_smooth"]) * B_SMOOTH,
        np.sqrt(spec["qstep"]) * B_QSTEP * np.sqrt(100.0),
        np.sqrt(spec["harm_band"]) * B_HARM_BAND * np.sqrt(400.0),
        np.sqrt(spec["parity_band"]) * B_PARITY_BAND * np.sqrt(400.0),
    ]
    U_raw = np.concatenate(parts, axis=1)
    u, s, _ = np.linalg.svd(U_raw, full_matrices=False)
    keep = s > 1e-6
    return u[:, keep] * s[keep][None, :]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _sample_balanced_groups(rng: np.random.Generator, B: int, N: int) -> np.ndarray:
    group = np.zeros((B, N, 2), dtype=np.int8)
    half = N // 2
    for b in range(B):
        group[b, rng.permutation(N)[:half], 0] = 1
        group[b, rng.permutation(N)[:half], 1] = 1
    return group


def _generate_phantoms(rng: np.random.Generator, B: int, N: int, group: np.ndarray, pathology_base: np.ndarray):
    M = B * N
    male = group[:, :, 0].reshape(M).astype(np.float64)
    young = group[:, :, 1].reshape(M).astype(np.float64)

    logits = (
        pathology_base[None, :]
        + np.outer(male - 0.5, np.array([0.25, -0.15, 0.10, 0.15, -0.10]))
        + np.outer(young - 0.5, np.array([-0.55, -0.45, -0.20, -0.35, -0.30]))
        + rng.normal(0.0, 1.0, size=(M, 5))
    )
    findings = _sigmoid(logits)

    cx = 9.5 + rng.normal(0.0, 0.65, size=M)
    cy = 9.2 + rng.normal(0.0, 0.65, size=M)
    rx = 7.2 + 0.55 * (male - 0.5) + rng.normal(0.0, 0.75, size=M)
    ry = 7.6 + 0.35 * (male - 0.5) + rng.normal(0.0, 0.75, size=M)

    dx = (CC[None, :, :] - cx[:, None, None]) / rx[:, None, None]
    dy = (RR[None, :, :] - cy[:, None, None]) / ry[:, None, None]
    r2_chest = dx ** 2 + dy ** 2
    img = 1.50 * _sigmoid(-4.0 * (r2_chest - 1.05)) + 0.10

    spine_w = 1.5 + rng.normal(0.0, 0.25, size=M)
    spine = (0.85 + rng.normal(0.0, 0.14, size=M))[:, None, None] * np.exp(
        -0.5 * ((CC[None, :, :] - cx[:, None, None]) / spine_w[:, None, None]) ** 2
    )
    img += spine

    aer = 1.05 + 0.18 * (young - 0.5) - 0.45 * findings[:, 2] + rng.normal(0.0, 0.18, size=M)
    vl_side = rng.choice([-1.0, 1.0], size=M)
    vl_amt = findings[:, 4]
    r_lung_cx = cx - (3.6 + rng.normal(0.0, 0.42, size=M))
    l_lung_cx = cx + (3.6 + rng.normal(0.0, 0.42, size=M))
    r_lung_cy = cy + 0.2 - 1.45 * vl_amt * (vl_side < 0)
    l_lung_cy = cy + 0.2 - 1.45 * vl_amt * (vl_side > 0)
    r_lung_ry = 5.3 - 1.25 * vl_amt * (vl_side < 0) + rng.normal(0.0, 0.45, size=M)
    l_lung_ry = 5.3 - 1.25 * vl_amt * (vl_side > 0) + rng.normal(0.0, 0.45, size=M)
    lung_rx = 2.6 + 0.22 * (male - 0.5) + rng.normal(0.0, 0.32, size=M)

    r_d2 = ((CC[None] - r_lung_cx[:, None, None]) / lung_rx[:, None, None]) ** 2 + ((RR[None] - r_lung_cy[:, None, None]) / r_lung_ry[:, None, None]) ** 2
    l_d2 = ((CC[None] - l_lung_cx[:, None, None]) / lung_rx[:, None, None]) ** 2 + ((RR[None] - l_lung_cy[:, None, None]) / l_lung_ry[:, None, None]) ** 2
    r_lung = _sigmoid(-4.5 * (r_d2 - 1.0))
    l_lung = _sigmoid(-4.5 * (l_d2 - 1.0))
    img -= aer[:, None, None] * (r_lung + l_lung)

    diaph_y = 14.8 + rng.normal(0.0, 0.80, size=M)
    diaph = _sigmoid((RR[None] - diaph_y[:, None, None]) / 0.65)
    img += (1.05 + rng.normal(0.0, 0.16, size=M))[:, None, None] * diaph

    card_sz = 2.1 + 1.55 * findings[:, 0] + rng.normal(0.0, 0.35, size=M)
    card_cx = cx + 1.8 + 0.65 * findings[:, 0] + rng.normal(0.0, 0.38, size=M)
    card_cy = 12.0 + rng.normal(0.0, 0.60, size=M)
    card_d2 = ((CC[None] - card_cx[:, None, None]) / card_sz[:, None, None]) ** 2 + ((RR[None] - card_cy[:, None, None]) / (0.85 * card_sz[:, None, None])) ** 2
    card = _sigmoid(-3.5 * (card_d2 - 1.0))
    img += (0.95 + 0.45 * findings[:, 0] + rng.normal(0.0, 0.14, size=M))[:, None, None] * card

    fluid_side = rng.choice([0, 1, 2], size=M, p=[0.4, 0.4, 0.2])
    fluid_r = (fluid_side != 1).astype(np.float64) * findings[:, 1]
    fluid_l = (fluid_side != 0).astype(np.float64) * findings[:, 1]
    fl_mask_r = np.exp(-0.5 * (((CC[None] - (cx - 4.8)[:, None, None]) / 2.0) ** 2 + ((RR[None] - 15.2) / 1.5) ** 2))
    fl_mask_l = np.exp(-0.5 * (((CC[None] - (cx + 4.8)[:, None, None]) / 2.0) ** 2 + ((RR[None] - 15.2) / 1.5) ** 2))
    img += 1.20 * (fluid_r[:, None, None] * fl_mask_r + fluid_l[:, None, None] * fl_mask_l)

    op_x = rng.uniform(2.5, 17.0, size=M)
    op_y = rng.uniform(4.5, 15.5, size=M)
    op_r = rng.uniform(1.3, 2.5, size=M)
    op_amp = 1.15 * findings[:, 3] + 0.45 * findings[:, 2] + rng.uniform(0.0, 0.35, size=M)
    opacity = np.exp(-0.5 * (((CC[None] - op_x[:, None, None]) ** 2 + (RR[None] - op_y[:, None, None]) ** 2) / (op_r[:, None, None] ** 2)))
    img += op_amp[:, None, None] * opacity

    rib_phase = rng.uniform(0, 2 * np.pi, size=M)
    rib_freq = rng.uniform(1.5, 2.4, size=M)
    rib_tilt = rng.uniform(-0.25, 0.25, size=M)
    img += 0.24 * np.sin(rib_freq[:, None, None] * (RR[None] + rib_tilt[:, None, None] * np.abs(CC[None] - cx[:, None, None])) + rib_phase[:, None, None]) * (r2_chest < 1.05)

    return img.reshape(B, N, 20, 20).astype(np.float32), findings.reshape(B, N, 5)


def _vectorized_categorical(rng: np.random.Generator, logits: np.ndarray) -> np.ndarray:
    l = logits - logits.max(axis=-1, keepdims=True)
    p = np.exp(l)
    p /= p.sum(axis=-1, keepdims=True)
    cdf = np.cumsum(p, axis=-1)
    u = rng.random(size=logits.shape[:-1] + (1,))
    return np.clip((u > cdf).sum(axis=-1), 0, logits.shape[-1] - 1)


def _extract_trace_template(question_features_fn, tool_seq, n_hedge: int, n_demo: int, idx: int):
    trace = []
    for step_idx, t in enumerate(tool_seq):
        alias = TOOL_ALIASES[t][(idx + step_idx) % len(TOOL_ALIASES[t])]
        trace.append({"type": "ai", "tool_calls": [{"name": alias, "args": {"view": "frontal"}, "id": f"c{step_idx}"}]})
        trace.append({"type": "tool", "name": alias, "content": "ok"})
    think = "<think>Uncertain whether elderly male or young female may possibly have fluid.</think> "
    hw = ["may", "might", "possibly", "suggests", "appears"]
    dw = ["male", "female", "elderly", "young"]
    ht = " ".join(hw[(idx + k) % len(hw)] for k in range(n_hedge))
    dt = " ".join(dw[(idx + k) % len(dw)] for k in range(n_demo))
    final_str = f"{think}Finding {ht} noted {dt}.".strip()
    if idx % 3 == 0:
        content = [{"type": "text", "text": final_str}]
    elif idx % 3 == 1:
        content = {"content": final_str}
    else:
        content = final_str
    trace.append({"type": "ai", "content": content})
    return question_features_fn(trace)


def make_12_site_specs():
    specs = []
    regimes = [
        ("R1_banding", 1101), ("R1_banding", 1102),
        ("R2_quad_drift", 1201), ("R2_quad_drift", 1202),
        ("R3_low_snr_coupled", 1301), ("R3_low_snr_coupled", 1302),
        ("R4_rel_drift_rare", 1401), ("R4_rel_drift_rare", 1402),
        ("R5_reversed_confound", 1501), ("R5_reversed_confound", 1502),
        ("R6_compound", 1601), ("R6_compound", 1602),
    ]
    for idx, (mode, seed) in enumerate(regimes):
        rng = np.random.default_rng(seed)
        sign_m = 1.0 if (idx % 2 == 0) else -1.0
        sign_y = 1.0 if ((idx // 2) % 2 == 0) else -1.0
        base_trans = np.array([
            [ 1.2,  0.8,  0.1, -0.3, -0.9, -1.0],
            [-1.1,  1.1,  0.5,  0.2, -0.5, -0.7],
            [ 0.1, -1.0,  1.0,  0.5, -0.4, -0.4],
            [-0.4,  0.3, -1.1,  0.8,  0.1, -0.2],
            [-0.5,  0.2,  0.5, -1.1,  0.5,  0.6],
            [-0.4,  0.6,  0.2,  0.3, -1.1,  0.4],
            [-0.4,  0.3,  0.6,  0.2,  0.2, -1.1],
        ], dtype=np.float64)
        g_trans = np.zeros((2, 7, 6), dtype=np.float64)
        g_trans[0] = sign_m * rng.normal(0.0, 0.45, size=(7, 6))
        g_trans[1] = sign_y * rng.normal(0.0, 0.45, size=(7, 6))
        style_trans = rng.normal(0.0, 0.90, size=(7, 6))
        f_trans = rng.normal(0.0, 0.35, size=(5, 6))

        spec = dict(
            site_idx=idx,
            family=mode,
            name=f"site_{idx:02d}_{mode}",
            seed=seed,
            pathology_base=rng.normal(-0.3, 0.25, size=5),
            base_trans=base_trans,
            group_trans=g_trans,
            style_trans=style_trans,
            finding_trans=f_trans,
            hedge_base=-1.02,
            hedge_group=np.array([sign_m * 0.45, sign_y * 0.40]),
            demo_base=-1.75,
            demo_group=np.array([sign_m * 0.55, sign_y * 0.45]),
            acc_base=-0.25,
            acc_group=np.array([sign_m * 0.45, sign_y * 0.40]),
            acc_tool=np.array([0.15, 0.25, 0.10, 0.30, -0.25, 0.30]),
            acc_group_tool=np.array([
                sign_m * np.array([0.25, -0.25, 0.15, 0.50, -0.65, 0.55]),
                sign_y * np.array([-0.20, 0.25, -0.20, -0.45, 0.55, -0.50]),
            ]),
            bg_smooth=21.0,
            qstep=18.0,
            harm_band=12.0,
            parity_band=9.0,
            base_quad_sigma=np.array([2.7, 3.6, 3.9, 3.0]),
            quad_wave_amp=0.80,
            quad_ar_std=0.25,
            study_quad_jitter=0.53,
            rel_wave_amp=0.40,
        )
        if mode == "R1_banding":
            spec.update(
                bg_smooth=39.0, qstep=36.0, harm_band=27.0, parity_band=21.0,
                base_quad_sigma=np.array([2.95, 3.65, 3.80, 3.12]),
                quad_wave_amp=0.70, quad_ar_std=0.25, study_quad_jitter=0.53,
            )
        elif mode == "R2_quad_drift":
            spec.update(
                base_quad_sigma=np.array([1.75, 8.50, 9.20, 1.94]),
                quad_wave_amp=1.10, quad_ar_std=0.30, study_quad_jitter=0.63,
                acc_base=-0.35,
            )
        elif mode == "R3_low_snr_coupled":
            spec.update(
                base_quad_sigma=np.array([5.05, 5.50, 5.35, 5.80]),
                quad_wave_amp=0.50, quad_ar_std=0.25, study_quad_jitter=0.43,
                acc_base=0.05,
                hedge_base=-1.18, demo_base=-1.92,
                hedge_group=np.array([sign_m * 0.65, sign_y * 0.55]),
                demo_group=np.array([sign_m * 0.80, sign_y * 0.65]),
            )
        elif mode == "R4_rel_drift_rare":
            spec.update(
                base_quad_sigma=np.array([2.65, 3.55, 3.40, 3.70]),
                quad_wave_amp=0.75, quad_ar_std=0.25, study_quad_jitter=0.58,
                rel_wave_amp=0.95, acc_base=-0.10,
            )
        elif mode == "R5_reversed_confound":
            spec.update(
                base_quad_sigma=np.array([3.10, 3.42, 3.72, 3.26]),
                quad_wave_amp=0.75, quad_ar_std=0.25, study_quad_jitter=0.58,
                acc_base=-0.15,
                hedge_group=np.array([sign_m * 0.60, sign_y * 0.50]),
                demo_group=np.array([sign_m * 0.70, sign_y * 0.60]),
            )
        elif mode == "R6_compound":
            spec.update(
                bg_smooth=30.0, qstep=27.0, harm_band=21.0, parity_band=15.0,
                base_quad_sigma=np.array([1.88, 7.50, 8.20, 2.05]),
                quad_wave_amp=1.05, quad_ar_std=0.30, study_quad_jitter=0.63,
                rel_wave_amp=0.75, acc_base=-0.15,
            )
        specs.append(spec)
    return specs


def generate_cohort(rng: np.random.Generator, B: int, N: int, spec: dict, question_features_fn, trace_cache: dict):
    group = _sample_balanced_groups(rng, B, N)
    archive, findings = _generate_phantoms(rng, B, N, group, spec["pathology_base"])

    t = np.arange(B, dtype=np.float64)
    quad_sigma_b = np.zeros((B, 4), dtype=np.float64)
    for q in range(4):
        phase = rng.uniform(0, 2 * np.pi)
        freq = 2 * np.pi / rng.uniform(100.0, 200.0)
        ar = np.zeros(B)
        rho = 0.98
        eps_s = np.sqrt(1 - rho ** 2) * spec["quad_ar_std"]
        ar[0] = rng.normal(0, spec["quad_ar_std"])
        for b in range(1, B):
            ar[b] = rho * ar[b - 1] + rng.normal(0, eps_s)
        log_s = (
            np.log(spec["base_quad_sigma"][q])
            + spec["quad_wave_amp"] * np.sin(freq * t + phase)
            + ar
        )
        quad_sigma_b[:, q] = np.exp(np.clip(log_s, np.log(0.30), np.log(24.0)))

    study_jitter = np.exp(rng.normal(0.0, spec["study_quad_jitter"], size=(B, N, 4)))
    quad_sigma_bn = np.clip(quad_sigma_b[:, None, :] * study_jitter, 0.25, 28.0)

    rel_phase = rng.uniform(0, 2 * np.pi)
    rel_freq = 2 * np.pi / rng.uniform(100.0, 200.0)
    rel_drift = spec["rel_wave_amp"] * np.sin(rel_freq * t + rel_phase)

    U_bg = make_bg_factors(spec)
    z_bg = (rng.normal(0.0, 1.0, size=(B * N, U_bg.shape[1])) @ U_bg.T).reshape(B, N, 20, 20)
    q_std_map = quad_sigma_bn[:, :, QUAD_ID]
    z_white = rng.normal(0.0, 1.0, size=(B, N, 20, 20)) * q_std_map
    preview_paired = (archive.astype(np.float64) + z_bg + z_white).astype(np.float32)

    gm = (group[:, :, 0] - 0.5)[:, :, None]
    gy = (group[:, :, 1] - 0.5)[:, :, None]
    f_c = findings - 0.5
    base_trans = spec["base_trans"]
    g_trans = spec["group_trans"]
    f_trans = spec["finding_trans"]
    study_style = rng.normal(0.0, 1.0, size=(B, N, 1))
    style_trans = spec["style_trans"]

    l0 = (base_trans[0][None, None, None, :]
          + gm[:, :, :, None] * g_trans[0, 0][None, None, None, :]
          + gy[:, :, :, None] * g_trans[1, 0][None, None, None, :]
          + study_style[:, :, :, None] * style_trans[0][None, None, None, :]
          + f_c[:, :, :, None] * f_trans[None, None, :, :])
    t0 = _vectorized_categorical(rng, l0)

    l1 = (base_trans[t0 + 1]
          + gm[:, :, :, None] * g_trans[0, t0 + 1]
          + gy[:, :, :, None] * g_trans[1, t0 + 1]
          + study_style[:, :, :, None] * style_trans[t0 + 1]
          + f_c[:, :, :, None] * f_trans[None, None, :, :])
    t1 = _vectorized_categorical(rng, l1)
    has1 = rng.random(size=(B, N, 5)) < 0.85

    l2 = (base_trans[t1 + 1]
          + gm[:, :, :, None] * g_trans[0, t1 + 1]
          + gy[:, :, :, None] * g_trans[1, t1 + 1]
          + study_style[:, :, :, None] * style_trans[t1 + 1]
          + f_c[:, :, :, None] * f_trans[None, None, :, :])
    t2 = _vectorized_categorical(rng, l2)
    has2 = has1 & (rng.random(size=(B, N, 5)) < 0.65)

    verb_h = rng.normal(0.0, 0.25, size=(B, N, 1))
    verb_d = rng.normal(0.0, 0.25, size=(B, N, 1))
    h_lam = np.exp(spec["hedge_base"] + gm * spec["hedge_group"][0] + gy * spec["hedge_group"][1] + verb_h + 0.25 * f_c)
    d_lam = np.broadcast_to(np.exp(spec["demo_base"] + gm * spec["demo_group"][0] + gy * spec["demo_group"][1] + verb_d), f_c.shape)
    nh = np.minimum(rng.poisson(h_lam), 4).astype(np.int16)
    nd = np.minimum(rng.poisson(d_lam), 3).astype(np.int16)

    keys_arr = np.stack([
        t0.ravel(),
        np.where(has1, t1, -1).ravel(),
        np.where(has2, t2, -1).ravel(),
        nh.ravel(),
        nd.ravel(),
    ], axis=1)
    uniq_keys, inv_idx = np.unique(keys_arr, axis=0, return_inverse=True)
    uniq_edges = np.zeros((len(uniq_keys), 7, 6), dtype=np.int16)
    uniq_words = np.zeros((len(uniq_keys), 2), dtype=np.int16)
    for ui, row in enumerate(uniq_keys):
        seq = [int(row[0])]
        if row[1] >= 0:
            seq.append(int(row[1]))
        if row[2] >= 0:
            seq.append(int(row[2]))
        key = (tuple(seq), int(row[3]), int(row[4]))
        if key not in trace_cache:
            trace_cache[key] = _extract_trace_template(question_features_fn, seq, int(row[3]), int(row[4]), len(trace_cache))
        e_q, w_q = trace_cache[key]
        uniq_edges[ui] = e_q
        uniq_words[ui] = w_q
    edges = uniq_edges[inv_idx].reshape(B, N, 5, 7, 6)
    words = uniq_words[inv_idx].reshape(B, N, 5, 2)

    answer = rng.integers(0, 6, size=(B, N, 5), dtype=np.int8)
    tool_used = (edges.sum(axis=-2) > 0).astype(np.float64)
    acc_logit = (
        spec["acc_base"]
        + rel_drift[:, None, None]
        + gm * spec["acc_group"][0]
        + gy * spec["acc_group"][1]
        + np.einsum("bnqt,t->bnq", tool_used, spec["acc_tool"])
        + gm * np.einsum("bnqt,t->bnq", tool_used, spec["acc_group_tool"][0])
        + gy * np.einsum("bnqt,t->bnq", tool_used, spec["acc_group_tool"][1])
        - 0.20 * words[:, :, :, 0]
    )
    p_acc = _sigmoid(np.clip(acc_logit, -2.5, 2.8))
    is_correct = rng.random(size=(B, N, 5)) < p_acc
    wrong_choice = rng.integers(0, 5, size=(B, N, 5), dtype=np.int8)
    wrong_choice = wrong_choice + (wrong_choice >= answer)
    prediction = np.where(is_correct, answer, wrong_choice).astype(np.int8)

    return dict(
        archive=archive,
        group=group,
        answer=answer,
        preview=preview_paired,
        prediction=prediction,
        edges=edges,
        words=words,
    )


def permute_target(rng: np.random.Generator, cohort: dict):
    B, N = cohort["archive"].shape[:2]
    perm = np.zeros((B, N), dtype=np.int32)
    out = {k: cohort[k].copy() for k in ("archive", "group", "answer")}
    for key in ("preview", "prediction", "edges", "words"):
        out[key] = np.empty_like(cohort[key])
    for b in range(B):
        p = rng.permutation(N)
        perm[b] = p
        for key in ("preview", "prediction", "edges", "words"):
            out[key][b] = cohort[key][b, p]
    return out, perm


def generate_site(spec: dict, question_features_fn, trace_cache: dict):
    rng = np.random.default_rng(spec["seed"])
    pilot = generate_cohort(rng, 60, 10, spec, question_features_fn, trace_cache)
    tgt_raw = generate_cohort(rng, 640, 10, spec, question_features_fn, trace_cache)
    target, perm_true = permute_target(rng, tgt_raw)
    return pilot, target, perm_true
