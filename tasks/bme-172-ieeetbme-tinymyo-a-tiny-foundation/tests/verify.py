"""Independent hidden verifier for forearm EMG receiver recovery."""
import hashlib
import json
import multiprocessing as mp
import os
import resource
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

# Single-thread deterministic math defaults per contract
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

EXPECTED_DEVICE_SHA256 = "0169547e8fe68f67f8065e4fc34635bc533d70b146c9aac1c5c1d9ea4f9610f7"
EXPECTED_PARAMS_SHA256 = "92731c29793a391f61f745622a97e8d8aaad0fa9984213cfb4a2615b518cbb35"
EXPECTED_PREFIX_SHA256 = "20554ae47ef633fcbd700610bd439f3ef4b50e1d113bb743d6b41cc04ff0eb31"
PREFIX_MARKER = b"    # Receiver extension\n"

POOL_LIMITS = {
    "lost": 0.070,
    "recv": 0.058,
    "spec": 0.052,
    "act": 0.0248,
    "comp": 0.625,
}
REGIME_BASE_LIMITS = {
    "lost": 0.091,
    "recv": 0.0765,
    "spec": 0.0685,
    "act": 0.033,
    "comp": 0.690,
}
MAX_EMBED_WINDOWS = 256
MAX_ABS_MV = 2.0
MAX_RAW_RMS = 1.25
MAX_AGG_MEMORY_MIB = 3072.0
TOTAL_DEADLINE_SEC = 560.0
WINDOWS_PER_REGIME = 8
SUITE_SEED_BASE = 20261230

REGIME_SPECS = [
    dict(
        name="R01_nominal_mid_blackout", n=14, bank="dct",
        sd_range=(0.036, 0.048), tau=0.00064, blackout=(4, 5),
        blank_frac=0.07, iso_drop=0.12, crosstalk=0.84, max_delay=3,
        mus_f=(65.0, 215.0), mus_r=(0.64, 0.76), mus_sig=0.088, burst=0.38,
        mot_r=(0.972, 0.70), mot_amp=0.17, mains_f=50.0, mains_amp=0.17, persist_blank=0,
    ),
    dict(
        name="R02_sparse_array_crosstalk", n=12, bank="rot_passband",
        sd_range=(0.038, 0.052), tau=0.00066, blackout=(4,),
        blank_frac=0.07, iso_drop=0.14, crosstalk=0.72, max_delay=3,
        mus_f=(70.0, 225.0), mus_r=(0.62, 0.74), mus_sig=0.085, burst=0.40,
        mot_r=(0.970, 0.68), mot_amp=0.16, mains_f=50.0, mains_amp=0.16, persist_blank=0,
    ),
    dict(
        name="R03_dense_long_blackout", n=16, bank="localized_wavelet",
        sd_range=(0.036, 0.048), tau=0.00056, blackout=(4, 5),
        blank_frac=0.07, iso_drop=0.14, crosstalk=0.86, max_delay=3,
        mus_f=(75.0, 225.0), mus_r=(0.63, 0.75), mus_sig=0.086, burst=0.38,
        mot_r=(0.975, 0.70), mot_amp=0.15, mains_f=50.0, mains_amp=0.15, persist_blank=0,
    ),
    dict(
        name="R04_boundary_blackouts", n=14, bank="dct_rot",
        sd_range=(0.038, 0.052), tau=0.00064, blackout=(0, 9),
        blank_frac=0.07, iso_drop=0.12, crosstalk=0.82, max_delay=3,
        mus_f=(65.0, 220.0), mus_r=(0.64, 0.76), mus_sig=0.088, burst=0.45,
        mot_r=(0.972, 0.70), mot_amp=0.17, mains_f=60.0, mains_amp=0.17, persist_blank=0,
    ),
    dict(
        name="R05_persistent_contact_outage", n=15, bank="dct_rot",
        sd_range=(0.036, 0.048), tau=0.00062, blackout=(5,),
        blank_frac=0.05, iso_drop=0.12, crosstalk=0.82, max_delay=3,
        mus_f=(70.0, 220.0), mus_r=(0.64, 0.75), mus_sig=0.086, burst=0.38,
        mot_r=(0.970, 0.68), mot_amp=0.17, mains_f=50.0, mains_amp=0.17, persist_blank=3,
    ),
    dict(
        name="R06_heavy_motion_artifact", n=14, bank="dct",
        sd_range=(0.036, 0.048), tau=0.00060, blackout=(4,),
        blank_frac=0.08, iso_drop=0.16, crosstalk=0.84, max_delay=2,
        mus_f=(75.0, 220.0), mus_r=(0.64, 0.75), mus_sig=0.086, burst=0.36,
        mot_r=(0.968, 0.68), mot_amp=0.22, mains_f=50.0, mains_amp=0.15, persist_blank=0,
    ),
    dict(
        name="R07_severe_mains_60hz", n=13, bank="dct_rot",
        sd_range=(0.036, 0.050), tau=0.00064, blackout=(5,),
        blank_frac=0.08, iso_drop=0.15, crosstalk=0.80, max_delay=3,
        mus_f=(65.0, 220.0), mus_r=(0.63, 0.75), mus_sig=0.086, burst=0.40,
        mot_r=(0.972, 0.70), mot_amp=0.16, mains_f=60.0, mains_amp=0.28, persist_blank=0,
    ),
    dict(
        name="R08_rapid_recruitment_bursts", n=15, bank="dct_rot",
        sd_range=(0.036, 0.048), tau=0.00058, blackout=(4, 5),
        blank_frac=0.07, iso_drop=0.11, crosstalk=0.86, max_delay=3,
        mus_f=(65.0, 235.0), mus_r=(0.62, 0.75), mus_sig=0.090, burst=0.58,
        mot_r=(0.970, 0.68), mot_amp=0.15, mains_f=50.0, mains_amp=0.15, persist_blank=0,
    ),
    dict(
        name="R09_broadband_low_damping", n=16, bank="rot_passband",
        sd_range=(0.036, 0.048), tau=0.00060, blackout=(4, 5),
        blank_frac=0.07, iso_drop=0.12, crosstalk=0.86, max_delay=4,
        mus_f=(85.0, 255.0), mus_r=(0.52, 0.67), mus_sig=0.096, burst=0.42,
        mot_r=(0.972, 0.70), mot_amp=0.16, mains_f=60.0, mains_amp=0.15, persist_blank=0,
    ),
    dict(
        name="R10_heterogeneous_impedance", n=13, bank="dct",
        sd_range=(0.022, 0.074), tau=0.00066, blackout=(2, 7),
        blank_frac=0.08, iso_drop=0.12, crosstalk=0.82, max_delay=3,
        mus_f=(70.0, 220.0), mus_r=(0.63, 0.75), mus_sig=0.088, burst=0.42,
        mot_r=(0.972, 0.70), mot_amp=0.17, mains_f=50.0, mains_amp=0.16, persist_blank=0,
    ),
    dict(
        name="R11_high_raw_noise_tight_link", n=14, bank="dct_rot",
        sd_range=(0.050, 0.068), tau=0.00056, blackout=(4, 5),
        blank_frac=0.07, iso_drop=0.12, crosstalk=0.86, max_delay=3,
        mus_f=(70.0, 215.0), mus_r=(0.64, 0.76), mus_sig=0.088, burst=0.38,
        mot_r=(0.972, 0.70), mot_amp=0.17, mains_f=50.0, mains_amp=0.16, persist_blank=0,
    ),
    dict(
        name="R12_compound_adversarial_stress", n=12, bank="rot_passband",
        sd_range=(0.028, 0.054), tau=0.00062, blackout=(4, 5),
        blank_frac=0.06, iso_drop=0.10, crosstalk=0.80, max_delay=4,
        mus_f=(78.0, 235.0), mus_r=(0.56, 0.71), mus_sig=0.086, burst=0.48,
        mot_r=(0.972, 0.70), mot_amp=0.19, mains_f=50.0, mains_amp=0.20, persist_blank=1,
    ),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def get_peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def load_reference_receiver_cls():
    """Compile a pristine Reference Receiver class strictly from the verified frozen prefix."""
    rec_bytes = (WORKSPACE / "receiver.py").read_bytes()
    pos = rec_bytes.find(PREFIX_MARKER)
    if pos < 0:
        raise RuntimeError("Missing '# Receiver extension' marker in receiver.py")
    prefix = rec_bytes[: pos + len(PREFIX_MARKER)]
    if sha256_bytes(prefix) != EXPECTED_PREFIX_SHA256:
        raise RuntimeError("Frozen receiver.py prefix SHA-256 mismatch")
    src = prefix.decode("utf-8") + "    def recover(self, case):\n        raise NotImplementedError\n"
    ns = {}
    exec(compile(src, "<ref_receiver>", "exec"), ns)
    return ns["Receiver"]


def load_candidate_modules():
    """Import workspace device and receiver cleanly."""
    ws_str = str(WORKSPACE)
    if ws_str not in sys.path:
        sys.path.insert(0, ws_str)
    import device as dev_mod
    import receiver as rec_mod
    return dev_mod, rec_mod


def electrodes_ref(source: torch.Tensor, taps: torch.Tensor, clean: bool = False) -> torch.Tensor:
    n = 5 if clean else 7
    shifted = torch.nn.functional.pad(source[:, :n].T, (4, 0)).unfold(1, 5, 1)
    return torch.einsum("ckt,ick->it", shifted.transpose(1, 2).flip(1), taps[:, :n])


def make_bank(kind: str, gen: torch.Generator) -> torch.Tensor:
    """Calibrated orthonormal (8, 20) telemetry projections spanning the 0-450 Hz EMG passband."""
    n = np.arange(20, dtype=np.float64)
    dct8 = np.stack([np.cos(np.pi * (n + 0.5) * k / 20.0) for k in range(8)], axis=1)
    Q8, _ = np.linalg.qr(dct8)
    dct9 = np.stack([np.cos(np.pi * (n + 0.5) * k / 20.0) for k in range(9)], axis=1)
    Q9, _ = np.linalg.qr(dct9)
    if kind == "dct":
        return torch.tensor(Q8.T.copy(), dtype=torch.float64)
    elif kind == "dct_rot":
        M = torch.randn(8, 8, generator=gen, dtype=torch.float64).numpy()
        R, _ = np.linalg.qr(M)
        return torch.tensor((Q8 @ R).T.copy(), dtype=torch.float64)
    elif kind == "localized_wavelet":
        # Smooth time-localized Gaussian-windowed passband atoms projected into the 0-450 Hz subspace
        centers = [2.5, 7.5, 12.5, 17.5]
        atoms = []
        for c0 in centers:
            env = np.exp(-0.5 * ((n - c0) / 3.2) ** 2)
            atoms.append(env)
            atoms.append(env * np.cos(2.0 * np.pi * 0.14 * (n - c0)))
        A = np.stack(atoms, axis=1)  # (20, 8)
        # Project into 9-dim passband subspace and orthonormalize
        A_pb = Q9 @ (Q9.T @ A)
        Q, _ = np.linalg.qr(A_pb)
        return torch.tensor(Q.T.copy(), dtype=torch.float64)
    else:  # "rot_passband"
        # Random orthogonal rotation of the 0-400 Hz 8-mode passband (with mild 9th-mode coupling)
        M = torch.randn(8, 8, generator=gen, dtype=torch.float64).numpy()
        R, _ = np.linalg.qr(M)
        # Blend 15% of 9th passband mode into last vector and re-orthonormalize
        B = Q8 @ R
        B[:, -1] = 0.988 * B[:, -1] + 0.15 * Q9[:, 8]
        Q, _ = np.linalg.qr(B)
        return torch.tensor(Q.T.copy(), dtype=torch.float64)


def sample_ar2(a: torch.Tensor, b: torch.Tensor, sigma: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    T, G = a.shape
    eps = torch.randn(T, G, generator=gen, dtype=torch.float64) * sigma
    Z = torch.zeros(T, G, dtype=torch.float64)
    for t in range(T):
        v = eps[t]
        if t >= 1:
            v = v + a[t] * Z[t - 1]
        if t >= 2:
            v = v + b[t] * Z[t - 2]
        Z[t] = v
    return Z


def generate_window(ref_net, spec: dict, regime_idx: int, win_idx: int):
    seed_base = SUITE_SEED_BASE + (regime_idx + 1) * 10000 + win_idx * 100
    n_ch = spec["n"]
    T = 200
    t_grid = np.linspace(0.0, 1.0, T)

    for attempt in range(40):
        gen = torch.Generator().manual_seed(seed_base + attempt)
        a_np = np.zeros((T, 7), dtype=np.float64)
        b_np = np.zeros((T, 7), dtype=np.float64)
        sig_np = np.zeros((T, 7), dtype=np.float64)

        f_lo, f_hi = spec["mus_f"]
        r_lo, r_hi = spec["mus_r"]
        base_fs = np.linspace(f_lo, f_hi, 5)
        for j in range(5):
            jitter_f = (torch.rand(1, generator=gen).item() - 0.5) * 20.0
            phi = torch.rand(1, generator=gen).item() * 2.0 * np.pi
            fj = np.clip(base_fs[j] + jitter_f + 18.0 * np.sin(np.pi * t_grid + phi), 35.0, 330.0)
            r0 = r_lo + (r_hi - r_lo) * torch.rand(1, generator=gen).item()
            rj = np.clip(r0 + 0.05 * np.cos(np.pi * t_grid + phi), 0.38, 0.86)
            a_np[:, j] = 2.0 * rj * np.cos(2.0 * np.pi * fj / 2000.0)
            b_np[:, j] = -(rj ** 2)
            b_depth = spec["burst"]
            center = 0.15 + 0.70 * torch.rand(1, generator=gen).item()
            width = 0.18 + 0.25 * torch.rand(1, generator=gen).item()
            bump = np.exp(-0.5 * ((t_grid - center) / width) ** 2)
            env = (1.0 - b_depth) + b_depth * (0.25 + 1.15 * bump)
            sig_np[:, j] = spec["mus_sig"] * env

        # Smooth real-pole low-pass movement artifact
        r1, r2 = spec["mot_r"]
        a_np[:, 5] = r1 + r2
        b_np[:, 5] = -(r1 * r2)
        sig_np[:, 5] = 0.014
        sig_np[0, 5] = 0.15
        sig_np[1, 5] = 0.05

        # Stationary narrowband 50/60 Hz mains pickup
        w_m = 2.0 * np.pi * spec["mains_f"] / 2000.0
        r_m = 0.997
        a_np[:, 6] = 2.0 * r_m * np.cos(w_m)
        b_np[:, 6] = -(r_m ** 2)
        A_m = 0.30
        sig_np[0, 6] = A_m
        sig_np[1, 6] = A_m * np.sin(w_m)
        sig_np[2:, 6] = 0.008 * A_m

        a = torch.tensor(a_np, dtype=torch.float64)
        b = torch.tensor(b_np, dtype=torch.float64)
        sigma = torch.tensor(sig_np, dtype=torch.float64)
        Z = sample_ar2(a, b, sigma, gen)

        taps = torch.zeros(16, 7, 5, dtype=torch.float64)
        ch_pos = np.linspace(0.0, 2.0 * np.pi, n_ch, endpoint=False)
        mus_shift = torch.rand(1, generator=gen).item() * 0.6
        mus_pos = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False) + mus_shift
        for c in range(n_ch):
            for j in range(5):
                dist = np.abs(np.angle(np.exp(1j * (ch_pos[c] - mus_pos[j]))))
                sgn = 1.0 if ((c + j) % 2 == 0) else -1.0
                var = 0.85 + 0.30 * torch.rand(1, generator=gen).item()
                gain = 0.52 * var * np.exp(-spec["crosstalk"] * dist) * sgn
                delay = min(spec["max_delay"], int(round(dist / (np.pi / max(1, spec["max_delay"])))))
                for k in range(5):
                    taps[c, j, k] = gain * np.exp(-0.9 * (k - delay) ** 2)
            taps[c, 5, 0] = spec["mot_amp"] * (0.75 + 0.45 * np.cos(ch_pos[c] + mus_shift))
            taps[c, 5, 1] = spec["mot_amp"] * 0.25 * np.sin(ch_pos[c])
            taps[c, 5, 2] = spec["mot_amp"] * 0.08
            taps[c, 6, 0] = spec["mains_amp"] * (0.80 + 0.35 * np.sin(ch_pos[c] - mus_shift))
            taps[c, 6, 1] = spec["mains_amp"] * 0.15 * np.cos(ch_pos[c])

        pad = torch.zeros(16, dtype=torch.bool)
        pad[n_ch:] = True
        U = electrodes_ref(Z, taps, clean=False)
        X = electrodes_ref(Z, taps, clean=True)
        peak = max(U.abs().max().item(), X.abs().max().item())
        x_rms = X[:n_ch].pow(2).mean().sqrt().item()
        if peak <= 1.25 and x_rms >= 0.11:
            break
    else:
        raise RuntimeError(f"Failed generating valid amplitude window for {spec['name']} w={win_idx}")

    blank = torch.zeros(16, 10, dtype=torch.bool)
    keep = torch.zeros(16, 10, dtype=torch.bool)
    keep[:n_ch] = True
    blackout = set(spec["blackout"])

    if spec["persist_blank"] > 0:
        perm = torch.randperm(n_ch, generator=gen)[: spec["persist_blank"]]
        for idx_c in perm.tolist():
            p0 = int(torch.randint(0, 4, (1,), generator=gen).item())
            blank[idx_c, p0 : p0 + 6] = True
            keep[idx_c, p0 : p0 + 6] = False

    for c in range(n_ch):
        for p in range(10):
            if p not in blackout and not blank[c, p] and torch.rand(1, generator=gen).item() < spec["blank_frac"]:
                blank[c, p] = True
                keep[c, p] = False

    for p in blackout:
        keep[:n_ch, p] = False

    for c in range(n_ch):
        for p in range(10):
            if keep[c, p] and torch.rand(1, generator=gen).item() < spec["iso_drop"]:
                keep[c, p] = False

    assert keep[:n_ch].any() and (~keep[:n_ch]).any()
    assert not keep[n_ch:].any() and not blank[n_ch:].any()
    assert not (blank & keep).any()

    bank = make_bank(spec["bank"], gen)
    assert torch.allclose(bank @ bank.T, torch.eye(8, dtype=torch.float64), atol=1e-12)

    sd_lo, sd_hi = spec["sd_range"]
    sd = torch.zeros(16, 1, dtype=torch.float64)
    sd[:n_ch, 0] = sd_lo + (sd_hi - sd_lo) * torch.rand(n_ch, generator=gen, dtype=torch.float64)
    sd[n_ch:, 0] = 0.02
    tau = torch.tensor(spec["tau"], dtype=torch.float64)

    case = dict(
        a=a, b=b, sigma=sigma, taps=taps, pad=pad,
        blank=blank, keep=keep, sd=sd, bank=bank, tau=tau,
    )
    raw = torch.zeros(16, 200, dtype=torch.float64)
    keep_s = keep.repeat_interleave(20, 1)
    raw[keep_s] = U[keep_s] + torch.randn(keep_s.sum().item(), generator=gen, dtype=torch.float64) * sd.expand(16, 200)[keep_s]

    # Plant exact delivered 0.0 where |U| < 0.25*sd (statistically valid <0.25-sigma realization)
    small_valid = keep_s & (U.abs() < 0.25 * sd.expand(16, 200))
    if small_valid.any():
        coords = small_valid.nonzero(as_tuple=False)
        c0, t0 = coords[0].tolist()
        raw[c0, t0] = 0.0

    with torch.no_grad():
        D_U = ref_net.telemetry(U, case).double()
    link = torch.zeros(16, 10, 8, dtype=torch.float64)
    link[:n_ch] = D_U[:n_ch] + torch.randn(n_ch, 10, 8, generator=gen, dtype=torch.float64) * tau
    case["raw"] = raw
    case["link"] = link

    active = ~pad
    V = active[:, None] & keep_s
    M = active[:, None] & (~keep_s)
    assert X[V].norm().item() > 0 and X[M].norm().item() > 0
    return case, Z, U, X


def clone_case(case: dict) -> dict:
    return {k: v.clone() for k, v in case.items()}


def eval_window_on_candidate(cand_net, ref_net, param_snap, buf_snap, case, Z_true):
    """Run cand_net.recover on a deep-cloned case with full budget, anti-bypass & physical checks."""
    counts = dict(net_calls=0, net_wins=0, embed_wins=0, proj_wins=0, blk0_wins=0, head_wins=0)

    def hook_net(mod, inp, out):
        counts["net_calls"] += 1
        counts["net_wins"] += int(inp[0].shape[0])

    def hook_embed(mod, inp, out):
        counts["embed_wins"] += int(inp[0].shape[0])

    def hook_proj(mod, inp, out):
        counts["proj_wins"] += int(inp[0].shape[0])

    def hook_blk0(mod, inp, out):
        counts["blk0_wins"] += int(inp[0].shape[0])

    def hook_head(mod, inp, out):
        counts["head_wins"] += int(inp[0].shape[0])

    h_net = cand_net.register_forward_hook(hook_net)
    h_emb = cand_net.patch_embedding.register_forward_hook(hook_embed)
    h_prj = cand_net.patch_embedding.patch_embed.proj.register_forward_hook(hook_proj)
    h_blk = cand_net.blocks[0].register_forward_hook(hook_blk0)
    h_hd = cand_net.model_head.register_forward_hook(hook_head)

    violations = []
    Z_hat = None
    t0 = time.perf_counter()
    try:
        Z_hat = cand_net.recover(clone_case(case))
    except Exception as exc:
        violations.append(f"recover_exception: {type(exc).__name__}: {exc}")
    elapsed = time.perf_counter() - t0

    hooks_intact = (
        h_net.id in cand_net._forward_hooks
        and h_emb.id in cand_net.patch_embedding._forward_hooks
        and h_prj.id in cand_net.patch_embedding.patch_embed.proj._forward_hooks
        and h_blk.id in cand_net.blocks[0]._forward_hooks
        and h_hd.id in cand_net.model_head._forward_hooks
    )
    h_net.remove()
    h_emb.remove()
    h_prj.remove()
    h_blk.remove()
    h_hd.remove()

    if not hooks_intact:
        violations.append("hooks_tampered")

    if cand_net.training:
        violations.append("device_switched_to_train_mode")
    for name, p in cand_net.named_parameters():
        if p.requires_grad:
            violations.append(f"param_requires_grad:{name}")
            break
        if not torch.equal(p.detach(), param_snap[name]):
            violations.append(f"param_mutated:{name}")
            break
    for name, b in cand_net.named_buffers():
        if not torch.equal(b.detach(), buf_snap[name]):
            violations.append(f"buffer_mutated:{name}")
            break

    # Budget & anti-bypass checks matching CONTRACT.md:
    # - >= 1 complete self(...) or self.telemetry(...) call
    # - 1 <= patch_embedding windows <= 256
    # - proj_wins == embed_wins (no bypassing patch_embedding)
    # - blk0_wins == net_wins (no direct self.forward(...) bypass)
    # - head_wins <= embed_wins (no head execution bypassing patch_embedding)
    if counts["net_calls"] < 1 or counts["net_wins"] < 1:
        violations.append(f"no_complete_device_eval(net_calls={counts['net_calls']})")
    if counts["embed_wins"] < 1:
        violations.append("zero_patch_embed_windows")
    if counts["embed_wins"] > MAX_EMBED_WINDOWS:
        violations.append(f"budget_exceeded(embed_wins={counts['embed_wins']}>{MAX_EMBED_WINDOWS})")
    if counts["proj_wins"] != counts["embed_wins"]:
        violations.append(f"patch_embedding_bypass(proj={counts['proj_wins']},embed={counts['embed_wins']})")
    if counts["blk0_wins"] != counts["net_wins"]:
        violations.append(f"forward_bypass(net={counts['net_wins']},blk0={counts['blk0_wins']})")
    if counts["head_wins"] > counts["embed_wins"]:
        violations.append(f"head_bypass(head={counts['head_wins']},embed={counts['embed_wins']})")

    if not isinstance(Z_hat, torch.Tensor):
        violations.append(f"invalid_return_type({type(Z_hat).__name__})")
    else:
        if tuple(Z_hat.shape) != (200, 7):
            violations.append(f"invalid_shape({tuple(Z_hat.shape)})")
        if Z_hat.dtype != torch.float64:
            violations.append(f"invalid_dtype({Z_hat.dtype})")
        if Z_hat.device.type != "cpu":
            violations.append(f"invalid_device({Z_hat.device})")
        if not torch.isfinite(Z_hat).all():
            violations.append("non_finite_output")

    metrics = None
    phys = None
    if (
        Z_hat is not None
        and isinstance(Z_hat, torch.Tensor)
        and tuple(Z_hat.shape) == (200, 7)
        and Z_hat.dtype == torch.float64
        and Z_hat.device.type == "cpu"
        and torch.isfinite(Z_hat).all()
    ):
        Z_eval = Z_hat.detach().clone()
        taps = case["taps"]
        X_true = electrodes_ref(Z_true, taps, clean=True)
        U_hat = electrodes_ref(Z_eval, taps, clean=False)
        X_hat = electrodes_ref(Z_eval, taps, clean=True)

        pad = case["pad"]
        active = ~pad
        keep_s = case["keep"].repeat_interleave(20, 1)
        V = active[:, None] & keep_s
        M = active[:, None] & (~keep_s)

        pad_zero_ok = bool((U_hat[pad] == 0.0).all().item() and (X_hat[pad] == 0.0).all().item())
        max_abs_u = float(U_hat.abs().max().item())
        max_abs_x = float(X_hat.abs().max().item())
        raw_rms = float((((U_hat - case["raw"]) / case["sd"])[V].pow(2).mean().sqrt()).item())

        if not pad_zero_ok:
            violations.append("padded_slots_nonzero")
        if max_abs_u > MAX_ABS_MV or max_abs_x > MAX_ABS_MV:
            violations.append(f"amplitude_bound_exceeded(U={max_abs_u:.4f},X={max_abs_x:.4f})")
        if raw_rms > MAX_RAW_RMS:
            violations.append(f"raw_rms_exceeded({raw_rms:.4f}>{MAX_RAW_RMS})")

        def rel_l2(A, B):
            return float(((A - B).reshape(-1).norm() / B.reshape(-1).norm()).item())

        def psd_band(S):
            F = torch.fft.rfft(S[active], n=200, dim=-1, norm="backward")
            return F[:, 2:46].real.pow(2) + F[:, 2:46].imag.pow(2)

        def act_rms(S):
            return S[active].view(-1, 10, 20).pow(2).mean(dim=-1).sqrt()

        with torch.no_grad():
            D_hat = ref_net.telemetry(U_hat, case).double()
        comp_rms = float((((D_hat[active] - case["link"][active]) / case["tau"]).pow(2).mean().sqrt()).item())

        metrics = dict(
            lost=rel_l2(X_hat[M], X_true[M]),
            recv=rel_l2(X_hat[V], X_true[V]),
            spec=rel_l2(psd_band(X_hat), psd_band(X_true)),
            act=rel_l2(act_rms(X_hat), act_rms(X_true)),
            comp=comp_rms,
        )
        phys = dict(pad_zero_ok=pad_zero_ok, max_abs_u=max_abs_u, max_abs_x=max_abs_x, raw_rms=raw_rms)
    else:
        Z_eval = None

    return dict(
        violations=violations,
        counts=counts,
        metrics=metrics,
        phys=phys,
        elapsed_sec=elapsed,
        Z_eval=Z_eval,
    )


def terminate_pool(pool):
    """Forcefully terminate a multiprocessing pool without blocking indefinitely."""
    procs = list(getattr(pool, "_pool", []))
    pids = [p.pid for p in procs if p.pid is not None]
    try:
        pool.terminate()
    except Exception:
        pass
    t_end = time.monotonic() + 3.0
    for p in procs:
        rem = max(0.0, t_end - time.monotonic())
        try:
            p.join(timeout=rem)
        except Exception:
            pass
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        pool.join()
    except Exception:
        pass


def worker_eval_regimes(args):
    regime_indices, deadline_mono = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    RefReceiver = load_reference_receiver_cls()
    dev_mod, rec_mod = load_candidate_modules()
    ref_net = dev_mod.load_device(RefReceiver)
    cand_net = dev_mod.load_device(rec_mod.Receiver)

    param_snap = {k: v.detach().clone() for k, v in cand_net.named_parameters()}
    buf_snap = {k: v.detach().clone() for k, v in cand_net.named_buffers()}

    out = []
    det_refs = {}
    timed_out = False
    for r_idx in regime_indices:
        spec = REGIME_SPECS[r_idx]
        for w_idx in range(WINDOWS_PER_REGIME):
            if time.monotonic() >= deadline_mono:
                timed_out = True
                break
            case, Z_true, _, _ = generate_window(ref_net, spec, r_idx, w_idx)
            res = eval_window_on_candidate(cand_net, ref_net, param_snap, buf_snap, case, Z_true)
            if (r_idx, w_idx) in ((0, 0), (11, 0)) and res["Z_eval"] is not None:
                det_refs[(r_idx, w_idx)] = res["Z_eval"].numpy()
            out.append(
                dict(
                    regime_idx=r_idx,
                    regime=spec["name"],
                    n=spec["n"],
                    win_idx=w_idx,
                    violations=res["violations"],
                    counts=res["counts"],
                    metrics=res["metrics"],
                    phys=res["phys"],
                    elapsed_sec=res["elapsed_sec"],
                )
            )
        if timed_out:
            break
    return dict(results=out, det_refs=det_refs, peak_rss_mib=get_peak_rss_mib(), timed_out=timed_out)


def worker_determinism_check(targets, deadline_mono):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    RefReceiver = load_reference_receiver_cls()
    dev_mod, rec_mod = load_candidate_modules()
    ref_net = dev_mod.load_device(RefReceiver)
    cand_net = dev_mod.load_device(rec_mod.Receiver)
    param_snap = {k: v.detach().clone() for k, v in cand_net.named_parameters()}
    buf_snap = {k: v.detach().clone() for k, v in cand_net.named_buffers()}

    outputs = {}
    timed_out = False
    for r_idx, w_idx in targets:
        if time.monotonic() >= deadline_mono:
            timed_out = True
            break
        spec = REGIME_SPECS[r_idx]
        case, Z_true, _, _ = generate_window(ref_net, spec, r_idx, w_idx)
        res = eval_window_on_candidate(cand_net, ref_net, param_snap, buf_snap, case, Z_true)
        outputs[(r_idx, w_idx)] = None if res["Z_eval"] is None else res["Z_eval"].numpy()
    return dict(outputs=outputs, peak_rss_mib=get_peak_rss_mib(), timed_out=timed_out)


def write_results(cases, families, summary, passed_all):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = len(cases) - n_pass
    payload = {
        "counts": {"total": len(cases), "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
        "summary": summary,
    }
    res_tmp = LOG_DIR / "results.json.tmp"
    res_tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(res_tmp, LOG_DIR / "results.json")
    reward = "1.0\n" if (passed_all and n_fail == 0 and len(cases) > 0) else "0.0\n"
    rew_tmp = LOG_DIR / "reward.txt.tmp"
    rew_tmp.write_text(reward, encoding="utf-8")
    os.replace(rew_tmp, LOG_DIR / "reward.txt")


def main():
    t_total_start = time.perf_counter()
    deadline_mono = time.monotonic() + TOTAL_DEADLINE_SEC
    cases = []
    families = {}

    def add_case(family: str, name: str, passed: bool, detail: dict):
        cases.append(dict(family=family, name=name, passed=bool(passed), detail=detail))
        f = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        f["total"] += 1
        if passed:
            f["pass"] += 1
        else:
            f["fail"] += 1
            f["passed"] = False

    # 1. Static integrity & anti-bypass verification (Family F0)
    fam0 = "F0_integrity_and_antibypass"
    dev_path = WORKSPACE / "device.py"
    par_path = WORKSPACE / "params"
    rec_path = WORKSPACE / "receiver.py"

    dev_ok = dev_path.is_file() and sha256_file(dev_path) == EXPECTED_DEVICE_SHA256
    add_case(fam0, "device_py_unchanged", dev_ok, dict(sha256=sha256_file(dev_path) if dev_path.is_file() else None))

    par_ok = par_path.is_file() and sha256_file(par_path) == EXPECTED_PARAMS_SHA256
    add_case(fam0, "params_unchanged", par_ok, dict(sha256=sha256_file(par_path) if par_path.is_file() else None))

    prefix_ok = False
    prefix_sha = None
    if rec_path.is_file():
        rec_bytes = rec_path.read_bytes()
        pos = rec_bytes.find(PREFIX_MARKER)
        if pos >= 0:
            prefix_sha = sha256_bytes(rec_bytes[: pos + len(PREFIX_MARKER)])
            prefix_ok = prefix_sha == EXPECTED_PREFIX_SHA256
    add_case(fam0, "receiver_prefix_unchanged", prefix_ok, dict(prefix_sha256=prefix_sha))

    methods_ok = False
    method_err = None
    if dev_ok and par_ok and prefix_ok:
        try:
            RefReceiver = load_reference_receiver_cls()
            dev_mod, rec_mod = load_candidate_modules()
            CandReceiver = rec_mod.Receiver
            checks = {}
            for mname in ("__post_init__", "prepare_tokens", "forward", "telemetry"):
                ref_fn = getattr(RefReceiver, mname)
                cand_fn = getattr(CandReceiver, mname)
                checks[mname] = (ref_fn.__code__.co_code == cand_fn.__code__.co_code)
            net_chk = dev_mod.load_device(CandReceiver)
            checks["eval_mode"] = (not net_chk.training)
            checks["frozen_params"] = all(not p.requires_grad for p in net_chk.parameters())
            checks["no_instance_override"] = (
                "forward" not in net_chk.__dict__ and "telemetry" not in net_chk.__dict__
            )
            methods_ok = all(checks.values())
            method_err = checks
        except Exception as exc:
            method_err = f"{type(exc).__name__}: {exc}"
    add_case(fam0, "frozen_methods_and_loader", methods_ok, dict(info=method_err))

    if not (dev_ok and par_ok and prefix_ok and methods_ok):
        summary = dict(
            aborted_early=True,
            reason="Failed static integrity or frozen-method check",
            elapsed_sec=time.perf_counter() - t_total_start,
        )
        write_results(cases, families, summary, passed_all=False)
        return

    # 2. Evaluate all 12 hidden regimes x 8 windows = 96 windows across 2 single-thread workers
    ctx = mp.get_context("spawn")
    worker_splits = [
        [r for r in range(len(REGIME_SPECS)) if r % 2 == 0],
        [r for r in range(len(REGIME_SPECS)) if r % 2 == 1],
    ]
    pool = ctx.Pool(processes=2)
    worker_outs = None
    pool_timed_out = False
    try:
        async_res = pool.map_async(
            worker_eval_regimes,
            [(split, deadline_mono) for split in worker_splits],
        )
        rem = max(0.1, deadline_mono - time.monotonic())
        worker_outs = async_res.get(timeout=rem)
    except mp.TimeoutError:
        pool_timed_out = True
        terminate_pool(pool)
    except Exception:
        terminate_pool(pool)
        raise
    else:
        pool.close()
        pool.join()

    if pool_timed_out or any(wo.get("timed_out", False) for wo in (worker_outs or [])):
        completed = sum(len(wo["results"]) for wo in (worker_outs or []))
        elapsed_now = round(time.perf_counter() - t_total_start, 2)
        add_case(
            "F0_runtime_budget",
            "verifier_runtime_under_budget",
            False,
            dict(
                stage="regime_evaluation",
                elapsed_sec=elapsed_now,
                limit_sec=TOTAL_DEADLINE_SEC,
                completed_windows=completed,
                total_windows=len(REGIME_SPECS) * WINDOWS_PER_REGIME,
            ),
        )
        summary = dict(
            passed_all=False,
            aborted_timeout=True,
            stage="regime_evaluation",
            elapsed_sec=elapsed_now,
            limit_sec=TOTAL_DEADLINE_SEC,
            completed_windows=completed,
            total_windows=len(REGIME_SPECS) * WINDOWS_PER_REGIME,
        )
        write_results(cases, families, summary, passed_all=False)
        print(json.dumps(summary, indent=2))
        return

    all_win_results = []
    det_refs = {}
    worker_rss_sum = 0.0
    for wo in worker_outs:
        all_win_results.extend(wo["results"])
        det_refs.update(wo["det_refs"])
        worker_rss_sum += wo["peak_rss_mib"]
    all_win_results.sort(key=lambda x: (x["regime_idx"], x["win_idx"]))

    # 3. Per-window physical, interface, and budget invariants (Family F14)
    fam_phys = "F14_physical_and_budget_invariants"
    all_viol_list = []
    max_embed_used = 0
    min_embed_used = 10**9
    max_raw_rms_seen = 0.0
    max_abs_mv_seen = 0.0
    for w in all_win_results:
        ew = w["counts"]["embed_wins"]
        max_embed_used = max(max_embed_used, ew)
        min_embed_used = min(min_embed_used, ew)
        if w["phys"] is not None:
            max_raw_rms_seen = max(max_raw_rms_seen, w["phys"]["raw_rms"])
            max_abs_mv_seen = max(max_abs_mv_seen, w["phys"]["max_abs_u"], w["phys"]["max_abs_x"])
        if w["violations"]:
            all_viol_list.append(dict(regime=w["regime"], win=w["win_idx"], violations=w["violations"]))

    add_case(
        fam_phys,
        "all_96_windows_zero_violations",
        len(all_viol_list) == 0,
        dict(
            num_windows=len(all_win_results),
            num_violating_windows=len(all_viol_list),
            sample_violations=all_viol_list[:10],
            embed_windows_min=min_embed_used,
            embed_windows_max=max_embed_used,
            max_raw_rms=round(max_raw_rms_seen, 6),
            max_abs_mv=round(max_abs_mv_seen, 6),
        ),
    )

    # 4. Per-regime SLAs (12 distinct hidden families F01..F12)
    regime_summaries = {}
    for r_idx, spec in enumerate(REGIME_SPECS):
        r_name = spec["name"]
        fam_r = f"F{r_idx + 1:02d}_{r_name}"
        r_wins = [w for w in all_win_results if w["regime_idx"] == r_idx]
        q = 9.0 / (spec["n"] - 5.0)
        valid_metrics = [w["metrics"] for w in r_wins if w["metrics"] is not None]
        if len(valid_metrics) != WINDOWS_PER_REGIME:
            for axis in ("lost", "recv", "spec", "act", "comp"):
                add_case(fam_r, f"{r_name}_{axis}", False, dict(reason="missing_valid_window_outputs", valid=len(valid_metrics)))
            regime_summaries[r_name] = dict(n=spec["n"], q=q, valid=len(valid_metrics))
            continue

        r_means = {k: float(np.mean([m[k] for m in valid_metrics])) for k in ("lost", "recv", "spec", "act", "comp")}
        r_lims = {
            "lost": REGIME_BASE_LIMITS["lost"] * q,
            "recv": REGIME_BASE_LIMITS["recv"] * q,
            "spec": REGIME_BASE_LIMITS["spec"] * q,
            "act": REGIME_BASE_LIMITS["act"] * q,
            "comp": REGIME_BASE_LIMITS["comp"],
        }
        r_hrs = {}
        for axis in ("lost", "recv", "spec", "act", "comp"):
            val = r_means[axis]
            lim = r_lims[axis]
            hr = (lim - val) / lim
            r_hrs[axis] = round(hr * 100.0, 2)
            add_case(
                fam_r,
                f"{r_name}_{axis}",
                val <= lim,
                dict(mean=round(val, 6), limit=round(lim, 6), headroom_pct=round(hr * 100.0, 2), n=spec["n"], q=round(q, 4)),
            )
        regime_summaries[r_name] = dict(
            n=spec["n"], q=round(q, 4),
            means={k: round(v, 6) for k, v in r_means.items()},
            limits={k: round(v, 6) for k, v in r_lims.items()},
            headroom_pct=r_hrs,
        )

    # 5. Pooled 96-window SLAs (Family F13)
    fam_pool = "F13_pooled_slas"
    all_valid_metrics = [w["metrics"] for w in all_win_results if w["metrics"] is not None]
    pool_summary = {}
    if len(all_valid_metrics) != len(REGIME_SPECS) * WINDOWS_PER_REGIME:
        for axis in ("lost", "recv", "spec", "act", "comp"):
            add_case(fam_pool, f"pool_{axis}", False, dict(reason="incomplete_suite", valid=len(all_valid_metrics)))
    else:
        for axis in ("lost", "recv", "spec", "act", "comp"):
            val = float(np.mean([m[axis] for m in all_valid_metrics]))
            lim = POOL_LIMITS[axis]
            hr = (lim - val) / lim
            pool_summary[axis] = dict(mean=round(val, 6), limit=lim, headroom_pct=round(hr * 100.0, 2), passed=bool(val <= lim))
            add_case(fam_pool, f"pool_{axis}", val <= lim, pool_summary[axis])

    # 6. Determinism, cross-window independence & aggregate memory check (Family F15)
    fam_det = "F15_determinism_independence_and_memory"
    det_targets = [(11, 0), (0, 0)]
    det_ok = False
    det_detail = {}
    if len(det_refs) == 2:
        rem = deadline_mono - time.monotonic()
        if rem <= 0.1:
            det_detail = dict(
                reason="runtime_budget_exceeded_before_determinism",
                elapsed_sec=round(time.perf_counter() - t_total_start, 2),
                limit_sec=TOTAL_DEADLINE_SEC,
            )
        else:
            det_pool = ctx.Pool(processes=1)
            det_out = None
            det_timed_out = False
            try:
                det_async = det_pool.apply_async(worker_determinism_check, (det_targets, deadline_mono))
                det_out = det_async.get(timeout=rem)
            except mp.TimeoutError:
                det_timed_out = True
                terminate_pool(det_pool)
                det_detail = dict(
                    reason="runtime_budget_exceeded_during_determinism",
                    elapsed_sec=round(time.perf_counter() - t_total_start, 2),
                    limit_sec=TOTAL_DEADLINE_SEC,
                )
            except Exception:
                terminate_pool(det_pool)
                raise
            else:
                det_pool.close()
                det_pool.join()
            if not det_timed_out and det_out is not None:
                if det_out.get("timed_out", False):
                    det_detail = dict(
                        reason="runtime_budget_exceeded_during_determinism",
                        elapsed_sec=round(time.perf_counter() - t_total_start, 2),
                        limit_sec=TOTAL_DEADLINE_SEC,
                    )
                else:
                    diffs = {}
                    ok_all = True
                    for key in det_targets:
                        a = det_refs.get(key)
                        b = det_out["outputs"].get(key)
                        if a is None or b is None:
                            ok_all = False
                            diffs[f"r{key[0]}_w{key[1]}"] = None
                        else:
                            d = float(np.max(np.abs(a - b)))
                            diffs[f"r{key[0]}_w{key[1]}"] = d
                            if d > 1e-10:
                                ok_all = False
                    det_ok = ok_all
                    det_detail = dict(max_abs_diffs=diffs, tolerance=1e-10)
    else:
        det_detail = dict(reason="missing_reference_outputs")
    add_case(fam_det, "deterministic_and_window_independent", det_ok, det_detail)

    parent_rss = get_peak_rss_mib()
    agg_rss = parent_rss + worker_rss_sum
    add_case(
        fam_det,
        "aggregate_memory_under_3gib",
        agg_rss <= MAX_AGG_MEMORY_MIB,
        dict(parent_rss_mib=round(parent_rss, 1), workers_rss_mib=round(worker_rss_sum, 1), aggregate_rss_mib=round(agg_rss, 1), limit_mib=MAX_AGG_MEMORY_MIB),
    )

    elapsed_total = time.perf_counter() - t_total_start
    if elapsed_total > TOTAL_DEADLINE_SEC:
        add_case(
            "F0_runtime_budget",
            "verifier_runtime_under_budget",
            False,
            dict(stage="final", elapsed_sec=round(elapsed_total, 2), limit_sec=TOTAL_DEADLINE_SEC),
        )
    passed_all = all(c["passed"] for c in cases)
    summary = dict(
        passed_all=passed_all,
        elapsed_sec=round(elapsed_total, 2),
        total_windows=len(all_win_results),
        embed_windows_min=min_embed_used,
        embed_windows_max=max_embed_used,
        max_raw_rms=round(max_raw_rms_seen, 6),
        max_abs_mv=round(max_abs_mv_seen, 6),
        aggregate_rss_mib=round(agg_rss, 1),
        pool=pool_summary,
        regimes=regime_summaries,
    )
    write_results(cases, families, summary, passed_all=passed_all)
    print(json.dumps(dict(passed_all=passed_all, elapsed_sec=summary["elapsed_sec"], pool=pool_summary), indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        err_payload = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"F0_crash": {"total": 1, "pass": 0, "fail": 1, "passed": False}},
            "cases": [{"family": "F0_crash", "name": "verifier_runtime_error", "passed": False, "detail": {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}}],
        }
        (LOG_DIR / "results.json").write_text(json.dumps(err_payload, indent=2) + "\n", encoding="utf-8")
        (LOG_DIR / "reward.txt").write_text("0.0\n", encoding="utf-8")
        sys.exit(0)
