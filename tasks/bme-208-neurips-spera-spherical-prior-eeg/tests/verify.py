"""Independent hidden verifier for split-bank scalp EEG recovery."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import resource
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np
import torch


WORKSPACE = pathlib.Path("/workspace")
EEG_DIR = WORKSPACE / "eeg"
LOGS_DIR = pathlib.Path("/logs/verifier")

# Exact SHA-256 digests of the fixed public package files and fixed prefixes up to '# BEGIN EXTENSION\n'.
FIXED_FILES = {
    "__init__.py": ("01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b", 1),
    "config.py": ("5500eaae61dd458f7d5e7abb9214ddd9eef7cb95f4809422d7f1394d09571acc", 1233),
    "layers.py": ("422669e86e08b1ea3891b5a4acddec295ac57d9e626f0ccfb98b46a65e8de331", 7015),
    "views.py": ("45be2235451fb4441d90e1c2180ee251a2997d11548432375ac10fbc3bead894", 2457),
}
FIXED_PREFIXES = {
    "spatial.py": ("93d08abfd4585048334f21cd2f411946b475bf4e188cde5371f9aaaeb3fcb242", 4305),
    "encoder.py": ("7587ebc832c4b3707e72d899d369e1948bac20329edbac9216977c8f87864844", 19204),
}
SUPPLIED_FILES = list(FIXED_FILES.keys()) + list(FIXED_PREFIXES.keys())
MAX_MODULE_BYTES = 1024 * 1024  # 1 MiB
MAX_RSS_KIB = 3 * 1024 * 1024   # 3 GiB

METRICS = ("voltage", "latent", "relation", "power", "clock", "contact")
LIMITS = {key: [1.0]*6 for key in ("mobile","frontal","sparse","traction","pooled")}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def module_state_digest(mod: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, param in sorted(mod.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(param.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def record_digest(record: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(record.keys()):
        arr = np.ascontiguousarray(record[k])
        h.update(k.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def check_fixed_integrity() -> tuple[bool, list[dict]]:
    cases = []
    all_ok = True
    for fn, (exp_hash, exp_len) in FIXED_FILES.items():
        p = EEG_DIR / fn
        if not p.is_file():
            all_ok = False
            cases.append({"name": f"integrity.fixed.{fn}", "passed": False, "detail": "missing file"})
            continue
        raw = p.read_bytes()
        ok = (len(raw) == exp_len) and (sha256_bytes(raw) == exp_hash)
        if not ok:
            all_ok = False
        cases.append({
            "name": f"integrity.fixed.{fn}",
            "passed": ok,
            "detail": "ok" if ok else f"mismatch len={len(raw)} sha={sha256_bytes(raw)[:12]}",
        })

    for fn, (exp_hash, exp_len) in FIXED_PREFIXES.items():
        p = EEG_DIR / fn
        if not p.is_file():
            all_ok = False
            cases.append({"name": f"integrity.prefix.{fn}", "passed": False, "detail": "missing file"})
            continue
        raw = p.read_bytes()
        size_ok = len(raw) < MAX_MODULE_BYTES
        prefix_ok = (len(raw) >= exp_len) and (sha256_bytes(raw[:exp_len]) == exp_hash)
        ok = size_ok and prefix_ok
        if not ok:
            all_ok = False
        detail = "ok"
        if not size_ok:
            detail = f"exceeds 1 MiB: {len(raw)} bytes"
        elif not prefix_ok:
            detail = "fixed prefix above # BEGIN EXTENSION modified"
        cases.append({"name": f"integrity.prefix.{fn}", "passed": ok, "detail": detail})

    return all_ok, cases


def load_independent_reference(tmp_dir: pathlib.Path):
    """Build an isolated read-only import of the verified fixed portions of eeg."""
    pkg_dir = tmp_dir / "_ref_eeg"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    for fn in FIXED_FILES:
        shutil.copyfile(EEG_DIR / fn, pkg_dir / fn)
    for fn, (_, exp_len) in FIXED_PREFIXES.items():
        raw = (EEG_DIR / fn).read_bytes()[:exp_len]
        (pkg_dir / fn).write_bytes(raw + b"    pass\n")
    sys.path.insert(0, str(tmp_dir))
    import _ref_eeg.config as ref_config
    import _ref_eeg.spatial as ref_spatial
    import _ref_eeg.views as ref_views
    return ref_config, ref_spatial, ref_views


def reference_lead_field(ref_config, ref_spatial, coeff: np.ndarray, xyz: np.ndarray, poles: np.ndarray) -> np.ndarray:
    kernel = ref_spatial.PairwiseLegendreBias(ref_config.EEGModelConfig()).requires_grad_(False)
    kernel.coeff.copy_(torch.tensor(coeff, dtype=kernel.coeff.dtype))
    C = xyz.shape[0]
    joint = np.concatenate([xyz, poles], axis=0)[None, :, :]
    with torch.no_grad():
        resp = kernel(torch.tensor(joint, dtype=torch.float32))[0, :C, C:].cpu().numpy().astype(np.float64)
    mean = resp.mean(axis=0, keepdims=True)
    std = resp.std(axis=0, keepdims=True)
    assert np.all(std > 1e-3), f"Degenerate lead_field column std: {std}"
    return (resp - mean) / std


# --- Independent Synthetic Hidden Workload Generator (Strictly per CONTRACT.md) ---

def sample_scalp_coords(rng: np.random.Generator, C: int) -> np.ndarray:
    idx = np.arange(C, dtype=np.float64) + 0.5
    z = -0.25 + 1.23 * (1.0 - idx / C)
    r = np.sqrt(np.maximum(1.0 - z * z, 1e-6))
    phi = np.pi * (3.0 - np.sqrt(5.0)) * np.arange(C) + rng.uniform(0.0, 2.0 * np.pi)
    xyz = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1)
    xyz += rng.normal(0.0, 0.08, size=xyz.shape)
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    return xyz[rng.permutation(C)].astype(np.float64)


def sample_poles(rng: np.random.Generator, K: int) -> np.ndarray:
    idx = np.arange(K, dtype=np.float64) + 0.5
    z = -0.15 + 1.12 * (1.0 - idx / K)
    r = np.sqrt(np.maximum(1.0 - z * z, 1e-6))
    phi = np.pi * (3.0 - np.sqrt(5.0)) * np.arange(K) + rng.uniform(0.0, 2.0 * np.pi)
    poles = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1)
    poles += rng.normal(0.0, 0.12, size=poles.shape)
    poles /= np.linalg.norm(poles, axis=1, keepdims=True)
    return poles[rng.permutation(K)].astype(np.float64)


def make_ocular_maps(rng: np.random.Generator, xyz: np.ndarray) -> np.ndarray:
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    front = np.exp(1.8 * y)
    veog = front * (0.7 + 0.6 * z) + rng.normal(0.0, 0.05, size=len(xyz))
    heog = front * x + rng.normal(0.0, 0.05, size=len(xyz))
    oc = np.stack([veog, heog], axis=-1)
    oc = (oc - oc.mean(axis=0, keepdims=True)) / oc.std(axis=0, keepdims=True)
    return oc.astype(np.float64)


def make_tree_leads(rng: np.random.Generator, C: int, M: int, allowed_sites: np.ndarray, style: str = "alt_chain") -> np.ndarray:
    chosen = rng.choice(allowed_sites, size=M + 1, replace=False)
    M0 = M // 2
    if style == "alt_chain":
        even_edges = [(chosen[i], chosen[i + 1]) for i in range(0, M, 2)]
        odd_edges = [(chosen[i], chosen[i + 1]) for i in range(1, M, 2)]
        if len(even_edges) >= M0:
            bank0 = even_edges[:M0]
            bank1 = even_edges[M0:] + odd_edges
        else:
            bank0 = even_edges + odd_edges[: M0 - len(even_edges)]
            bank1 = odd_edges[M0 - len(even_edges) :]
        rng.shuffle(bank0)
        rng.shuffle(bank1)
        edges = bank0 + bank1
    elif style == "split_hub":
        hub = chosen[0]
        bank0, bank1 = [], []
        M1 = M - M0
        for i in range(1, M + 1):
            e = (hub, chosen[i]) if i <= max(4, M - 1) else (chosen[rng.integers(1, i)], chosen[i])
            if len(bank0) < M0 and (len(bank0) <= len(bank1) or len(bank1) >= M1):
                bank0.append(e)
            else:
                bank1.append(e)
        rng.shuffle(bank0)
        rng.shuffle(bank1)
        edges = bank0 + bank1
    else:
        edges = [(chosen[rng.integers(0, i)], chosen[i]) for i in range(1, M + 1)]
        rng.shuffle(edges)

    inc = np.zeros((M, C), dtype=np.float64)
    for m, (u, v) in enumerate(edges):
        if rng.random() < 0.5:
            inc[m, u] = 1.0
            inc[m, v] = -1.0
        else:
            inc[m, u] = -1.0
            inc[m, v] = 1.0
    return inc


# Site count, neural modes, leads, gap, RC retention, cable scale,
# ocular scale, lead noise, montage, excluded sites, slip scale, fault RMS.
REGIMES = {
    "mobile": (16, 5, 6, 5, .89, .9, .65, .16, "alt_chain", 2, .12, .94),
    "frontal": (18, 6, 6, 4, .94, .6, 1.35, .18, "split_hub", 3, .07, .98),
    "sparse": (20, 6, 5, 5, .92, .8, .75, .14, "random", 8, .09, 1.1),
    "traction": (14, 5, 6, 4, .85, 1.6, .85, .17, "random", 0, .16, 1.25),
}
PER_GROUP = 40
SEED = 471938
L, P = 10, 2
B = 200 * P // L


def stream(rng, name, ref_config, ref_spatial):
    C, K, M, g, alpha, scale, eyes, noise, style, excluded, slip, sd = REGIMES[name]
    N = K + 2
    xyz = sample_scalp_coords(rng, C)
    poles = sample_poles(rng, K)
    coeff = np.array([0., .32, .28, .24, .19, .16, .12, .08, .06]) * rng.uniform(.7, 1.3, 9)
    G = reference_lead_field(ref_config, ref_spatial, coeff, xyz, poles)
    freq = np.r_[rng.uniform(2, 31, K), rng.uniform(.6, 3, 2)]
    if name == "frontal":
        freq[:3] = rng.uniform(1.5, 6, 3)
    decay = np.r_[rng.uniform(.979, .997, K), rng.uniform(.982, .996, 2)]
    rot = decay * np.exp(1j * np.pi * freq / 100)
    innov = np.sqrt(1 - decay**2)
    z = rng.normal(size=N) + 1j * rng.normal(size=N)
    sites = rng.permutation(C)
    allowed = sites[excluded:]
    target = rng.uniform(size=(C, P)) < .5
    target[sites[:max(2, excluded)]] = True
    if name == "frontal":
        target[xyz[:, 1] > .4] = True
    coupling = rng.normal(size=(C, 2))
    gain = rng.normal(size=2)
    head = np.zeros(C)
    tilt = 0.
    fault, offset = C, 0
    for b in range(B):
        jolt = rng.random() < .19
        tilt = .86 * tilt + rng.normal() * slip * (1. if jolt else .24)
        c, s = np.cos(tilt), np.sin(tilt)
        cap = xyz @ np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
        live = reference_lead_field(ref_config, ref_spatial, coeff, cap, poles)
        ocular = make_ocular_maps(rng, cap)
        D = make_tree_leads(rng, C, M, allowed, style)
        used = np.flatnonzero(np.any(D, axis=0))
        amp = rng.uniform(.75, 1.25, N) * np.r_[np.full(K, K**-.5), eyes, eyes]
        sigma = noise * rng.uniform(.7, 1.3, M)
        p, r = (.82 if jolt else .47), rng.uniform(.65, .94)
        stay, lock, eta = (.12, .33, .6) if jolt else (.58, .86, .99)
        retain = b and (fault == C or fault in used) and rng.random() < stay
        if not retain:
            fault = int(rng.choice(used)) if rng.random() < p else C
        if not retain or rng.random() >= lock:
            offset = int(rng.integers(g + 1))
        if b:
            gain = eta * gain + np.sqrt(1 - eta**2) * rng.normal(size=2)
        acceleration = np.cumsum(rng.normal(size=(L, 2)), axis=0) / np.sqrt(L)
        drive = coupling[:, None] * acceleration * scale * (2. if jolt else 1.)
        X = np.empty((C, L))
        raw = np.empty((M, L))
        for i in range(L):
            if b or i:
                z = rot * z + innov * (rng.normal(size=N) + 1j * rng.normal(size=N))
            modes = amp * z.real
            X[:, i] = G @ modes[:K]
            v = live @ modes[:K] + ocular @ modes[K:] + drive[:, i] @ gain
            if fault < C:
                a = sd * rng.normal() if i == 0 else r * a + sd * np.sqrt(1-r*r) * rng.normal()
                v[fault] += a
            raw[:, i] = D @ (v - head) + sigma * rng.normal(size=M)
            head = alpha * head + (1-alpha) * v
        y = raw.copy()
        y[M//2:, :L-g] = raw[M//2:, offset:offset+L-g]
        y[M//2:, L-g:] = 0.
        packet = dict(xyz=xyz, poles=poles, coeff=coeff, ocular=ocular, cap=cap,
                      freq=freq, decay=decay, amp=amp[None], leads=D[None],
                      sigma=sigma[None], fault=np.array([p, sd, r]), gap=np.array([g]),
                      y=y[None], target=target, index=np.array([b]), drive=drive,
                      dynamics=np.array([alpha, eta, stay, lock]))
        # No views into the simulator. Only already acquired samples cross this boundary.
        yield {k: v.copy() for k, v in packet.items()}, (G, X, offset, fault)


def validate_outputs(G_cand, G_ref, wave, clock, contact, C, K, B, L, g) -> list[str]:
    errs = []
    T = B * L
    if not (isinstance(G_cand, np.ndarray) and G_cand.dtype == np.float64 and G_cand.shape == (C, K)):
        errs.append(f"lead_field bad type/shape: {type(G_cand)} {getattr(G_cand, 'dtype', None)} {getattr(G_cand, 'shape', None)}")
    elif not np.isfinite(G_cand).all():
        errs.append("lead_field non-finite")
    else:
        g_err = float(np.max(np.abs(G_cand - G_ref)))
        if g_err > 2e-5:
            errs.append(f"lead_field max abs err {g_err:.6g} > 2e-5")

    if not (isinstance(wave, np.ndarray) and wave.dtype in (np.float32, np.float64) and wave.ndim == 3):
        errs.append(f"wave bad type/ndim: {type(wave)} {getattr(wave, 'dtype', None)} {getattr(wave, 'shape', None)}")
    elif not (1 <= wave.shape[0] <= 32 and wave.shape[1:] == (C, T)):
        errs.append(f"wave bad shape: {wave.shape} expected [1..32, {C}, {T}]")
    elif not np.isfinite(wave).all():
        errs.append("wave non-finite")
    else:
        w64 = wave.astype(np.float64)
        wmin, wmax = float(w64.min()), float(w64.max())
        if wmin < -15.0 or wmax > 15.0:
            errs.append(f"wave out of [-15, 15]: [{wmin:.4g}, {wmax:.4g}]")
        max_mean = float(np.max(np.abs(w64.mean(axis=1))))
        if max_mean > 2e-5:
            errs.append(f"wave spatial mean {max_mean:.6g} > 2e-5")

    for name, arr, exp_shape in [("clock", clock, (B, g + 1)), ("contact", contact, (B, C + 1))]:
        if not (isinstance(arr, np.ndarray) and arr.dtype in (np.float32, np.float64) and arr.shape == exp_shape):
            errs.append(f"{name} bad type/shape: {type(arr)} {getattr(arr, 'dtype', None)} {getattr(arr, 'shape', None)} expected {exp_shape}")
        elif not np.isfinite(arr).all():
            errs.append(f"{name} non-finite")
        else:
            a64 = arr.astype(np.float64)
            amin, amax = float(a64.min()), float(a64.max())
            if amin < 0.0 or amax > 1.0 + 1e-6:
                errs.append(f"{name} entry out of [0, 1+1e-6]: [{amin:.6g}, {amax:.6g}]")
            sum_err = float(np.max(np.abs(a64.sum(axis=1) - 1.0)))
            if sum_err > 1e-6:
                errs.append(f"{name} row sum err {sum_err:.6g} > 1e-6")
    return errs


def evaluate_recording(ref_views, ref_teacher, record, truth, wave, clock, contact) -> dict:
    X = truth["X"]
    xyz = record["xyz"]
    target = record["target"]
    S = wave.shape[0]

    wave_mean = wave.astype(np.float64).mean(axis=0)
    volt = float(np.linalg.norm(wave_mean - X) / np.linalg.norm(X))

    c_idx_np, t_idx_np = np.nonzero(target)
    c_idx = torch.tensor(c_idx_np[None, :], dtype=torch.long)
    t_idx = torch.tensor(t_idx_np[None, :], dtype=torch.long)
    pad = torch.zeros((1, len(c_idx_np)), dtype=torch.bool)
    coords = torch.tensor(xyz[None, :, :], dtype=torch.float32)

    with torch.no_grad():
        z_clean, pat_clean = ref_views.encode_teacher_targets(
            ref_teacher, torch.tensor(X[None, :, :], dtype=torch.float32), coords, c_idx, t_idx, pad
        )
        z_clean_np = z_clean[0].numpy().astype(np.float64)
        pat_clean_t = pat_clean[0]

        v_clean = ref_views.compute_logspec_view(pat_clean_t, fs=200)
        u_clean = v_clean / v_clean.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        sim_c = (u_clean @ u_clean.T) / 0.1
        sim_c.fill_diagonal_(float("-inf"))
        q = torch.softmax(sim_c, dim=-1).numpy().astype(np.float64)

        win = torch.hann_window(200, periodic=True, dtype=torch.float32)
        pc = (pat_clean_t - pat_clean_t.mean(dim=-1, keepdim=True)) * win[None, :]
        fc = torch.fft.rfft(pc, dim=-1)
        logp_clean = torch.log((fc.real ** 2 + fc.imag ** 2).clamp_min(1e-6))[:, 1:46].numpy().astype(np.float64)

        z_acc = np.zeros_like(z_clean_np)
        p_rel_acc = np.zeros_like(q)
        logp_members = np.zeros((S, len(c_idx_np), 45), dtype=np.float64)

        for s in range(S):
            xs = torch.tensor(wave[s : s + 1, :, :], dtype=torch.float32)
            zs, pats = ref_views.encode_teacher_targets(ref_teacher, xs, coords, c_idx, t_idx, pad)
            z_acc += zs[0].numpy().astype(np.float64)
            ps_t = pats[0]
            vs = ref_views.compute_logspec_view(ps_t, fs=200)
            us = vs / vs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            sims = (us @ us.T) / 0.1
            sims.fill_diagonal_(float("-inf"))
            p_rel_acc += torch.softmax(sims, dim=-1).numpy().astype(np.float64)

            p_win = (ps_t - ps_t.mean(dim=-1, keepdim=True)) * win[None, :]
            fs_fft = torch.fft.rfft(p_win, dim=-1)
            logp_members[s] = torch.log((fs_fft.real ** 2 + fs_fft.imag ** 2).clamp_min(1e-6))[:, 1:46].numpy().astype(np.float64)

    z_mean = z_acc / S
    latent = float(np.mean(np.abs(z_mean - z_clean_np)))

    p_rel = p_rel_acc / S
    mask_q = q > 0.0
    kl_terms = np.zeros_like(q)
    kl_terms[mask_q] = q[mask_q] * np.log(q[mask_q] / np.maximum(p_rel[mask_q], 1e-30))
    relation = float(np.mean(np.sum(kl_terms, axis=1)))

    t1_crps = np.mean(np.abs(logp_members - logp_clean[None, :, :]), axis=0)
    u_sorted = np.sort(logp_members, axis=0)
    weights = (2 * np.arange(S) - S + 1)[:, None, None]
    pair_mean = 2.0 * np.sum(weights * u_sorted, axis=0) / (S * S)
    power = float(np.mean(t1_crps - 0.5 * pair_mean))

    clk = clock.astype(np.float64)
    cnt = contact.astype(np.float64)
    B = clk.shape[0]
    tc = truth["clock"]
    tk = truth["contact"]
    clk_oh = np.zeros_like(clk)
    clk_oh[np.arange(B), tc] = 1.0
    cnt_oh = np.zeros_like(cnt)
    cnt_oh[np.arange(B), tk] = 1.0
    clk_brier = float(np.mean(np.sum((clk - clk_oh) ** 2, axis=1)))
    cnt_brier = float(np.mean(np.sum((cnt - cnt_oh) ** 2, axis=1)))

    return dict(
        voltage=volt,
        latent=latent,
        relation=relation,
        power=power,
        clock_brier=clk_brier,
        contact_brier=cnt_brier,
    )


def write_results(cases: list[dict], families: dict, extra: dict | None = None):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = len(cases) - n_pass
    all_pass = (len(cases) > 0) and (n_fail == 0)
    payload = {
        "counts": {"total": len(cases), "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
    }
    if extra:
        payload["summary"] = extra
    (LOGS_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (LOGS_DIR / "reward.txt").write_text("1.0\n" if all_pass else "0.0\n")


def acquire(net, config, spatial, ref_config, ref_spatial, name, seed):
    frames, offsets, faults, clean, labels, events = [], [], [], [], [], []
    rng = np.random.default_rng(seed)
    for packet, truth in stream(rng, name, ref_config, ref_spatial):
        G, X, d, e = truth
        before = record_digest(packet)
        kernel = spatial.PairwiseLegendreBias(config.EEGModelConfig()).requires_grad_(False)
        kernel.coeff.copy_(torch.tensor(packet["coeff"]))
        field = kernel.lead_field(packet["xyz"], packet["poles"])
        snap = field.copy()
        out = net.recover(packet, field)
        if not isinstance(out, tuple) or len(out) != 3:
            raise ValueError("expected triple")
        wave, clock, contact = out
        errors = validate_outputs(field, G, wave, clock, contact, *G.shape, 1, L, packet["gap"][0])
        if before != record_digest(packet) or not np.array_equal(snap, field):
            errors.append("input changed")
        if errors:
            raise ValueError(str(errors))
        frames.append(wave.copy())
        offsets.append(clock.copy())
        faults.append(contact.copy())
        clean.append(X)
        labels.append(d)
        events.append(e)
    hidden = dict(X=np.concatenate(clean, 1), clock=np.array(labels), contact=np.array(events))
    return packet, hidden, (np.concatenate(frames, 2), np.vstack(offsets), np.vstack(faults))


def aggregate(rows):
    return [float(np.mean([r[key] for r in rows])) for key in METRICS[:4]] + [
        float(np.sqrt(np.mean([r[key+"_brier"] for r in rows]))) for key in METRICS[4:]]


def main():
    t_start = time.perf_counter()
    cases: list[dict] = []
    families: dict = {}

    # 1. Fixed-byte integrity check BEFORE importing /workspace/eeg
    integ_ok, integ_cases = check_fixed_integrity()
    cases.extend(integ_cases)
    if not integ_ok:
        families["integrity_and_anti_bypass"] = {
            "passed": False,
            "pass": sum(1 for c in integ_cases if c["passed"]),
            "total": len(integ_cases),
        }
        write_results(cases, families, {"error": "fixed module integrity failed", "elapsed_sec": time.perf_counter() - t_start})
        return

    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="eeg_ref_"))
    try:
        ref_config, ref_spatial, ref_views = load_independent_reference(tmp_dir)
        ref_teacher = ref_views.instrument()

        # Import candidate package from /workspace
        sys.path.insert(0, str(WORKSPACE))
        try:
            import eeg.config as cand_config
            import eeg.spatial as cand_spatial
            import eeg.views as cand_views
            cand_net = cand_views.instrument()
            probe_digest_before = module_state_digest(cand_net)
            cases.append({"name": "integrity.candidate_import", "passed": True, "detail": "ok"})
        except Exception as exc:
            cases.append({"name": "integrity.candidate_import", "passed": False, "detail": f"{type(exc).__name__}: {exc}"})
            families["integrity_and_anti_bypass"] = {"passed": False, "pass": sum(1 for c in cases if c["passed"]), "total": len(cases)}
            write_results(cases, families, {"error": "candidate import failed", "elapsed_sec": time.perf_counter() - t_start})
            return

        # 2. Adversarial degree-8 Legendre kernel calibration sensitivity check (anti-bypass on lead_field)
        try:
            rng_adv = np.random.default_rng(777001)
            xyz_adv = sample_scalp_coords(rng_adv, 14)
            poles_adv = sample_poles(rng_adv, 5)
            coeff_p8 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            G_ref_p8 = reference_lead_field(ref_config, ref_spatial, coeff_p8, xyz_adv, poles_adv)
            k_adv = cand_spatial.PairwiseLegendreBias(cand_config.EEGModelConfig()).requires_grad_(False)
            k_adv.coeff.copy_(torch.tensor(coeff_p8, dtype=k_adv.coeff.dtype))
            G_cand_p8 = k_adv.lead_field(xyz_adv, poles_adv)
            ok_p8 = (
                isinstance(G_cand_p8, np.ndarray)
                and G_cand_p8.dtype == np.float64
                and G_cand_p8.shape == (14, 5)
                and np.isfinite(G_cand_p8).all()
                and float(np.max(np.abs(G_cand_p8 - G_ref_p8))) <= 2e-5
            )
            detail_p8 = "ok" if ok_p8 else f"pure-P8 lead_field mismatch max_err={float(np.max(np.abs(G_cand_p8 - G_ref_p8))) if isinstance(G_cand_p8, np.ndarray) and G_cand_p8.shape == (14, 5) else 'bad_shape'}"
            cases.append({"name": "anti_bypass.lead_field_degree8", "passed": ok_p8, "detail": detail_p8})
        except NotImplementedError:
            cases.append({"name": "anti_bypass.lead_field_degree8", "passed": False, "detail": "NotImplementedError"})
            families["integrity_and_anti_bypass"] = {"passed": False, "pass": sum(1 for c in cases if c["passed"]), "total": len(cases)}
            write_results(cases, families, {"error": "lead_field not implemented", "elapsed_sec": time.perf_counter() - t_start})
            return
        except Exception as exc:
            cases.append({"name": "anti_bypass.lead_field_degree8", "passed": False, "detail": f"{type(exc).__name__}: {exc}"})

        def check(group, metric, passed, **details):
            cases.append(dict(name=group+"."+metric, passed=bool(passed), **details))

        def grade(group, rows):
            values = aggregate(rows)
            print(group, [round(v, 6) for v in values], flush=True)
            for key, value, limit in zip(METRICS, values, LIMITS[group]):
                check(group, key, value <= limit, value=round(value, 7), ceiling=limit,
                      headroom_pct=round(100*(1-value/limit), 3))

        all_rows = []
        for i, name in enumerate(REGIMES):
            rows = []
            for k in range(PER_GROUP):
                args = (cand_net, cand_config, cand_spatial, ref_config, ref_spatial,
                        name, SEED + 10000*i + k)
                packet, hidden, outputs = acquire(*args)
                if k == 0:
                    repeat = acquire(*args)[2]
                    check("contract", name+"_replay", all(
                        a.shape == b.shape and np.allclose(a, b, atol=tol, rtol=0)
                        for a, b, tol in zip(outputs, repeat, (1e-5, 1e-6, 1e-6))))
                rows.append(evaluate_recording(ref_views, ref_teacher, packet, hidden, *outputs))
            grade(name, rows)
            all_rows.extend(rows)
        grade("pooled", all_rows)
        check("contract", "probe", module_state_digest(cand_net) == probe_digest_before)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        check("resource", "memory", rss <= MAX_RSS_KIB)
        for group in sorted({c["name"].split(".")[0] for c in cases}):
            subset = [c["passed"] for c in cases if c["name"].startswith(group+".")]
            families[group] = {"passed": all(subset), "pass": sum(subset), "total": len(subset)}
        write_results(cases, families, dict(elapsed_sec=round(time.perf_counter()-t_start, 2),
                      peak_rss_mib=round(rss/1024, 2), recordings_evaluated=len(all_rows),
                      pooled_scores=dict(zip(METRICS, aggregate(all_rows)))))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        err_payload = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"verifier_fatal": {"passed": False, "pass": 0, "total": 1}},
            "cases": [{"name": "verifier.unhandled", "passed": False, "detail": f"{type(exc).__name__}: {exc}"}],
            "traceback": traceback.format_exc(),
        }
        (LOGS_DIR / "results.json").write_text(json.dumps(err_payload, indent=2) + "\n")
        (LOGS_DIR / "reward.txt").write_text("0.0\n")
