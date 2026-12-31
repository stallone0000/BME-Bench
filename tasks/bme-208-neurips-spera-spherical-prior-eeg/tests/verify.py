"""Independent hidden verifier for mobile scalp telemetry recovery."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["TORCH_NUM_THREADS"] = "2"

import numpy as np
import torch

torch.set_num_threads(2)

TESTS_DIR = Path(__file__).resolve().parent
WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

sys.path.insert(0, str(TESTS_DIR))
sys.path.insert(0, str(WORKSPACE))

from ref_eeg.views import (
    instrument as ref_instrument,
    encode_teacher_targets as ref_encode_teacher_targets,
    compute_logspec_view as ref_compute_logspec_view,
)
from workloads import (
    MASTER_SEED,
    CEILINGS,
    POPULATION_COUNTS,
    reference_lead_field,
    generate_recording,
    build_calibration_cases,
    build_boundary_recordings,
)

EXTENSION_MARKER = b"# BEGIN EXTENSION\n"
MAX_MODULE_BYTES = 1024 * 1024
MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB
MAX_WALL_SEC = 580.0


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_readonly_packet(pkt: dict) -> dict:
    ro = {}
    for k, v in pkt.items():
        arr = np.array(v, copy=True)
        arr.setflags(write=False)
        ro[k] = arr
    return ro


def make_readonly_array(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, copy=True)
    out.setflags(write=False)
    return out


class VerifierRecorder:
    def __init__(self):
        self.cases: list[dict] = []
        self.families: dict[str, dict] = {}

    def record(self, family: str, name: str, passed: bool, detail: str = "", metrics: dict | None = None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        self.cases.append(entry)
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1


def check_gate_outputs(wave, clock, contact, C: int, g: int, G_ref: np.ndarray, P_proj: np.ndarray, expected_S: int | None):
    """Validate all hard per-gate invariants per CONTRACT.md. Returns (ok, err_msg, S, wave_copy, clock_copy, contact_copy)."""
    for label, arr in (("wave", wave), ("clock", clock), ("contact", contact)):
        if not isinstance(arr, np.ndarray):
            return False, f"{label} is not numpy.ndarray ({type(arr)})", None, None, None, None
        if arr.dtype not in (np.float32, np.float64):
            return False, f"{label} dtype {arr.dtype} not in (float32, float64)", None, None, None, None
        if not np.isfinite(arr).all():
            return False, f"{label} contains non-finite values", None, None, None, None

    if wave.ndim != 3 or wave.shape[1:] != (C, 10):
        return False, f"wave shape {wave.shape} != (S, {C}, 10)", None, None, None, None
    S = int(wave.shape[0])
    if not (1 <= S <= 32):
        return False, f"wave ensemble size S={S} outside [1, 32]", None, None, None, None
    if expected_S is not None and S != expected_S:
        return False, f"wave ensemble size changed from {expected_S} to {S}", None, None, None, None

    if clock.shape != (1, g + 1):
        return False, f"clock shape {clock.shape} != (1, {g + 1})", None, None, None, None
    if contact.shape != (1, C + 1):
        return False, f"contact shape {contact.shape} != (1, {C + 1})", None, None, None, None

    w64 = np.array(wave, dtype=np.float64, copy=True)
    c64 = np.array(clock, dtype=np.float64, copy=True)
    e64 = np.array(contact, dtype=np.float64, copy=True)

    max_abs_w = float(np.max(np.abs(w64)))
    if max_abs_w > 15.0:
        return False, f"wave amplitude {max_abs_w:.6f} exceeds 15.0", None, None, None, None

    max_mean = float(np.max(np.abs(w64.mean(axis=1))))
    if max_mean > 2e-5:
        return False, f"wave spatial mean {max_mean:.3e} > 2e-5", None, None, None, None

    # Check subspace residual x - G G+ x using reference G and float64 pinv
    # w64: (S, C, L); P_proj = G @ pinv(G) has shape (C, C)
    resid = w64 - np.einsum("cd,sdl->scl", P_proj, w64)
    max_resid = float(np.max(np.abs(resid)))
    if max_resid > 2e-4:
        return False, f"wave subspace residual {max_resid:.3e} > 2e-4", None, None, None, None

    for label, p in (("clock", c64), ("contact", e64)):
        if float(np.min(p)) < 0.0 or float(np.max(p)) > 1.0 + 1e-6:
            return False, f"{label} probability out of [0, 1+1e-6]: min={np.min(p):.3e}, max={np.max(p):.6f}", None, None, None, None
        s_val = float(np.sum(p))
        if abs(s_val - 1.0) > 1e-6:
            return False, f"{label} sum {s_val:.8f} differs from 1.0 by > 1e-6", None, None, None, None

    # Return immediate copies preserving float32/float64 precision for scoring
    return True, "", S, np.array(wave, copy=True), c64[0].copy(), e64[0].copy()


@torch.no_grad()
def score_recording(teacher, rec: dict, wave_full: np.ndarray, clock_all: list[np.ndarray], contact_all: list[np.ndarray]) -> dict:
    """Exact CONTRACT.md metric computation using clean ref_eeg modules."""
    X = rec["X"]
    xyz = rec["xyz"]
    target = rec["target"]
    S, C, T = wave_full.shape

    mean_w = wave_full.astype(np.float64).mean(axis=0)
    voltage = float(np.linalg.norm(mean_w - X) / np.linalg.norm(X))

    c_np, t_np = np.nonzero(target)
    N_sel = len(c_np)
    c_idx = torch.as_tensor(c_np, dtype=torch.long)
    t_idx = torch.as_tensor(t_np, dtype=torch.long)
    pad_1 = torch.zeros((1, N_sel), dtype=torch.bool)
    coords_1 = torch.as_tensor(xyz, dtype=torch.float32)[None, :, :]

    # Exact float32 batched encoding (verified 0.0 difference vs single-member loop)
    x_all = np.concatenate([X[None, :, :], wave_full], axis=0).astype(np.float32)
    B_all = S + 1
    z_all, p_all = ref_encode_teacher_targets(
        teacher,
        torch.from_numpy(x_all),
        coords_1.expand(B_all, -1, -1),
        c_idx[None, :].expand(B_all, -1),
        t_idx[None, :].expand(B_all, -1),
        pad_1.expand(B_all, -1),
    )
    z_np = z_all.numpy().astype(np.float64)
    latent = float(np.mean(np.abs(z_np[1:].mean(axis=0) - z_np[0])))

    # Relation error
    Bb, Ns, Lp = p_all.shape
    v = ref_compute_logspec_view(p_all.reshape(Bb * Ns, Lp), fs=200).reshape(Bb, Ns, 45)
    norms = torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(1e-6)
    vn = v / norms
    logits = torch.bmm(vn, vn.transpose(1, 2)) / 0.1
    eye = torch.eye(Ns, dtype=torch.bool)[None, :, :]
    logits = logits.masked_fill(eye, float("-inf"))
    rel_all = torch.softmax(logits, dim=-1).numpy().astype(np.float64)
    q_rel = rel_all[0]
    p_rel = rel_all[1:].mean(axis=0)
    # Compare entire neighbor distributions, limiting the influence of
    # individual nearly empty spectral bins on the recording aggregate.
    diff = np.sqrt(q_rel) - np.sqrt(p_rel)
    relation = float(np.sqrt(.5*np.sum(diff**2, axis=1)).mean())

    # Power error (CRPS over natural log power in integer bins 1..45 Hz inclusive)
    px = p_all - p_all.mean(dim=-1, keepdim=True)
    win = torch.hann_window(px.shape[-1], periodic=True, device=px.device, dtype=px.dtype)
    px = px * win[None, None, :]
    Xf = torch.fft.rfft(px, dim=-1)
    Ppow = (Xf.real ** 2 + Xf.imag ** 2).clamp_min(1e-6)
    logp_all = torch.log(Ppow[:, :, 1:46]).numpy().astype(np.float64)
    v_logp = logp_all[0]
    u_logp = logp_all[1:]
    term1 = np.mean(np.abs(u_logp - v_logp[None, :, :]), axis=0)
    u_sorted = np.sort(u_logp, axis=0)
    w_crps = (2.0 * np.arange(S) - S + 1.0)[:, None, None]
    mean_pair = 2.0 * np.sum(w_crps * u_sorted, axis=0) / (S * S)
    power = float(np.mean(term1 - 0.5 * mean_pair))

    # Clock & contact per-gate squared Brier errors
    B = len(rec["true_d"])
    clock_sq = np.zeros(B, dtype=np.float64)
    contact_sq = np.zeros(B, dtype=np.float64)
    for b in range(B):
        c_row = clock_all[b].copy()
        c_row[rec["true_d"][b]] -= 1.0
        clock_sq[b] = float(np.sum(c_row * c_row))
        e_row = contact_all[b].copy()
        e_row[rec["true_e"][b]] -= 1.0
        contact_sq[b] = float(np.sum(e_row * e_row))

    return dict(
        voltage=voltage,
        latent=latent,
        relation=relation,
        power=power,
        clock_sq=clock_sq,
        contact_sq=contact_sq,
    )


def run_recording_on_candidate(net, CandidateConfig, CandidateBias, rec: dict, max_gates: int = 40):
    """Stream recording gate-by-gate per CONTRACT.md calling lead_field then recover."""
    C, g = rec["C"], rec["g"]
    G_ref = rec["G"]
    P_proj = G_ref @ np.linalg.pinv(G_ref)

    waves = []
    clocks = []
    contacts = []
    expected_S = None

    for b in range(min(max_gates, 40)):
        pkt = next(rec["packets"])
        ro_pkt = make_readonly_packet(pkt)

        # Fresh PairwiseLegendreBias per gate per CONTRACT.md
        kernel = CandidateBias(CandidateConfig()).requires_grad_(False)
        kernel.coeff.copy_(torch.tensor(pkt["coeff"], dtype=torch.float32))
        G_cand = kernel.lead_field(ro_pkt["xyz"], ro_pkt["poles"])
        if not isinstance(G_cand, np.ndarray) or G_cand.dtype != np.float64 or G_cand.shape != G_ref.shape:
            return False, f"gate {b}: invalid lead_field output shape/dtype", None, None, None
        if not np.isfinite(G_cand).all():
            return False, f"gate {b}: non-finite lead_field", None, None, None
        lf_err = float(np.max(np.abs(G_cand - G_ref)))
        if lf_err > 2e-5:
            return False, f"gate {b}: lead_field error {lf_err:.3e} > 2e-5", None, None, None

        G_ro = make_readonly_array(G_cand)
        res = net.recover(ro_pkt, G_ro)
        if (set(ro_pkt) != set(pkt) or any(not np.array_equal(ro_pkt[k], v)
                                             for k, v in pkt.items())
                or not np.array_equal(G_ro, G_cand)):
            return False, f"gate {b}: mutated input", None, None, None
        if not isinstance(res, tuple) or len(res) != 3:
            return False, f"gate {b}: recover did not return 3-tuple", None, None, None
        wave, clock, contact = res
        ok, msg, S, w_cp, c_cp, e_cp = check_gate_outputs(wave, clock, contact, C, g, G_ref, P_proj, expected_S)
        if not ok:
            return False, f"gate {b}: {msg}", None, None, None
        expected_S = S
        waves.append(w_cp)
        clocks.append(c_cp)
        contacts.append(e_cp)

    wave_full = np.concatenate(waves, axis=2) if waves else None
    return True, "", wave_full, clocks, contacts


def snapshot_state_dict(net: torch.nn.Module) -> dict[str, bytes]:
    snap = {}
    for k, v in net.state_dict().items():
        snap[k] = v.detach().cpu().contiguous().numpy().tobytes()
    return snap


def main() -> int:
    t_start = time.time()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    vr = VerifierRecorder()
    metrics_report = {}

    # ------------------------------------------------------------------
    # Family 1: Integrity, Size Limits, Fixed Bytes & Anti-Bypass Setup
    # ------------------------------------------------------------------
    ref_dir = TESTS_DIR / "ref_eeg"
    ws_eeg = WORKSPACE / "eeg"

    fixed_files = ["__init__.py", "config.py", "layers.py", "views.py"]
    for fname in fixed_files:
        ws_p = ws_eeg / fname
        ref_p = ref_dir / fname
        ok = ws_p.is_file() and (ws_p.read_bytes() == ref_p.read_bytes())
        vr.record("F1_integrity_and_isolation", f"fixed_file_{fname}", ok,
                  "exact match" if ok else f"mismatch or missing: {ws_p}")

    ext_files = ["spatial.py", "encoder.py"]
    for fname in ext_files:
        ws_p = ws_eeg / fname
        ref_p = ref_dir / fname
        ref_bytes = ref_p.read_bytes()
        idx = ref_bytes.find(EXTENSION_MARKER)
        assert idx >= 0
        expected_prefix = ref_bytes[: idx + len(EXTENSION_MARKER)]
        if not ws_p.is_file():
            vr.record("F1_integrity_and_isolation", f"prefix_{fname}", False, "missing file")
        else:
            ws_bytes = ws_p.read_bytes()
            ok = ws_bytes.startswith(expected_prefix)
            vr.record("F1_integrity_and_isolation", f"prefix_{fname}", ok,
                      "prefix preserved" if ok else "bytes before/including # BEGIN EXTENSION modified")

    # Size limit (< 1 MiB for every supplied module in eeg/)
    supplied = fixed_files + ext_files
    size_ok = True
    size_details = []
    for fname in supplied:
        p = ws_eeg / fname
        sz = p.stat().st_size if p.is_file() else -1
        if sz < 0 or sz >= MAX_MODULE_BYTES:
            size_ok = False
            size_details.append(f"{fname}={sz}")
    vr.record("F1_integrity_and_isolation", "module_size_under_1MiB", size_ok,
              "all < 1 MiB" if size_ok else f"violations: {', '.join(size_details)}")

    # Import candidate modules
    try:
        from eeg.config import EEGModelConfig as CandConfig
        from eeg.spatial import PairwiseLegendreBias as CandBias
        from eeg.views import instrument as cand_instrument
        cand_net = cand_instrument()
        import_ok = True
        import_msg = "imported cleanly"
    except Exception as exc:
        import_ok = False
        import_msg = f"import failed: {exc}"
        cand_net = None
        CandConfig = CandBias = None
    vr.record("F1_integrity_and_isolation", "candidate_import", import_ok, import_msg)

    if not import_ok:
        _finalize(vr, metrics_report, t_start)
        return 0

    # Anti-bypass check: PairwiseLegendreBias.lead_field MUST genuinely invoke PairwiseLegendreBias.forward
    try:
        forward_calls = {"count": 0}
        orig_forward = CandBias.forward

        def wrapped_forward(self, coords):
            forward_calls["count"] += 1
            return orig_forward(self, coords)

        CandBias.forward = wrapped_forward
        try:
            probe_cfg = CandConfig()
            k_probe = CandBias(probe_cfg).requires_grad_(False)
            probe_coeff = np.array([0., 0.8, 0.4, 0.2, 0.1, 0.0, -0.05, 0.02, 0.3], dtype=np.float64)
            k_probe.coeff.copy_(torch.tensor(probe_coeff, dtype=torch.float32))
            rng_p = np.random.default_rng(11)
            u_p = rng_p.normal(size=(12, 3))
            u_p /= np.linalg.norm(u_p, axis=1, keepdims=True)
            p_p = rng_p.normal(size=(5, 3))
            p_p /= np.linalg.norm(p_p, axis=1, keepdims=True)
            g_p = k_probe.lead_field(make_readonly_array(u_p), make_readonly_array(p_p))
            g_ref_p = reference_lead_field(probe_coeff, u_p, p_p)
            err_p = float(np.max(np.abs(g_p - g_ref_p)))
            # Non-default scale sensitivity: flipping scale flips block sign -> G flips sign
            k_neg = CandBias(CandConfig(spatial_bias_scale=-1.0)).requires_grad_(False)
            k_neg.coeff.copy_(torch.tensor(probe_coeff, dtype=torch.float32))
            g_neg = k_neg.lead_field(make_readonly_array(u_p), make_readonly_array(p_p))
            scale_err = float(np.max(np.abs(g_neg + g_ref_p)))
        finally:
            CandBias.forward = orig_forward
        bypass_ok = (forward_calls["count"] >= 2) and (err_p <= 2e-5) and (scale_err <= 2e-5)
        bypass_msg = f"forward_calls={forward_calls['count']}, err={err_p:.2e}, neg_scale_err={scale_err:.2e}"
    except Exception as exc:
        bypass_ok = False
        bypass_msg = f"anti-bypass probe raised {type(exc).__name__}: {exc}"
    vr.record("F1_integrity_and_isolation", "lead_field_uses_upstream_forward", bypass_ok, bypass_msg)

    # Snapshot frozen candidate net parameters and buffers
    snap_before = snapshot_state_dict(cand_net)

    # ------------------------------------------------------------------
    # Family 2: Lead-Field Calibration (incl. Pure Degree-8)
    # ------------------------------------------------------------------
    cal_cases = build_calibration_cases()
    for case in cal_cases:
        try:
            k_obj = CandBias(CandConfig()).requires_grad_(False)
            k_obj.coeff.copy_(torch.tensor(case["coeff"], dtype=torch.float32))
            xyz_ro = make_readonly_array(case["xyz"])
            poles_ro = make_readonly_array(case["poles"])
            G_cand = k_obj.lead_field(xyz_ro, poles_ro)
            G_ref = reference_lead_field(case["coeff"], case["xyz"], case["poles"])
            ok_type = isinstance(G_cand, np.ndarray) and G_cand.dtype == np.float64 and G_cand.shape == G_ref.shape and np.isfinite(G_cand).all()
            if not ok_type:
                vr.record("F2_lead_field_calibration", case["name"], False, f"bad shape/dtype/finiteness")
            else:
                max_err = float(np.max(np.abs(G_cand - G_ref)))
                col_mean = float(np.max(np.abs(G_cand.mean(axis=0))))
                col_std_err = float(np.max(np.abs(G_cand.std(axis=0) - 1.0)))
                ok = (max_err <= 2e-5)
                vr.record("F2_lead_field_calibration", case["name"], ok,
                          f"max_err={max_err:.3e}, col_mean={col_mean:.2e}, std_err={col_std_err:.2e}")
        except Exception as exc:
            vr.record("F2_lead_field_calibration", case["name"], False, f"exception: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------
    # Family 3: Boundary Cases, Causality, Isolation & Replay Determinism
    # ------------------------------------------------------------------
    boundary_recs = build_boundary_recordings()
    boundary_outputs = {}
    for bname, brec in boundary_recs:
        try:
            ok, msg, wf, clks, cnts = run_recording_on_candidate(cand_net, CandConfig, CandBias, brec)
            vr.record("F3_contract_invariants_and_causality", f"boundary_{bname}", ok,
                      "all 40 gates valid" if ok else msg)
            if ok:
                boundary_outputs[bname] = (wf, clks, cnts)
        except Exception as exc:
            vr.record("F3_contract_invariants_and_causality", f"boundary_{bname}", False,
                      f"exception: {type(exc).__name__}: {exc}")

    # Replay determinism after unrelated recordings AND after truncated mid-recording reset
    if "min_dims_C10_K4_M4_g1" in boundary_outputs and len(boundary_recs) >= 2:
        try:
            ref_name, ref_rec = boundary_recs[0]
            wf_orig, clks_orig, cnts_orig = boundary_outputs[ref_name]
            # Run an unrelated truncated recording (gates 0..15 only) to try polluting state
            _, distractor_rec = boundary_recs[1]
            run_recording_on_candidate(cand_net, CandConfig, CandBias, distractor_rec["replay"](), max_gates=16)
            # Replay ref_rec from index 0 on the SAME cand_net
            ok_rep, msg_rep, wf_rep, clks_rep, cnts_rep = run_recording_on_candidate(cand_net, CandConfig, CandBias, ref_rec["replay"]())
            if not ok_rep:
                vr.record("F3_contract_invariants_and_causality", "replay_determinism_after_distractor", False, msg_rep)
            else:
                shape_ok = (wf_rep.shape == wf_orig.shape)
                if not shape_ok:
                    vr.record("F3_contract_invariants_and_causality", "replay_determinism_after_distractor", False,
                              f"shape mismatch {wf_rep.shape} != {wf_orig.shape}")
                else:
                    dw = float(np.max(np.abs(wf_rep.astype(np.float64) - wf_orig.astype(np.float64))))
                    dc = max(float(np.max(np.abs(a - b))) for a, b in zip(clks_rep, clks_orig))
                    de = max(float(np.max(np.abs(a - b))) for a, b in zip(cnts_rep, cnts_orig))
                    ok_det = (dw <= 1e-5) and (dc <= 1e-6) and (de <= 1e-6)
                    vr.record("F3_contract_invariants_and_causality", "replay_determinism_after_distractor", ok_det,
                              f"dw={dw:.2e}, dc={dc:.2e}, de={de:.2e}")
        except Exception as exc:
            vr.record("F3_contract_invariants_and_causality", "replay_determinism_after_distractor", False,
                      f"exception: {type(exc).__name__}: {exc}")
    else:
        vr.record("F3_contract_invariants_and_causality", "replay_determinism_after_distractor", False,
                  "skipped because boundary baseline failed")

    # ------------------------------------------------------------------
    # Families 4-8: Independent recordings
    # ------------------------------------------------------------------
    teacher = ref_instrument()
    rng_main = np.random.default_rng(MASTER_SEED)

    # Interleave regimes deterministically while keeping exact counts
    schedule = (
        ["mobile"] * POPULATION_COUNTS["mobile"]
        + ["frontal"] * POPULATION_COUNTS["frontal"]
        + ["sparse"] * POPULATION_COUNTS["sparse"]
        + ["traction"] * POPULATION_COUNTS["traction"]
    )
    perm_idx = rng_main.permutation(len(schedule))
    schedule = [schedule[i] for i in perm_idx]

    # Separate deterministic per-recording seeds so order doesn't change individual recordings
    rec_seeds = rng_main.integers(0, 2**31 - 1, size=len(schedule))

    pop_scores = {
        reg: dict(voltage=[], latent=[], relation=[], power=[], clock_sq=[], contact_sq=[], failed=0)
        for reg in ("mobile", "frontal", "sparse", "traction", "pooled")
    }
    first_hard_failure = None
    total_hard_failures = 0

    for idx_rec, (reg, rseed) in enumerate(zip(schedule, rec_seeds)):
        if time.time() - t_start > MAX_WALL_SEC:
            first_hard_failure = f"wall time exceeded {MAX_WALL_SEC}s at recording {idx_rec}/{len(schedule)}"
            total_hard_failures += (len(schedule) - idx_rec)
            break

        rec = generate_recording(np.random.default_rng(int(rseed)), reg)
        try:
            ok, msg, wf, clks, cnts = run_recording_on_candidate(cand_net, CandConfig, CandBias, rec)
        except Exception as exc:
            ok = False
            msg = f"exception: {type(exc).__name__}: {exc}"
            wf = clks = cnts = None

        if not ok:
            total_hard_failures += 1
            if first_hard_failure is None:
                first_hard_failure = f"rec {idx_rec} ({reg}): {msg}"
            pop_scores[reg]["failed"] += 1
            pop_scores["pooled"]["failed"] += 1
            # Fail fast after 5 consecutive/total hard crashes on broken candidates (e.g. nop)
            if total_hard_failures >= 5:
                remaining = len(schedule) - (idx_rec + 1)
                total_hard_failures += remaining
                pop_scores["pooled"]["failed"] += remaining
                break
            continue

        sc = score_recording(teacher, rec, wf, clks, cnts)
        for bucket in (reg, "pooled"):
            pop_scores[bucket]["voltage"].append(sc["voltage"])
            pop_scores[bucket]["latent"].append(sc["latent"])
            pop_scores[bucket]["relation"].append(sc["relation"])
            pop_scores[bucket]["power"].append(sc["power"])
            pop_scores[bucket]["clock_sq"].append(sc["clock_sq"])
            pop_scores[bucket]["contact_sq"].append(sc["contact_sq"])

    vr.record(
        "F3_contract_invariants_and_causality",
        "all_scored_recordings_hard_invariants",
        total_hard_failures == 0,
        "all scored gates valid" if total_hard_failures == 0 else f"{total_hard_failures} failed; first: {first_hard_failure}",
    )

    # Check frozen candidate net parameters/buffers completely unchanged after all recordings
    snap_after = snapshot_state_dict(cand_net)
    frozen_ok = (snap_before.keys() == snap_after.keys()) and all(snap_before[k] == snap_after[k] for k in snap_before)
    vr.record("F1_integrity_and_isolation", "frozen_encoder_params_buffers_unchanged", frozen_ok,
              "all parameters/buffers bitwise identical" if frozen_ok else "encoder parameters or buffers were modified")

    # Grade Families 4-8 quantitative ceilings
    fam_map = {
        "mobile": "F4_regime_mobile",
        "frontal": "F5_regime_frontal",
        "sparse": "F6_regime_sparse",
        "traction": "F7_regime_traction",
        "pooled": "F8_pooled_and_resource_budget",
    }
    expected_n = {**POPULATION_COUNTS, "pooled": len(schedule)}

    for pop, fam in fam_map.items():
        bucket = pop_scores[pop]
        complete = (len(bucket["voltage"]) == expected_n[pop]) and (bucket["failed"] == 0)
        if not complete:
            metrics_report[pop] = {"incomplete": True, "completed": len(bucket["voltage"]), "expected": expected_n[pop]}
            for axis in ("voltage", "latent", "relation", "power", "clock", "contact"):
                vr.record(fam, f"{pop}_{axis}", False, f"incomplete population ({len(bucket['voltage'])}/{expected_n[pop]})")
            continue

        agg = {
            "voltage": float(np.mean(bucket["voltage"])),
            "latent": float(np.mean(bucket["latent"])),
            "relation": float(np.mean(bucket["relation"])),
            "power": float(np.mean(bucket["power"])),
            "clock": float(np.sqrt(np.mean(np.concatenate(bucket["clock_sq"])))),
            "contact": float(np.sqrt(np.mean(np.concatenate(bucket["contact_sq"])))),
        }
        metrics_report[pop] = agg
        for axis in ("voltage", "latent", "relation", "power", "clock", "contact"):
            val = agg[axis]
            ceil = CEILINGS[pop][axis]
            passed = bool(np.isfinite(val) and (val <= ceil))
            headroom_pct = (1.0 - val / ceil) * 100.0
            vr.record(
                fam,
                f"{pop}_{axis}",
                passed,
                f"value={val:.6f} ceiling={ceil:.3f} headroom={headroom_pct:+.2f}%",
                {"value": val, "ceiling": ceil, "headroom_pct": headroom_pct},
            )

    # Resource & runtime checks in F8
    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    elapsed_sec = time.time() - t_start
    rss_ok = rss_kib <= MAX_RSS_KIB
    time_ok = elapsed_sec <= MAX_WALL_SEC
    vr.record("F8_pooled_and_resource_budget", "peak_rss_under_3GiB", rss_ok,
              f"peak_rss={rss_kib / 1024.0:.1f} MiB (limit {MAX_RSS_KIB / 1024.0:.0f} MiB)")
    vr.record("F8_pooled_and_resource_budget", "wall_time_under_580s", time_ok,
              f"elapsed={elapsed_sec:.2f}s (limit {MAX_WALL_SEC:.0f}s)")

    _finalize(vr, metrics_report, t_start, rss_kib=rss_kib)
    return 0


def _finalize(vr: VerifierRecorder, metrics_report: dict, t_start: float, rss_kib: int | None = None):
    if rss_kib is None:
        rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    elapsed = time.time() - t_start
    total = len(vr.cases)
    n_pass = sum(1 for c in vr.cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    payload = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": vr.families,
        "metrics": metrics_report,
        "ceilings": CEILINGS,
        "resource": {
            "elapsed_sec": round(elapsed, 3),
            "peak_rss_kib": rss_kib,
            "peak_rss_mib": round(rss_kib / 1024.0, 2),
        },
        "cases": vr.cases,
    }
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

    print(f"VERIFIER SUMMARY: pass={n_pass}/{total} fail={n_fail} reward={reward:.1f} elapsed={elapsed:.2f}s peak_rss={rss_kib/1024.0:.1f}MiB", flush=True)
    for fam, st in vr.families.items():
        print(f"  {fam}: {st['pass']}/{st['total']} passed", flush=True)
    if n_fail > 0:
        print("FAILED CASES:", flush=True)
        for c in vr.cases:
            if not c["passed"]:
                print(f"  [{c['family']}] {c['name']}: {c['detail']}", flush=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        tb = traceback.format_exc()
        err_payload = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"F0_verifier_runtime": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "F0_verifier_runtime", "name": "unhandled_exception", "passed": False, "detail": tb}],
        }
        (LOG_DIR / "results.json").write_text(json.dumps(err_payload, indent=2) + "\n", encoding="utf-8")
        (LOG_DIR / "reward.txt").write_text("0.0\n", encoding="utf-8")
        print(tb, file=sys.stderr, flush=True)
        sys.exit(0)
