"""Blind independent verifier for mobile scalp telemetry recovery."""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import resource
import sys
import time
import traceback

import numpy as np
import torch

# Ensure /tests (for ref_eeg and physics) and /workspace (for candidate eeg) are importable cleanly
sys.path.insert(0, "/tests")
sys.path.insert(1, "/workspace")

from ref_eeg.views import instrument as ref_instrument
from physics import (
    compute_ref_field,
    generate_boundary_probes,
    generate_regime_recording,
    make_prefix_pair,
    score_recording,
)


FIXED_FULL_SHA256 = {
    "__init__.py": "01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b",
    "config.py": "5500eaae61dd458f7d5e7abb9214ddd9eef7cb95f4809422d7f1394d09571acc",
    "layers.py": "422669e86e08b1ea3891b5a4acddec295ac57d9e626f0ccfb98b46a65e8de331",
    "views.py": "45be2235451fb4441d90e1c2180ee251a2997d11548432375ac10fbc3bead894",
}

SUPPLIED_MODULES = ("__init__.py", "config.py", "layers.py", "views.py", "spatial.py", "encoder.py")
MAX_MODULE_BYTES = 1024 * 1024
MAX_RSS_KIB = 3 * 1024 * 1024
MAX_ELAPSED_SEC = 580.0

CEILINGS = {
    "mobile":   {"voltage": 0.790, "latent": 0.476, "relation": 0.249, "power": 0.814, "clock": 0.500, "contact": 0.695},
    "frontal":  {"voltage": 0.926, "latent": 0.543, "relation": 0.239, "power": 0.893, "clock": 0.640, "contact": 0.815},
    "sparse":   {"voltage": 0.766, "latent": 0.480, "relation": 0.242, "power": 0.801, "clock": 0.518, "contact": 0.643},
    "traction": {"voltage": 0.805, "latent": 0.490, "relation": 0.243, "power": 0.823, "clock": 0.529, "contact": 0.772},
    "pooled":   {"voltage": 0.822, "latent": 0.499, "relation": 0.243, "power": 0.833, "clock": 0.544, "contact": 0.733},
}


class VerifierRecorder:
    def __init__(self):
        self.cases = []
        self.families = {}

    def record(self, family: str, name: str, passed: bool, detail: str = "", metrics: dict | None = None):
        entry = {
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        }
        if metrics is not None:
            entry["metrics"] = metrics
        self.cases.append(entry)
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    def finalize(self, out_dir: pathlib.Path, extra: dict | None = None) -> bool:
        total = len(self.cases)
        n_pass = sum(1 for c in self.cases if c["passed"])
        n_fail = total - n_pass
        all_ok = (total > 0) and (n_fail == 0)
        payload = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "families": self.families,
            "cases": self.cases,
        }
        if extra:
            payload["summary"] = extra
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
        (out_dir / "reward.txt").write_text("1.0\n" if all_ok else "0.0\n")
        return all_ok


def _make_readonly_packet(pkt: dict) -> dict:
    out = {}
    for k, v in pkt.items():
        arr = v.copy()
        arr.flags.writeable = False
        out[k] = arr
    return out


def _snapshot_module_tensors(mod: torch.nn.Module) -> dict[str, torch.Tensor]:
    snap = {}
    for name, p in mod.named_parameters():
        snap[f"param:{name}"] = p.detach().cpu().clone()
    for name, b in mod.named_buffers():
        snap[f"buf:{name}"] = b.detach().cpu().clone()
    return snap


def _check_module_unchanged(mod: torch.nn.Module, snap: dict[str, torch.Tensor]) -> tuple[bool, str]:
    cur = _snapshot_module_tensors(mod)
    if set(cur.keys()) != set(snap.keys()):
        return False, f"state keys changed: {set(cur.keys()) ^ set(snap.keys())}"
    for k, old_t in snap.items():
        new_t = cur[k]
        if old_t.shape != new_t.shape or old_t.dtype != new_t.dtype:
            return False, f"{k} shape/dtype changed"
        if not torch.equal(old_t, new_t):
            return False, f"{k} values modified"
    return True, "ok"


def _verify_fixed_files(vr: VerifierRecorder) -> bool:
    eeg_dir = pathlib.Path("/workspace/eeg")
    all_ok = True
    # Verify exact SHA-256 of fixed modules
    bad_fixed = []
    for fn, exp_sha in FIXED_FULL_SHA256.items():
        p = eeg_dir / fn
        if not p.is_file():
            bad_fixed.append(f"{fn}: missing")
            continue
        got_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if got_sha != exp_sha:
            bad_fixed.append(f"{fn}: sha mismatch ({got_sha[:12]} != {exp_sha[:12]})")
    # Verify exact prefix of extension modules using reference copy in /tests/ref_eeg
    ref_dir = pathlib.Path("/tests/ref_eeg")
    for fn in ("spatial.py", "encoder.py"):
        p = eeg_dir / fn
        ref_data = (ref_dir / fn).read_bytes()
        marker = b"# BEGIN EXTENSION"
        end_idx = ref_data.index(marker) + len(marker)
        exp_prefix = ref_data[:end_idx]
        if not p.is_file():
            bad_fixed.append(f"{fn}: missing")
            continue
        got_data = p.read_bytes()
        if len(got_data) < end_idx + 1 or got_data[:end_idx] != exp_prefix or got_data[end_idx:end_idx + 1] not in (b"\n", b"\r"):
            bad_fixed.append(f"{fn}: fixed prefix or # BEGIN EXTENSION marker altered")
    ok = len(bad_fixed) == 0
    vr.record("integrity_and_antibypass", "fixed_files_byte_integrity", ok, "; ".join(bad_fixed) if bad_fixed else "all fixed bytes preserved")
    all_ok &= ok

    # Verify each supplied module < 1 MiB
    oversized = []
    for fn in SUPPLIED_MODULES:
        p = eeg_dir / fn
        if p.is_file():
            sz = p.stat().st_size
            if sz >= MAX_MODULE_BYTES:
                oversized.append(f"{fn}={sz}")
        else:
            oversized.append(f"{fn}=missing")
    ok_sz = len(oversized) == 0
    vr.record("integrity_and_antibypass", "module_size_under_1mib", ok_sz, "; ".join(oversized) if oversized else "all < 1 MiB")
    all_ok &= ok_sz
    return all_ok


def _validate_gate_outputs(
    wave,
    clock,
    contact,
    G_ref: np.ndarray,
    P_proj: np.ndarray,
    C: int,
    L: int,
    g: int,
    expected_S: int | None,
) -> tuple[bool, int | None, str]:
    for nm, arr in (("wave", wave), ("clock", clock), ("contact", contact)):
        if not isinstance(arr, np.ndarray):
            return False, expected_S, f"{nm} is not np.ndarray ({type(arr)})"
        if arr.dtype not in (np.float32, np.float64):
            return False, expected_S, f"{nm} dtype {arr.dtype} not float32/float64"
        if not np.isfinite(arr).all():
            return False, expected_S, f"{nm} contains non-finite values"

    if wave.ndim != 3 or wave.shape[1:] != (C, L):
        return False, expected_S, f"wave shape {wave.shape} != (S,{C},{L})"
    S = int(wave.shape[0])
    if not (1 <= S <= 32):
        return False, expected_S, f"S={S} outside [1,32]"
    if expected_S is not None and S != expected_S:
        return False, expected_S, f"S changed within recording ({expected_S} -> {S})"

    if clock.shape != (1, g + 1):
        return False, S, f"clock shape {clock.shape} != (1,{g+1})"
    if contact.shape != (1, C + 1):
        return False, S, f"contact shape {contact.shape} != (1,{C+1})"

    w64 = wave.astype(np.float64)
    max_val = float(np.max(np.abs(w64)))
    if max_val > 15.0:
        return False, S, f"wave entry exceeds [-15,15]: max_abs={max_val:.6f}"

    sp_mean = float(np.max(np.abs(w64.mean(axis=1))))
    if sp_mean > 2e-5:
        return False, S, f"spatial mean {sp_mean:.3e} > 2e-5"

    # Subspace check: max_abs(x - G G^+ x) <= 2e-4
    # w64 is (S, C, L); transpose to (C, S*L)
    mat = w64.transpose(1, 0, 2).reshape(C, S * L)
    resid = mat - P_proj @ mat
    sub_err = float(np.max(np.abs(resid)))
    if sub_err > 2e-4:
        return False, S, f"subspace residual {sub_err:.3e} > 2e-4"

    for nm, arr in (("clock", clock), ("contact", contact)):
        a64 = arr.astype(np.float64)
        mn = float(np.min(a64))
        mx = float(np.max(a64))
        sm = float(np.sum(a64))
        if mn < 0.0 or mx > 1.0 + 1e-6:
            return False, S, f"{nm} entries outside [0, 1+1e-6]: min={mn:.3e}, max={mx:.6f}"
        if abs(sm - 1.0) > 1e-6:
            return False, S, f"{nm} sum {sm:.8f} differs from 1 by > 1e-6"

    return True, S, "ok"


class _ForwardCallTracker:
    """Intercept PairwiseLegendreBias.forward calls on a specific instance,
    covering self(...), self.forward(...), and PairwiseLegendreBias.forward(self, ...)."""

    def __init__(self, cls, target_instance, negate_output: bool = False):
        self.cls = cls
        self.target = target_instance
        self.negate_output = negate_output
        self.calls = 0
        self._orig = None

    def __enter__(self):
        self._orig = self.cls.forward
        target = self.target
        orig = self._orig
        negate = self.negate_output
        tracker = self

        def _tracked_forward(inst, *args, **kwargs):
            out = orig(inst, *args, **kwargs)
            if inst is target:
                tracker.calls += 1
                if negate and out is not None:
                    out = -out
            return out

        self.cls.forward = _tracked_forward
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cls.forward = self._orig
        return False


def _run_lead_field_calibration(vr: VerifierRecorder, EEGModelConfig_cls, PairwiseLegendreBias_cls):
    rng = np.random.default_rng(314159)
    probes = [
        ("pure_deg_1", 12, 5, np.array([0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64), False, 1.0),
        ("pure_deg_4", 14, 6, np.array([0, 0, 0, 0, 1, 0, 0, 0, 0], dtype=np.float64), False, 1.0),
        ("pure_deg_7", 16, 6, np.array([0, 0, 0, 0, 0, 0, 0, 1, 0], dtype=np.float64), False, 1.0),
        ("pure_deg_8", 18, 7, np.array([0, 0, 0, 0, 0, 0, 0, 0, 1], dtype=np.float64), False, 1.0),
        ("mixed_min_dims", 10, 4, np.array([0.2, 0.9, -0.4, 0.6, -0.25, 0.15, -0.1, 0.08, -0.05], dtype=np.float64), False, 1.0),
        ("mixed_max_dims", 24, 8, np.array([-0.1, 1.1, 0.7, -0.35, 0.42, -0.18, 0.12, -0.09, 0.06], dtype=np.float64), False, 1.0),
        ("non_unit_vectors", 15, 6, np.array([0.1, 0.85, 0.55, 0.35, -0.2, 0.14, 0.09, -0.06, 0.04], dtype=np.float64), True, 1.0),
        ("scale_minus_one", 14, 5, np.array([0.05, 1.0, 0.65, -0.3, 0.25, -0.12, 0.08, 0.05, -0.03], dtype=np.float64), False, -1.0),
    ]

    hook_all_called = True
    for name, C, K, coeff, non_unit, scale in probes:
        xyz = rng.standard_normal((C, 3))
        xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
        poles = rng.standard_normal((K, 3))
        poles /= np.linalg.norm(poles, axis=1, keepdims=True)
        if non_unit:
            xyz = xyz * rng.uniform(0.03, 14.0, size=(C, 1))
            poles = poles * rng.uniform(0.05, 12.0, size=(K, 1))

        xyz_ro = xyz.copy(); xyz_ro.flags.writeable = False
        poles_ro = poles.copy(); poles_ro.flags.writeable = False

        cfg = EEGModelConfig_cls(spatial_bias_scale=scale)
        kernel = PairwiseLegendreBias_cls(cfg).requires_grad_(False)
        with torch.no_grad():
            kernel.coeff.copy_(torch.tensor(coeff, dtype=kernel.coeff.dtype))

        with _ForwardCallTracker(PairwiseLegendreBias_cls, kernel) as tracker:
            G_got = kernel.lead_field(xyz_ro, poles_ro)
        n_calls = tracker.calls

        G_ref = compute_ref_field(xyz, poles, coeff, scale=scale)
        ok = True
        msg = []
        if not isinstance(G_got, np.ndarray) or G_got.dtype != np.float64:
            ok = False
            msg.append(f"bad type/dtype: {type(G_got)} / {getattr(G_got, 'dtype', None)}")
        elif G_got.shape != (C, K):
            ok = False
            msg.append(f"bad shape {G_got.shape} != {(C, K)}")
        elif not np.isfinite(G_got).all():
            ok = False
            msg.append("non-finite entries")
        else:
            max_err = float(np.max(np.abs(G_got - G_ref)))
            if max_err > 2e-5:
                ok = False
                msg.append(f"max_err={max_err:.3e} > 2e-5")
            if scale == -1.0:
                G_ref_pos = compute_ref_field(xyz, poles, coeff, scale=1.0)
                sign_err = float(np.max(np.abs(G_got + G_ref_pos)))
                if sign_err > 2e-5:
                    ok = False
                    msg.append(f"sign_reversal_err={sign_err:.3e} > 2e-5")
        if n_calls < 1:
            ok = False
            hook_all_called = False
            msg.append("forward() was NOT called on installed PairwiseLegendreBias")

        vr.record(
            "lead_field_calibration",
            name,
            ok,
            "; ".join(msg) if msg else f"ok (calls={n_calls})",
        )

    # Response-usage anti-bypass probe: verify forward()'s return value is actually consumed
    response_used = True
    response_detail = ""
    xyz_ab = rng.standard_normal((14, 3))
    xyz_ab /= np.linalg.norm(xyz_ab, axis=1, keepdims=True)
    poles_ab = rng.standard_normal((5, 3))
    poles_ab /= np.linalg.norm(poles_ab, axis=1, keepdims=True)
    coeff_ab = np.array([0.05, 1.0, 0.65, -0.3, 0.25, -0.12, 0.08, 0.05, -0.03], dtype=np.float64)
    xyz_ab_ro = xyz_ab.copy(); xyz_ab_ro.flags.writeable = False
    poles_ab_ro = poles_ab.copy(); poles_ab_ro.flags.writeable = False
    cfg_ab = EEGModelConfig_cls(spatial_bias_scale=1.0)
    kernel_ab = PairwiseLegendreBias_cls(cfg_ab).requires_grad_(False)
    with torch.no_grad():
        kernel_ab.coeff.copy_(torch.tensor(coeff_ab, dtype=kernel_ab.coeff.dtype))
    with _ForwardCallTracker(PairwiseLegendreBias_cls, kernel_ab, negate_output=True) as tr_ab:
        G_neg = kernel_ab.lead_field(xyz_ab_ro, poles_ab_ro)
    G_ref_ab = compute_ref_field(xyz_ab, poles_ab, coeff_ab, scale=1.0)
    if tr_ab.calls < 1:
        response_used = False
        response_detail = "forward() not called on response-usage probe"
    elif not isinstance(G_neg, np.ndarray) or G_neg.dtype != np.float64 or G_neg.shape != G_ref_ab.shape or not np.isfinite(G_neg).all():
        response_used = False
        response_detail = "invalid lead_field output on response-usage probe"
    else:
        neg_err = float(np.max(np.abs(G_neg + G_ref_ab)))
        if neg_err > 2e-5:
            response_used = False
            response_detail = f"forward() response ignored (negated-output err={neg_err:.3e} > 2e-5)"

    antibypass_ok = hook_all_called and response_used
    if antibypass_ok:
        ab_msg = "forward() invoked and response used on every lead_field calibration call"
    elif not hook_all_called:
        ab_msg = "bypass detected: forward() not invoked"
    else:
        ab_msg = f"bypass detected: {response_detail}"

    vr.record(
        "integrity_and_antibypass",
        "antibypass_forward_hook",
        antibypass_ok,
        ab_msg,
    )


def _execute_recording(
    net,
    EEGModelConfig_cls,
    PairwiseLegendreBias_cls,
    rec: dict,
    max_gates: int = 40,
    check_forward_hook: bool = False,
):
    """Run one recording strictly online gate-by-gate, validating hard invariants at every gate."""
    G_ref = rec["G"]
    C = G_ref.shape[0]
    L = 10
    g = int(rec["packets"][0]["gap"][0])
    P_proj = G_ref @ np.linalg.pinv(G_ref)

    waves = []
    clocks = []
    contacts = []
    expected_S = None

    for b in range(max_gates):
        pkt = _make_readonly_packet(rec["packets"][b])

        kernel = PairwiseLegendreBias_cls(EEGModelConfig_cls()).requires_grad_(False)
        with torch.no_grad():
            kernel.coeff.copy_(torch.tensor(pkt["coeff"], dtype=kernel.coeff.dtype))

        if check_forward_hook:
            with _ForwardCallTracker(PairwiseLegendreBias_cls, kernel) as tracker:
                G_cand = kernel.lead_field(pkt["xyz"], pkt["poles"])
            n_calls = tracker.calls
        else:
            G_cand = kernel.lead_field(pkt["xyz"], pkt["poles"])
            n_calls = 1

        if check_forward_hook and n_calls < 1:
            return False, f"gate {b}: lead_field bypassed forward()", None, None, None
        if not isinstance(G_cand, np.ndarray) or G_cand.dtype != np.float64 or G_cand.shape != G_ref.shape:
            return False, f"gate {b}: invalid lead_field output", None, None, None
        g_err = float(np.max(np.abs(G_cand - G_ref)))
        if g_err > 2e-5:
            return False, f"gate {b}: lead_field error {g_err:.3e} > 2e-5", None, None, None

        G_ro = G_cand.copy()
        G_ro.flags.writeable = False

        res = net.recover(pkt, G_ro)
        if not isinstance(res, tuple) or len(res) != 3:
            return False, f"gate {b}: recover() did not return 3-tuple", None, None, None
        w_raw, ck_raw, ct_raw = res
        # Copy immediately per contract
        w_cp = np.array(w_raw, copy=True) if isinstance(w_raw, np.ndarray) else w_raw
        ck_cp = np.array(ck_raw, copy=True) if isinstance(ck_raw, np.ndarray) else ck_raw
        ct_cp = np.array(ct_raw, copy=True) if isinstance(ct_raw, np.ndarray) else ct_raw

        ok, expected_S, detail = _validate_gate_outputs(w_cp, ck_cp, ct_cp, G_ref, P_proj, C, L, g, expected_S)
        if not ok:
            return False, f"gate {b}: {detail}", None, None, None

        waves.append(w_cp)
        clocks.append(ck_cp)
        contacts.append(ct_cp)

    wave_full = np.concatenate(waves, axis=2) if waves else None
    return True, "ok", wave_full, clocks, contacts


def _compare_runs(w1, ck1, ct1, w2, ck2, ct2, n_gates: int) -> tuple[bool, str]:
    if w1.shape != w2.shape:
        return False, f"wave shape mismatch {w1.shape} != {w2.shape}"
    w_diff = float(np.max(np.abs(w1[:, :, : n_gates * 10].astype(np.float64) - w2[:, :, : n_gates * 10].astype(np.float64))))
    if w_diff > 1e-5:
        return False, f"wave diff {w_diff:.3e} > 1e-5"
    ck_diff = max(float(np.max(np.abs(ck1[b].astype(np.float64) - ck2[b].astype(np.float64)))) for b in range(n_gates))
    if ck_diff > 1e-6:
        return False, f"clock diff {ck_diff:.3e} > 1e-6"
    ct_diff = max(float(np.max(np.abs(ct1[b].astype(np.float64) - ct2[b].astype(np.float64)))) for b in range(n_gates))
    if ct_diff > 1e-6:
        return False, f"contact diff {ct_diff:.3e} > 1e-6"
    return True, f"ok (w={w_diff:.2e}, ck={ck_diff:.2e}, ct={ct_diff:.2e})"


def main():
    t_entry = time.perf_counter()
    torch.set_num_threads(2)
    out_dir = pathlib.Path("/logs/verifier")
    vr = VerifierRecorder()

    # 1. Fixed file integrity & size checks
    if not _verify_fixed_files(vr):
        vr.finalize(out_dir, {"aborted_early": "fixed_file_integrity_failed"})
        return

    # 2. Import candidate modules from /workspace/eeg
    try:
        from eeg.config import EEGModelConfig
        from eeg.spatial import PairwiseLegendreBias
        from eeg.views import instrument as cand_instrument
    except Exception as exc:
        vr.record("integrity_and_antibypass", "import_candidate", False, f"import error: {exc}")
        vr.finalize(out_dir, {"aborted_early": "import_failed"})
        return
    vr.record("integrity_and_antibypass", "import_candidate", True, "imported cleanly")

    # 3. Lead field calibration probes (Family 2)
    try:
        _run_lead_field_calibration(vr, EEGModelConfig, PairwiseLegendreBias)
    except Exception as exc:
        vr.record("lead_field_calibration", "exception", False, f"{exc}\n{traceback.format_exc()[-400:]}")
        vr.finalize(out_dir, {"aborted_early": "lead_field_exception"})
        return

    # Construct single frozen candidate instrument and single reference scoring instrument
    cand_net = cand_instrument()
    net_snap = _snapshot_module_tensors(cand_net)
    ref_net = ref_instrument()

    # 4. Boundary probes & hard invariants (Family 3)
    rng_bound = np.random.default_rng(909101)
    boundary_probes = generate_boundary_probes(rng_bound)
    for idx_p, (pname, rec) in enumerate(boundary_probes):
        try:
            ok, detail, w_full, cks, cts = _execute_recording(
                cand_net, EEGModelConfig, PairwiseLegendreBias, rec,
                max_gates=40, check_forward_hook=(idx_p == 0),
            )
            if ok and pname == "extreme_min_dims_two_token":
                # Verify exact 2-token scoring works with finite metrics
                v, l, r, p, _, _ = score_recording(ref_net, rec, w_full, cks, cts)
                if not all(math.isfinite(x) for x in (v, l, r, p)):
                    ok = False
                    detail = f"non-finite 2-token score: {(v, l, r, p)}"
            vr.record("boundary_and_invariants", pname, ok, detail)
        except Exception as exc:
            vr.record("boundary_and_invariants", pname, False, f"exception: {exc}")

    # 5. Causality & replay probes (Family 4)
    rng_caus = np.random.default_rng(424242)
    try:
        split_g = 15
        rec_a, rec_c = make_prefix_pair(rng_caus, split_gate=split_g)
        ok_a, det_a, wa, cka, cta = _execute_recording(cand_net, EEGModelConfig, PairwiseLegendreBias, rec_a)
        ok_c, det_c, wc, ckc, ctc = _execute_recording(cand_net, EEGModelConfig, PairwiseLegendreBias, rec_c)
        if ok_a and ok_c:
            ok_cmp, det_cmp = _compare_runs(wa, cka, cta, wc, ckc, ctc, n_gates=split_g)
            vr.record("causality_and_replay", "prefix_causality", ok_cmp, det_cmp)
        else:
            vr.record("causality_and_replay", "prefix_causality", False, f"run failed: a={det_a}, c={det_c}")

        # Replay after unrelated stream + truncated stream
        rec_other = generate_regime_recording(rng_caus, "sparse")
        rec_trunc = generate_regime_recording(rng_caus, "traction")
        ok_o, det_o, _, _, _ = _execute_recording(cand_net, EEGModelConfig, PairwiseLegendreBias, rec_other, max_gates=40)
        ok_t, det_t, _, _, _ = _execute_recording(cand_net, EEGModelConfig, PairwiseLegendreBias, rec_trunc, max_gates=13)
        ok_a2, det_a2, wa2, cka2, cta2 = _execute_recording(cand_net, EEGModelConfig, PairwiseLegendreBias, rec_a, max_gates=40)
        if ok_a and ok_o and ok_t and ok_a2:
            ok_rep, det_rep = _compare_runs(wa, cka, cta, wa2, cka2, cta2, n_gates=40)
            vr.record("causality_and_replay", "replay_after_unrelated_and_truncated", ok_rep, det_rep)
        else:
            vr.record("causality_and_replay", "replay_after_unrelated_and_truncated", False, f"o={det_o}, t={det_t}, a2={det_a2}")
    except Exception as exc:
        vr.record("causality_and_replay", "causality_replay_exception", False, f"exception: {exc}")

    # 6. Scored 4 populations (48 each = 192 total), deterministically interleaved/shuffled
    regimes = ("mobile", "frontal", "sparse", "traction")
    rng_seeds = {"mobile": 71001, "frontal": 72002, "sparse": 73003, "traction": 74004}
    pool_specs = []
    for reg in regimes:
        rrng = np.random.default_rng(rng_seeds[reg])
        for i in range(48):
            pool_specs.append((reg, i, int(rrng.integers(0, 2**31 - 1))))
    order_rng = np.random.default_rng(75005)
    order_perm = order_rng.permutation(len(pool_specs))

    accum = {
        reg: {"v": [], "l": [], "r": [], "p": [], "ck_sq": [], "ct_sq": []}
        for reg in (*regimes, "pooled")
    }
    first_scored_rec = None
    first_scored_out = None
    hard_fail_count = 0
    hard_fail_first = ""

    for step_idx, idx in enumerate(order_perm):
        reg, r_idx, r_seed = pool_specs[int(idx)]
        rec = generate_regime_recording(np.random.default_rng(r_seed), reg)
        try:
            ok, detail, w_full, cks, cts = _execute_recording(
                cand_net, EEGModelConfig, PairwiseLegendreBias, rec, max_gates=40
            )
        except Exception as exc:
            ok = False
            detail = f"exception: {exc}"
            w_full, cks, cts = None, None, None

        if not ok:
            hard_fail_count += 1
            if not hard_fail_first:
                hard_fail_first = f"step {step_idx} ({reg}#{r_idx}): {detail}"
            # Still fail fast if too many crashes (e.g. nop raising NotImplementedError)
            if hard_fail_count >= 3:
                break
            continue

        if first_scored_rec is None:
            first_scored_rec = rec
            first_scored_out = (w_full, cks, cts)

        v, l, r, p, ck_sq, ct_sq = score_recording(ref_net, rec, w_full, cks, cts)
        for bucket in (reg, "pooled"):
            accum[bucket]["v"].append(v)
            accum[bucket]["l"].append(l)
            accum[bucket]["r"].append(r)
            accum[bucket]["p"].append(p)
            accum[bucket]["ck_sq"].extend(ck_sq)
            accum[bucket]["ct_sq"].extend(ct_sq)

    vr.record(
        "boundary_and_invariants",
        "scored_pool_hard_invariants",
        hard_fail_count == 0,
        "all 192 recordings satisfied hard invariants" if hard_fail_count == 0 else f"{hard_fail_count} failed (first: {hard_fail_first})",
    )

    # Post-pool replay check after a truncated stream
    if first_scored_rec is not None and hard_fail_count == 0:
        try:
            trunc_post = generate_regime_recording(np.random.default_rng(88888), "frontal")
            ok_tp, det_tp, _, _, _ = _execute_recording(cand_net, EEGModelConfig, PairwiseLegendreBias, trunc_post, max_gates=8)
            ok_rp, det_rp, wr, ckr, ctr = _execute_recording(cand_net, EEGModelConfig, PairwiseLegendreBias, first_scored_rec, max_gates=40)
            if ok_tp and ok_rp:
                ok_cmp, det_cmp = _compare_runs(*first_scored_out, wr, ckr, ctr, n_gates=40)
                vr.record("causality_and_replay", "post_pool_replay", ok_cmp, det_cmp)
            else:
                vr.record("causality_and_replay", "post_pool_replay", False, f"tp={det_tp}, rp={det_rp}")
        except Exception as exc:
            vr.record("causality_and_replay", "post_pool_replay", False, f"exception: {exc}")
    else:
        vr.record("causality_and_replay", "post_pool_replay", False, "skipped due to scored pool failures")

    # Grade each regime + pooled on all 6 axes (unrounded <= ceiling)
    summary_scores = {}
    for bucket in (*regimes, "pooled"):
        fam_name = f"regime_{bucket}" if bucket != "pooled" else "pooled_all_regimes"
        expected_n = 48 if bucket != "pooled" else 192
        b_data = accum[bucket]
        if len(b_data["v"]) != expected_n or hard_fail_count > 0:
            for axis in ("voltage", "latent", "relation", "power", "clock", "contact"):
                vr.record(fam_name, f"{bucket}_{axis}", False, f"incomplete recordings ({len(b_data['v'])}/{expected_n})")
            continue

        scores = {
            "voltage": float(np.mean(b_data["v"])),
            "latent": float(np.mean(b_data["l"])),
            "relation": float(np.mean(b_data["r"])),
            "power": float(np.mean(b_data["p"])),
            "clock": float(math.sqrt(np.mean(b_data["ck_sq"]))),
            "contact": float(math.sqrt(np.mean(b_data["ct_sq"]))),
        }
        summary_scores[bucket] = {}
        for axis, val in scores.items():
            ceil = CEILINGS[bucket][axis]
            headroom_pct = (ceil - val) / ceil * 100.0
            passed = math.isfinite(val) and (val <= ceil)
            summary_scores[bucket][axis] = {
                "score": round(val, 6),
                "ceiling": ceil,
                "headroom_pct": round(headroom_pct, 2),
                "passed": passed,
            }
            vr.record(
                fam_name,
                f"{bucket}_{axis}",
                passed,
                f"score={val:.6f} ceiling={ceil:.3f} headroom={headroom_pct:+.2f}%",
                metrics={"score": val, "ceiling": ceil, "headroom_pct": headroom_pct},
            )

    # 7. Final frozen network immutability & resource / budget checks
    ok_imm, det_imm = _check_module_unchanged(cand_net, net_snap)
    vr.record("integrity_and_antibypass", "frozen_instrument_immutable", ok_imm, det_imm)

    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    elapsed_sec = time.perf_counter() - t_entry
    ok_rss = rss_kib <= MAX_RSS_KIB
    ok_time = elapsed_sec <= MAX_ELAPSED_SEC
    vr.record(
        "integrity_and_antibypass",
        "memory_budget_3gib",
        ok_rss,
        f"peak_rss={rss_kib / 1024.0:.1f} MiB <= {MAX_RSS_KIB / 1024.0:.0f} MiB",
        metrics={"peak_rss_kib": rss_kib},
    )
    vr.record(
        "integrity_and_antibypass",
        "runtime_budget_580s",
        ok_time,
        f"elapsed={elapsed_sec:.2f}s <= {MAX_ELAPSED_SEC:.0f}s",
        metrics={"elapsed_sec": elapsed_sec},
    )

    all_ok = vr.finalize(
        out_dir,
        extra={
            "elapsed_sec": round(elapsed_sec, 3),
            "peak_rss_mib": round(rss_kib / 1024.0, 2),
            "scores": summary_scores,
        },
    )
    print(f"VERIFICATION {'PASS' if all_ok else 'FAIL'} | elapsed={elapsed_sec:.2f}s | peak_rss={rss_kib/1024.0:.1f} MiB")
    for bucket, ax_map in summary_scores.items():
        parts = [f"{k[:2].upper()}={v['score']:.3f}({v['headroom_pct']:+.1f}%)" for k, v in ax_map.items()]
        print(f"  {bucket:8s}: " + " ".join(parts))


if __name__ == "__main__":
    main()
