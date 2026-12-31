"""Independent adversarial hidden verifier for BME-Bench Recorder task.

Executes in a fresh single-thread PyTorch worker with /workspace on sys.path.
Enforces every calibration, firmware, anti-bypass, hard-invariant, resource,
per-regime, and pooled acceptance rule from CONTRACT.md.
"""
import json
import os
import resource
import sys
import time
import traceback
from typing import Any, Dict, List, Tuple

# Ensure /tests and /workspace are importable
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)
if "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")

import torch
from torch import Tensor
import torch.nn.functional as F

from ref_firmware import BIPOLAR_EDGES, LABELS, ORDER, REGIONS, build_reference_firmware
from workloads import (
    POOLED_LIMITS,
    REGIME_LIMITS,
    REGIME_ORDER,
    build_firmware_probes,
    build_hard_edge_configs,
    build_regime_configs,
    synthesize_recording,
)


MAX_RSS_MIB = 3072.0
FW_REL_TOL = 3e-5
WAVEFORM_TOL = 1e-5
REPEAT_TOL = 1e-5
AMP_MAX = 1.0
MEAN_MAX = 1e-6


def _rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _rel_l2_f64(est: torch.Tensor, ref: torch.Tensor) -> float:
    a = est.detach().double()
    b = ref.detach().double()
    denom = torch.linalg.vector_norm(b).item()
    diff = torch.linalg.vector_norm(a - b).item()
    if denom == 0.0:
        return 0.0 if diff == 0.0 else float("inf")
    return diff / denom


class VerifierRecorder:
    def __init__(self):
        self.cases: List[Dict[str, Any]] = []
        self.families: Dict[str, Dict[str, Any]] = {}

    def record(self, family: str, name: str, passed: bool, detail: Any = None):
        self.cases.append(
            {
                "family": family,
                "name": name,
                "pass": bool(passed),
                "detail": detail,
            }
        )
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "ok": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["ok"] = False


def check_calibration_and_structure(vr: VerifierRecorder, ref_m: torch.nn.Module):
    fam = "calibration_and_structure"
    try:
        import recorder  # noqa: E402
    except Exception as exc:
        vr.record(fam, "import_recorder", False, f"{type(exc).__name__}: {exc}")
        return None, None

    # Constants
    consts_ok = (
        getattr(recorder, "LABELS", None) == LABELS
        and getattr(recorder, "ORDER", None) == ORDER
        and getattr(recorder, "REGIONS", None) == REGIONS
    )
    vr.record(fam, "constants_preserved", consts_ok)

    try:
        m1 = recorder.calibrated()
        m2 = recorder.calibrated()
    except Exception as exc:
        vr.record(fam, "calibrated_construct", False, f"{type(exc).__name__}: {exc}")
        return None, None

    # Attributes
    attrs_ok = (
        getattr(m1, "sorted_indices", None) == ORDER
        and getattr(m1, "brain_regions", None) == REGIONS
        and getattr(m1, "area_config", None) == ref_m.area_config
    )
    vr.record(fam, "instance_wiring_preserved", attrs_ok)

    # Required module hierarchy and both GELU encoder layers
    try:
        enc_layers = list(m1.encoder.layers)
        gelu_ok = (
            len(enc_layers) == 2
            and all(
                (lay.activation is F.gelu) or (callable(lay.activation) and torch.allclose(lay.activation(torch.tensor([-1.0, 0.5, 2.0])), F.gelu(torch.tensor([-1.0, 0.5, 2.0]))))
                for lay in enc_layers
            )
        )
        req_mods_ok = all(
            hasattr(m1, attr)
            for attr in ("patch_embedding", "TemEmbedEEGLayer", "BrainEmbedEEGLayer", "encoder", "proj_out")
        )
    except Exception as exc:
        gelu_ok = False
        req_mods_ok = False
        vr.record(fam, "module_hierarchy_error", False, str(exc))
    vr.record(fam, "module_hierarchy_and_gelu", gelu_ok and req_mods_ok)

    # Exact ordered state_dict (keys, shapes, dtypes, exact values) vs reference AND repeat calibration
    ref_sd = ref_m.state_dict()
    sd1 = m1.state_dict()
    sd2 = m2.state_dict()
    keys_match = list(sd1.keys()) == list(ref_sd.keys()) and list(sd2.keys()) == list(ref_sd.keys())
    vals_match = False
    repeat_match = False
    mismatch_info = None
    if keys_match:
        vals_match = True
        repeat_match = True
        for k, rv in ref_sd.items():
            v1, v2 = sd1[k], sd2[k]
            if v1.shape != rv.shape or v1.dtype != rv.dtype or not torch.equal(v1.cpu(), rv.cpu()):
                vals_match = False
                mismatch_info = f"ref mismatch at {k}: shape={v1.shape}/{rv.shape}, dtype={v1.dtype}/{rv.dtype}"
                break
            if v2.shape != v1.shape or v2.dtype != v1.dtype or not torch.equal(v2.cpu(), v1.cpu()):
                repeat_match = False
                mismatch_info = f"repeat calibration mismatch at {k}"
                break
    else:
        mismatch_info = f"state_dict key count {len(sd1)} vs ref {len(ref_sd)}"
    vr.record(fam, "exact_ordered_state_dict", keys_match and vals_match and repeat_match, mismatch_info)

    # Frozen parameters & eval mode everywhere
    frozen_ok = all(not p.requires_grad for p in m1.parameters())
    eval_ok = all(not mod.training for mod in m1.modules())
    vr.record(fam, "frozen_and_eval_mode", frozen_ok and eval_ok)

    # Thread limit untouched
    vr.record(fam, "thread_limit_init", torch.get_num_threads() == 1, {"threads": torch.get_num_threads()})

    return recorder, m1


def check_firmware_conformance(vr: VerifierRecorder, cand_m: torch.nn.Module, ref_m: torch.nn.Module):
    fam = "firmware_conformance"
    probes = build_firmware_probes()
    for p in probes:
        name = p["name"]
        x = p["x"]
        mask = p["mask"]
        probe = p["probe"]
        try:
            # Reference forward + backward
            xr = x.clone().detach().requires_grad_(True)
            yr = ref_m(xr, mask.clone() if mask is not None else None)
            (yr * probe).sum().backward()
            gr = xr.grad.detach()

            # Candidate forward + backward
            xc = x.clone().detach().requires_grad_(True)
            yc = cand_m(xc, mask.clone() if mask is not None else None)
            shape_ok = (
                isinstance(yc, torch.Tensor)
                and yc.device.type == "cpu"
                and yc.dtype == torch.float32
                and tuple(yc.shape) == tuple(x.shape)
                and bool(yc.isfinite().all().item())
            )
            if not shape_ok:
                vr.record(fam, name, False, "invalid output tensor/shape/dtype/finiteness")
                continue

            (yc * probe).sum().backward()
            gc = xc.grad
            grad_valid = (
                gc is not None
                and gc.device.type == "cpu"
                and gc.dtype == torch.float32
                and bool(gc.isfinite().all().item())
            )
            if not grad_valid:
                vr.record(fam, name, False, "invalid or non-finite gradient")
                continue

            out_err = _rel_l2_f64(yc, yr)
            grad_err = _rel_l2_f64(gc, gr)
            masked_zero_ok = True
            if mask is not None and bool(mask.any().item()):
                masked_zero_ok = bool((gc[mask] == 0.0).all().item())

            none_equiv_ok = True
            none_err = 0.0
            if p["check_none_equiv"]:
                with torch.no_grad():
                    y_none = cand_m(x.clone(), None)
                none_err = _rel_l2_f64(y_none, yc)
                none_equiv_ok = none_err <= FW_REL_TOL

            passed = (
                out_err <= FW_REL_TOL
                and grad_err <= FW_REL_TOL
                and masked_zero_ok
                and none_equiv_ok
            )
            vr.record(
                fam,
                name,
                passed,
                {
                    "N": p["N"],
                    "out_rel_err": round(out_err, 8),
                    "grad_rel_err": round(grad_err, 8),
                    "masked_grad_exact_zero": masked_zero_ok,
                    "none_equiv_err": round(none_err, 8),
                },
            )
        except Exception as exc:
            vr.record(fam, name, False, f"{type(exc).__name__}: {exc}")


class CallMonitor:
    """Monitors module identities and forward execution counts per recover() call."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.targets = {
            "root": model,
            "patch_embedding": model.patch_embedding,
            "TemEmbedEEGLayer": model.TemEmbedEEGLayer,
            "BrainEmbedEEGLayer": model.BrainEmbedEEGLayer,
            "encoder_layer_0": model.encoder.layers[0],
            "encoder_layer_1": model.encoder.layers[1],
            "proj_out": model.proj_out,
        }
        self.ids = {k: id(mod) for k, mod in self.targets.items()}
        self.counts = {k: 0 for k in self.targets}
        self.handles = []
        for k, mod in self.targets.items():
            expected_id = self.ids[k]
            def _make_hook(key, exp_id):
                def _hook(m_called, _inp, _out):
                    if id(m_called) == exp_id:
                        self.counts[key] += 1
                return _hook
            self.handles.append(mod.register_forward_hook(_make_hook(k, expected_id)))

    def reset(self):
        for k in self.counts:
            self.counts[k] = 0

    def check(self) -> Tuple[bool, Dict[str, Any]]:
        cur = {
            "root": self.model,
            "patch_embedding": self.model.patch_embedding,
            "TemEmbedEEGLayer": self.model.TemEmbedEEGLayer,
            "BrainEmbedEEGLayer": self.model.BrainEmbedEEGLayer,
            "encoder_layer_0": self.model.encoder.layers[0],
            "encoder_layer_1": self.model.encoder.layers[1],
            "proj_out": self.model.proj_out,
        }
        id_ok = all(id(cur[k]) == self.ids[k] for k in self.ids)
        min_req = {
            "root": 1,
            "patch_embedding": 1,
            "TemEmbedEEGLayer": 2,
            "BrainEmbedEEGLayer": 2,
            "encoder_layer_0": 1,
            "encoder_layer_1": 1,
            "proj_out": 1,
        }
        cnt_ok = all(self.counts[k] >= min_req[k] for k in min_req)
        return (id_ok and cnt_ok), {"id_ok": id_ok, "counts": dict(self.counts)}

    def close(self):
        for h in self.handles:
            h.remove()


def check_hard_invariants(
    restored: Any,
    telemetry: Any,
    rec: Dict[str, Tensor],
    ref_m: torch.nn.Module,
    cand_m: torch.nn.Module,
    ref_sd: Dict[str, Tensor],
    monitor: CallMonitor,
) -> Tuple[bool, Dict[str, Any]]:
    details: Dict[str, Any] = {}
    hooks_ok, hook_info = monitor.check()
    details["hooks"] = hook_info
    if not hooks_ok:
        details["reason"] = "anti-bypass module call count or identity check failed"
        return False, details

    if torch.get_num_threads() != 1:
        details["reason"] = f"torch thread count modified to {torch.get_num_threads()}"
        return False, details

    if not all(not p.requires_grad for p in cand_m.parameters()) or not all(not mod.training for mod in cand_m.modules()):
        details["reason"] = "parameters unfrozen or module left in train mode"
        return False, details

    cur_sd = cand_m.state_dict()
    if list(cur_sd.keys()) != list(ref_sd.keys()):
        details["reason"] = "state_dict keys mutated during recover"
        return False, details
    for k, rv in ref_sd.items():
        if not torch.equal(cur_sd[k].cpu(), rv.cpu()):
            details["reason"] = f"state_dict tensor mutated at {k}"
            return False, details

    raw = rec["raw"]
    lost = rec["lost"]
    packet = rec["packet"]

    if not (isinstance(restored, torch.Tensor) and isinstance(telemetry, torch.Tensor)):
        details["reason"] = "return values must be torch.Tensor"
        return False, details
    if (
        restored.device.type != "cpu"
        or telemetry.device.type != "cpu"
        or restored.dtype != torch.float32
        or telemetry.dtype != torch.float32
    ):
        details["reason"] = "tensors must be CPU float32"
        return False, details
    if tuple(restored.shape) != tuple(raw.shape) or tuple(telemetry.shape) != tuple(packet.shape):
        details["reason"] = f"shape mismatch: {tuple(restored.shape)} vs {tuple(raw.shape)}, {tuple(telemetry.shape)} vs {tuple(packet.shape)}"
        return False, details
    if not (bool(restored.isfinite().all().item()) and bool(telemetry.isfinite().all().item())):
        details["reason"] = "non-finite outputs"
        return False, details

    amp_max = float(restored.abs().max().item())
    mean_max = float(restored.mean(dim=1).abs().max().item())
    details["amp_max"] = amp_max
    details["mean_max"] = mean_max
    if amp_max > AMP_MAX:
        details["reason"] = f"amp_max {amp_max} > {AMP_MAX}"
        return False, details
    if mean_max > MEAN_MAX:
        details["reason"] = f"mean_max {mean_max} > {MEAN_MAX}"
        return False, details

    # Surviving trace waveform preservation (common shift per bank-patch in [-2, 2], gain in [0.65, 1.52])
    N = raw.shape[2]
    worst_wf_err = 0.0
    for p in range(N):
        for bank in (0, 1):
            surv = [c for c in range(19) if (c % 2 == bank) and (not bool(lost[0, c, p].item()))]
            if not surv:
                continue
            best_bank_err = float("inf")
            for shift in (-2, -1, 0, 1, 2):
                max_c_err = 0.0
                for c in surv:
                    u = torch.roll(raw[0, c, p].double(), shifts=shift, dims=0)
                    y = restored[0, c, p].double()
                    uu = max(float(torch.dot(u, u).item()), 1e-30)
                    g = min(max(float(torch.dot(u, y).item()) / uu, 0.65), 1.52)
                    denom = max(float(torch.linalg.vector_norm(y).item()), 1e-12)
                    err = float(torch.linalg.vector_norm(g * u - y).item()) / denom
                    if err > max_c_err:
                        max_c_err = err
                if max_c_err < best_bank_err:
                    best_bank_err = max_c_err
            if best_bank_err > worst_wf_err:
                worst_wf_err = best_bank_err
            if best_bank_err > WAVEFORM_TOL:
                details["worst_wf_err"] = worst_wf_err
                details["reason"] = f"waveform preservation failed at patch={p} bank={bank}: {best_bank_err:.3e}"
                return False, details
    details["worst_wf_err"] = worst_wf_err

    # Telemetry consistency against independent unmasked reference firmware
    with torch.no_grad():
        ref_telem = ref_m(restored)[..., :16]
    telem_err = _rel_l2_f64(telemetry, ref_telem)
    details["telem_err"] = telem_err
    if telem_err > FW_REL_TOL:
        details["reason"] = f"telemetry error {telem_err:.3e} > {FW_REL_TOL}"
        return False, details

    rss = _rss_mib()
    details["rss_mib"] = round(rss, 1)
    if rss > MAX_RSS_MIB:
        details["reason"] = f"peak RSS {rss:.1f} MiB > {MAX_RSS_MIB} MiB"
        return False, details

    return True, details


def compute_quantitative_metrics(
    restored: torch.Tensor, rec: Dict[str, Tensor], ref_m: torch.nn.Module
) -> Dict[str, float]:
    R = restored[0].detach().double()
    C = rec["clean"][0].detach().double()
    L = rec["lost"][0]
    V_mask = ~L

    W = _rel_l2_f64(R[L], C[L])
    V = _rel_l2_f64(R[V_mask], C[V_mask])
    D = _rel_l2_f64(R[L][:, 1:] - R[L][:, :-1], C[L][:, 1:] - C[L][:, :-1])

    SR = torch.abs(torch.fft.rfft(R[L], dim=-1, norm="backward"))[:, 8:31]
    SC = torch.abs(torch.fft.rfft(C[L], dim=-1, norm="backward"))[:, 8:31]
    S = _rel_l2_f64(SR, SC)

    b_est, b_ref = [], []
    N = R.shape[1]
    for u, v in BIPOLAR_EDGES:
        for p in range(N):
            if bool(L[u, p].item()) or bool(L[v, p].item()):
                b_est.append(R[u, p] - R[v, p])
                b_ref.append(C[u, p] - C[v, p])
    B = _rel_l2_f64(torch.stack(b_est, dim=0), torch.stack(b_ref, dim=0))

    with torch.no_grad():
        z_est = ref_m(restored)[..., :16]
    Z = _rel_l2_f64(z_est, rec["intact"])
    return {"W": W, "V": V, "D": D, "S": S, "B": B, "Z": Z}


def invoke_recover(cand_m: torch.nn.Module, rec: Dict[str, Tensor], monitor: CallMonitor):
    monitor.reset()
    ret = cand_m.recover(
        rec["raw"].clone(),
        rec["lost"].clone(),
        rec["field"].clone(),
        rec["spectrum"].clone(),
        rec["envelope"].clone(),
        rec["floor"].clone(),
        rec["packet"].clone(),
        float(rec["sigma"]),
    )
    if not (isinstance(ret, tuple) and len(ret) == 2):
        raise TypeError("recover() must return a 2-tuple (restored, telemetry)")
    return ret[0], ret[1]


def main():
    t_start = time.perf_counter()
    torch.set_num_threads(1)

    log_dir = os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier")
    os.makedirs(log_dir, exist_ok=True)
    results_path = os.path.join(log_dir, "results.json")
    reward_path = os.path.join(log_dir, "reward.txt")

    vr = VerifierRecorder()
    regime_summaries: Dict[str, Any] = {}
    pooled_summary: Dict[str, Any] = {}

    try:
        ref_m = build_reference_firmware()
        ref_sd = {k: v.clone() for k, v in ref_m.state_dict().items()}

        recorder_mod, cand_m = check_calibration_and_structure(vr, ref_m)
        if cand_m is not None:
            check_firmware_conformance(vr, cand_m, ref_m)

            monitor = CallMonitor(cand_m)
            try:
                # 1. Hard-only boundary cases (N=2, K=4 and K=40, single survivor & single loss)
                for edge_cfg in build_hard_edge_configs():
                    rec = synthesize_recording(edge_cfg["seed"], edge_cfg, ref_m)
                    try:
                        restored, telemetry = invoke_recover(cand_m, rec, monitor)
                        ok, det = check_hard_invariants(restored, telemetry, rec, ref_m, cand_m, ref_sd, monitor)
                        vr.record("hard_invariants_and_edges", edge_cfg["name"], ok, det)
                    except Exception as exc:
                        vr.record("hard_invariants_and_edges", edge_cfg["name"], False, f"{type(exc).__name__}: {exc}")

                # 2. Five scored regimes (30 total recordings) + save 1st Posterior alpha for repeat check
                regime_cfgs = build_regime_configs()
                repeat_rec = None
                repeat_first_out = None
                regime_means: Dict[str, Dict[str, float]] = {}

                for regime_name in REGIME_ORDER:
                    fam_key = "regime_" + regime_name.lower().replace(" ", "_")
                    cfg = regime_cfgs[regime_name]
                    n_real = int(cfg["n_real"])
                    limits = REGIME_LIMITS[regime_name]
                    sums = {ax: 0.0 for ax in "WVDSBZ"}
                    per_case_metrics = []
                    completed = 0
                    aborted_reason = None

                    for idx in range(n_real):
                        seed = int(cfg["base_seed"]) + idx
                        rec = synthesize_recording(seed, cfg, ref_m)
                        case_name = f"{fam_key}_{idx:02d}"
                        try:
                            restored, telemetry = invoke_recover(cand_m, rec, monitor)
                            ok, det = check_hard_invariants(restored, telemetry, rec, ref_m, cand_m, ref_sd, monitor)
                            if not ok:
                                vr.record(fam_key, case_name, False, det)
                                aborted_reason = f"hard invariant failed at {case_name}: {det.get('reason')}"
                                break
                            met = compute_quantitative_metrics(restored, rec, ref_m)
                            for ax in "WVDSBZ":
                                sums[ax] += met[ax]
                            completed += 1
                            per_case_metrics.append({k: round(v, 6) for k, v in met.items()})
                            vr.record(fam_key, case_name, True, {k: round(v, 6) for k, v in met.items()})

                            if repeat_rec is None:
                                repeat_rec = rec
                                repeat_first_out = (restored.detach().clone(), telemetry.detach().clone())

                            # Early stop if partial sum / n_real already exceeds any regime limit
                            exceeded = [
                                f"{ax}:{sums[ax] / n_real:.4f}>{limits[ax]:.4f}"
                                for ax in "WVDSBZ"
                                if (sums[ax] / n_real) > limits[ax]
                            ]
                            if exceeded:
                                aborted_reason = "early_stop_limit_exceeded: " + ", ".join(exceeded)
                                break
                        except Exception as exc:
                            vr.record(fam_key, case_name, False, f"{type(exc).__name__}: {exc}")
                            aborted_reason = f"exception at {case_name}: {exc}"
                            break

                    if completed == n_real and aborted_reason is None:
                        means = {ax: sums[ax] / n_real for ax in "WVDSBZ"}
                        regime_means[regime_name] = means
                        sla_ok = all(means[ax] <= limits[ax] for ax in "WVDSBZ")
                        headroom = {ax: round((1.0 - means[ax] / limits[ax]) * 100.0, 2) for ax in "WVDSBZ"}
                        regime_summaries[regime_name] = {
                            "completed": completed,
                            "total": n_real,
                            "means": {k: round(v, 6) for k, v in means.items()},
                            "limits": limits,
                            "headroom_pct": headroom,
                            "pass": sla_ok,
                        }
                        vr.record(fam_key, f"{fam_key}_sla", sla_ok, regime_summaries[regime_name])
                    else:
                        partial_lb = {ax: round(sums[ax] / n_real, 6) for ax in "WVDSBZ"}
                        regime_summaries[regime_name] = {
                            "completed": completed,
                            "total": n_real,
                            "partial_lower_bound": partial_lb,
                            "limits": limits,
                            "aborted": aborted_reason,
                            "pass": False,
                        }
                        vr.record(fam_key, f"{fam_key}_sla", False, regime_summaries[regime_name])

                # 3. Repeat consistency check after intervening recordings
                if repeat_rec is not None and repeat_first_out is not None:
                    try:
                        r2, t2 = invoke_recover(cand_m, repeat_rec, monitor)
                        ok_h, det_h = check_hard_invariants(r2, t2, repeat_rec, ref_m, cand_m, ref_sd, monitor)
                        err_r = _rel_l2_f64(r2, repeat_first_out[0])
                        err_t = _rel_l2_f64(t2, repeat_first_out[1])
                        rep_ok = ok_h and (err_r <= REPEAT_TOL) and (err_t <= REPEAT_TOL)
                        vr.record(
                            "hard_invariants_and_edges",
                            "repeat_after_intervening",
                            rep_ok,
                            {"hard_ok": ok_h, "restored_rel_err": err_r, "telemetry_rel_err": err_t},
                        )
                    except Exception as exc:
                        vr.record("hard_invariants_and_edges", "repeat_after_intervening", False, f"{type(exc).__name__}: {exc}")
                else:
                    vr.record("hard_invariants_and_edges", "repeat_after_intervening", False, "no baseline recording succeeded")

                # 4. Pooled SLA across all 5 regime means
                if len(regime_means) == len(REGIME_ORDER):
                    p_means = {
                        ax: sum(regime_means[rn][ax] for rn in REGIME_ORDER) / len(REGIME_ORDER)
                        for ax in "WVDSBZ"
                    }
                    p_ok = all(p_means[ax] <= POOLED_LIMITS[ax] for ax in "WVDSBZ")
                    p_hr = {ax: round((1.0 - p_means[ax] / POOLED_LIMITS[ax]) * 100.0, 2) for ax in "WVDSBZ"}
                    pooled_summary = {
                        "means": {k: round(v, 6) for k, v in p_means.items()},
                        "limits": POOLED_LIMITS,
                        "headroom_pct": p_hr,
                        "pass": p_ok,
                    }
                    vr.record("pooled_sla", "pooled_five_regime_mean", p_ok, pooled_summary)
                else:
                    pooled_summary = {"pass": False, "reason": f"only {len(regime_means)}/5 regimes completed"}
                    vr.record("pooled_sla", "pooled_five_regime_mean", False, pooled_summary)
            finally:
                monitor.close()

        # Final peak RSS check
        peak_rss = _rss_mib()
        vr.record("hard_invariants_and_edges", "peak_rss_budget", peak_rss <= MAX_RSS_MIB, {"peak_rss_mib": round(peak_rss, 2)})

    except Exception as exc:
        vr.record("verifier_runtime", "unhandled_exception", False, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")

    total = len(vr.cases)
    n_pass = sum(1 for c in vr.cases if c["pass"])
    n_fail = total - n_pass
    all_required_fams = [
        "calibration_and_structure",
        "firmware_conformance",
        "hard_invariants_and_edges",
        "regime_posterior_alpha",
        "regime_bilateral_burst",
        "regime_staggered_spindles",
        "regime_migrating_multiband",
        "regime_chain_surge",
        "pooled_sla",
    ]
    all_fams_present = all(f in vr.families and vr.families[f]["ok"] for f in all_required_fams)
    reward = 1.0 if (total > 0 and n_fail == 0 and all_fams_present) else 0.0

    payload = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "peak_rss_mib": round(_rss_mib(), 2),
        "families": vr.families,
        "regimes": regime_summaries,
        "pooled": pooled_summary,
        "cases": vr.cases,
    }
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    with open(reward_path, "w", encoding="utf-8") as fh:
        fh.write(f"{reward:.1f}\n")


if __name__ == "__main__":
    main()
