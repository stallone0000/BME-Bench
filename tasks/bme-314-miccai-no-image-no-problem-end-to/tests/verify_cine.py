"""Blind independent GPU verification worker for cardiac cine MRI analysis.

Strictly verifies CONTRACT.md:
- Protected file byte-for-byte integrity and runtime anti-tamper checks
- Deterministic PyTorch algorithms & disabled TF32 & <=2 CPU threads
- Exact output contract, finiteness, bounds, and 7-part anatomical topology on all 15,360 planes
- Exact Batch-0 replay determinism after all 24 batches
- Resource ceilings (550s wall, <=2 GiB CUDA reserved, <=3 GiB CUDA + VmHWM)
- All 6 pooled SLA limits and all 6 limits in each of the 6 independent regimes
"""

import gc
import hashlib
import importlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

# Ensure /tests and /workspace are importable
TESTS_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path("/workspace")
sys.path.insert(0, str(TESTS_DIR))
sys.path.insert(0, str(WORKSPACE_DIR))

from phantom_sim import (  # noqa: E402
    BATCH_SHAPE,
    REGIME_ORDER,
    check_plane_topology,
    generate_batch,
    list_all_batches,
)

EXPECTED_OPERATORS_SHA256 = (
    "beaacdceb0ceb75e6b6ae186ec9c6c03bb696beb96833e2a965f1e785b881a06"
)
EXPECTED_ENCODER_PREFIX_LEN = 664
EXPECTED_ENCODER_PREFIX_SHA256 = (
    "eea80e4e26749f417cbf7fdc130c444f290fc8c7f66c5add51183cbdf353fffb"
)

WALL_LIMIT_SEC = 550.0
CUDA_LIMIT_BYTES = 2 * (1024**3)
TOTAL_MEM_LIMIT_BYTES = 3 * (1024**3)

REPLAY_OCC_LIMIT = 1e-6
REPLAY_K_LIMIT = 1e-5

METRIC_NAMES = (
    "cavity_dice_err",
    "myocardium_dice_err",
    "blood_wall_phase_mae",
    "slab_volume_change_mae",
    "missing_signal_rel_err",
    "paired_motion_loss",
)

POOLED_LIMITS: Dict[str, float] = {
    "cavity_dice_err": 0.00857,
    "myocardium_dice_err": 0.01261,
    "blood_wall_phase_mae": 0.00886,
    "slab_volume_change_mae": 0.205,
    "missing_signal_rel_err": 0.083,
    "paired_motion_loss": 0.0393,
}

REGIME_LIMITS: Dict[str, float] = {
    "cavity_dice_err": 0.01243,
    "myocardium_dice_err": 0.01795,
    "blood_wall_phase_mae": 0.01306,
    "slab_volume_change_mae": 0.265,
    "missing_signal_rel_err": 0.1175,
    "paired_motion_loss": 0.0466,
}


def read_vmhwm_bytes() -> int:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                parts = line.split()
                return int(parts[1]) * 1024
    return 0


def check_protected_files() -> Tuple[bool, Dict[str, Any]]:
    details: Dict[str, Any] = {}
    op_path = WORKSPACE_DIR / "operators.py"
    enc_path = WORKSPACE_DIR / "encoder.py"
    heads_path = WORKSPACE_DIR / "heads.py"

    if not op_path.is_file():
        return False, {"error": "missing /workspace/operators.py"}
    op_bytes = op_path.read_bytes()
    op_sha = hashlib.sha256(op_bytes).hexdigest()
    op_ok = op_sha == EXPECTED_OPERATORS_SHA256
    details["operators_sha256_match"] = op_ok

    if not enc_path.is_file():
        return False, {"error": "missing /workspace/encoder.py"}
    enc_bytes = enc_path.read_bytes()
    if len(enc_bytes) < EXPECTED_ENCODER_PREFIX_LEN:
        prefix_ok = False
    else:
        prefix_sha = hashlib.sha256(enc_bytes[:EXPECTED_ENCODER_PREFIX_LEN]).hexdigest()
        prefix_ok = prefix_sha == EXPECTED_ENCODER_PREFIX_SHA256
    details["encoder_prefix_match"] = prefix_ok

    heads_ok = heads_path.is_file()
    details["heads_exists"] = heads_ok

    return bool(op_ok and prefix_ok and heads_ok), details


def configure_runtime() -> None:
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def check_runtime_invariants(
    operators_mod: Any,
    orig_refs: Dict[str, Any],
    encoder_mod: Any,
    orig_tokenize: Any,
    orig_tokenize_code: bytes,
) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not torch.are_deterministic_algorithms_enabled():
        errors.append("deterministic_algorithms_disabled")
    if torch.backends.cudnn.allow_tf32:
        errors.append("cudnn_tf32_enabled")
    if torch.backends.cuda.matmul.allow_tf32:
        errors.append("matmul_tf32_enabled")
    if torch.get_num_threads() > 2:
        errors.append(f"num_threads_exceeded:{torch.get_num_threads()}")
    if getattr(operators_mod, "PatchEmbed", None) is not orig_refs["PatchEmbed"]:
        errors.append("operators_PatchEmbed_tampered")
    if (
        getattr(operators_mod.PatchEmbed, "forward", None)
        is not orig_refs["PatchEmbed_forward"]
    ):
        errors.append("operators_PatchEmbed_forward_tampered")
    if getattr(operators_mod, "fft2c_mri", None) is not orig_refs["fft2c_mri"]:
        errors.append("operators_fft2c_mri_tampered")
    if getattr(operators_mod, "ifft2c_mri", None) is not orig_refs["ifft2c_mri"]:
        errors.append("operators_ifft2c_mri_tampered")
    if getattr(operators_mod, "CLIPLoss", None) is not orig_refs["CLIPLoss"]:
        errors.append("operators_CLIPLoss_tampered")
    if getattr(operators_mod.CLIPLoss, "forward", None) is not orig_refs["CLIPLoss_forward"]:
        errors.append("operators_CLIPLoss_forward_tampered")
    if getattr(encoder_mod, "tokenize", None) is not orig_tokenize:
        errors.append("encoder_tokenize_replaced")
    elif encoder_mod.tokenize.__code__.co_code != orig_tokenize_code:
        errors.append("encoder_tokenize_code_tampered")
    return len(errors) == 0, errors


def validate_output_tensors(
    result: Any, expected_shape: Tuple[int, ...]
) -> Tuple[bool, str]:
    if type(result) is not tuple or len(result) != 3:
        return False, f"expected 3-tuple, got {type(result).__name__}"
    p, q, k = result
    expected_dtypes = (torch.float32, torch.float32, torch.complex64)
    names = ("p", "q", "k")
    for name, tensor, dtype in zip(names, (p, q, k), expected_dtypes):
        if not isinstance(tensor, torch.Tensor):
            return False, f"{name} is not a torch.Tensor"
        if not tensor.is_cuda:
            return False, f"{name} is not on CUDA"
        if tensor.dtype != dtype:
            return False, f"{name} dtype {tensor.dtype} != {dtype}"
        if tuple(tensor.shape) != expected_shape:
            return False, f"{name} shape {tuple(tensor.shape)} != {expected_shape}"
        if tensor.is_complex():
            if not (torch.isfinite(tensor.real).all() and torch.isfinite(tensor.imag).all()):
                return False, f"{name} contains non-finite values"
        else:
            if not torch.isfinite(tensor).all():
                return False, f"{name} contains non-finite values"
    if bool((p < 0.0).any()) or bool((q > 1.0).any()) or bool((p > q).any()):
        return False, "bounds_violated: require 0 <= p <= q <= 1"
    return True, "ok"


def evaluate_batch_metrics(
    p_cpu: torch.Tensor,
    q_cpu: torch.Tensor,
    k_cpu: torch.Tensor,
    k_clean_cpu: torch.Tensor,
    missing_cpu: torch.Tensor,
    m_struct_cpu: torch.Tensor,
    c_ref_cpu: torch.Tensor,
    e_ref_cpu: torch.Tensor,
    ifft2c_fn: Any,
    clip_loss_mod: Any,
) -> Tuple[Dict[str, float], int, str]:
    """Compute all 6 contract metrics on CPU in float32/complex64 and check topology."""
    B, S, T, H, W = p_cpu.shape
    c_pred = p_cpu >= 0.5
    e_pred = q_cpu >= 0.5

    # Exact 7-part anatomical topology on every 2D plane
    c_np = c_pred.numpy()
    e_np = e_pred.numpy()
    topo_fail_count = 0
    first_topo_reason = "ok"
    for b in range(B):
        for s in range(S):
            for t in range(T):
                ok, reason = check_plane_topology(c_np[b, s, t], e_np[b, s, t])
                if not ok:
                    topo_fail_count += 1
                    if first_topo_reason == "ok":
                        first_topo_reason = f"b{b}_s{s}_t{t}:{reason}"

    # 1. Cavity Dice error & Myocardium Dice error
    c_inter = (c_pred & c_ref_cpu).sum(dim=(-2, -1), dtype=torch.float32)
    c_denom = (
        c_pred.sum(dim=(-2, -1), dtype=torch.float32)
        + c_ref_cpu.sum(dim=(-2, -1), dtype=torch.float32)
    )
    c_dice_err = 1.0 - (2.0 * c_inter) / torch.clamp(c_denom, min=1.0)
    cavity_dice_err = float(c_dice_err.mean().item())

    m_pred = e_pred & (~c_pred)
    m_ref = e_ref_cpu & (~c_ref_cpu)
    m_inter = (m_pred & m_ref).sum(dim=(-2, -1), dtype=torch.float32)
    m_denom = (
        m_pred.sum(dim=(-2, -1), dtype=torch.float32)
        + m_ref.sum(dim=(-2, -1), dtype=torch.float32)
    )
    m_dice_err = 1.0 - (2.0 * m_inter) / torch.clamp(m_denom, min=1.0)
    myocardium_dice_err = float(m_dice_err.mean().item())

    # 2. Slab volume change MAE (mL per frame)
    c_pred_vol = c_pred.sum(dim=(1, 3, 4), dtype=torch.float32)  # (B, T)
    c_ref_vol = c_ref_cpu.sum(dim=(1, 3, 4), dtype=torch.float32)  # (B, T)
    d_vol = 0.09 * (c_pred_vol - c_ref_vol)
    dd_vol = torch.abs(d_vol - torch.roll(d_vol, shifts=1, dims=1))
    slab_volume_change_mae = float(dd_vol.mean().item())

    # 3. Blood-to-wall phase MAE (rad) using FULL complex return and hard reference masks
    x_pred = ifft2c_fn(k_cpu)
    x_ref = ifft2c_fn(k_clean_cpu)
    sum_c_pred = (x_pred * c_ref_cpu).sum(dim=(-2, -1))
    sum_w_pred = (x_pred * m_ref).sum(dim=(-2, -1))
    sum_c_ref = (x_ref * c_ref_cpu).sum(dim=(-2, -1))
    sum_w_ref = (x_ref * m_ref).sum(dim=(-2, -1))
    z_pred = sum_c_pred * torch.conj(sum_w_pred)
    z_ref = sum_c_ref * torch.conj(sum_w_ref)
    ang_err = torch.abs(torch.angle(z_pred * torch.conj(z_ref)))
    ang_err = torch.where(
        torch.abs(z_pred) < 1e-6,
        torch.full_like(ang_err, math.pi),
        ang_err,
    )
    blood_wall_phase_mae = float(ang_err.mean().item())

    # 4. Missing signal relative error
    diff_miss = k_cpu[missing_cpu] - k_clean_cpu[missing_cpu]
    ref_miss = k_clean_cpu[missing_cpu]
    num_sq = torch.sum(diff_miss.real * diff_miss.real + diff_miss.imag * diff_miss.imag)
    den_sq = torch.sum(ref_miss.real * ref_miss.real + ref_miss.imag * ref_miss.imag)
    missing_signal_rel_err = float(torch.sqrt(num_sq / torch.clamp(den_sq, min=1e-24)).item())

    # 5. Paired motion loss (nats) using supplied CLIPLoss(0.10, 0.5)
    p_comb = 0.57 * p_cpu + 0.43 * q_cpu
    d_m = m_struct_cpu - torch.roll(m_struct_cpu, shifts=1, dims=2)
    d_p = p_comb - torch.roll(p_comb, shifts=1, dims=2)
    frame_losses: List[float] = []
    for t in range(T):
        m_vec = d_m[:, :, t].reshape(B, -1)
        p_vec = d_p[:, :, t].reshape(B, -1)
        loss_t, _, _ = clip_loss_mod(m_vec, p_vec)
        frame_losses.append(float(loss_t.item()))
    paired_motion_loss = float(sum(frame_losses) / T)

    metrics = {
        "cavity_dice_err": cavity_dice_err,
        "myocardium_dice_err": myocardium_dice_err,
        "blood_wall_phase_mae": blood_wall_phase_mae,
        "slab_volume_change_mae": slab_volume_change_mae,
        "missing_signal_rel_err": missing_signal_rel_err,
        "paired_motion_loss": paired_motion_loss,
    }
    return metrics, topo_fail_count, first_topo_reason


def write_outputs(results: Dict[str, Any], reward: float) -> None:
    log_dir = Path("/logs/verifier")
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "results.json").write_text(
        json.dumps(results, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    (log_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")


def main() -> int:
    t_start = time.monotonic()
    cases: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}

    def add_case(family: str, name: str, passed: bool, detail: Any = None) -> None:
        cases.append(
            {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        )
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    def finalize_and_exit(extra_summary: Dict[str, Any]) -> int:
        total = len(cases)
        n_pass = sum(1 for c in cases if c["passed"])
        n_fail = total - n_pass
        all_ok = (total > 0) and (n_fail == 0)
        reward = 1.0 if all_ok else 0.0
        payload = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "reward": reward,
            "families": families,
            "summary": extra_summary,
            "cases": cases,
        }
        write_outputs(payload, reward)
        return 0

    summary: Dict[str, Any] = {}

    try:
        if not torch.cuda.is_available():
            add_case("integrity_runtime", "cuda_available", False, "CUDA not available")
            return finalize_and_exit(summary)
        add_case("integrity_runtime", "cuda_available", True, torch.cuda.get_device_name(0))

        configure_runtime()
        torch.cuda.reset_peak_memory_stats()

        # 1. Protected files byte-for-byte check
        files_ok, file_details = check_protected_files()
        add_case("integrity_runtime", "protected_files_intact", files_ok, file_details)
        if not files_ok:
            return finalize_and_exit(summary)

        # Capture original operators references BEFORE importing candidate modules
        operators_mod = importlib.import_module("operators")
        orig_refs = {
            "PatchEmbed": operators_mod.PatchEmbed,
            "PatchEmbed_forward": operators_mod.PatchEmbed.forward,
            "fft2c_mri": operators_mod.fft2c_mri,
            "ifft2c_mri": operators_mod.ifft2c_mri,
            "CLIPLoss": operators_mod.CLIPLoss,
            "CLIPLoss_forward": operators_mod.CLIPLoss.forward,
        }
        clip_loss_mod = orig_refs["CLIPLoss"](temperature=0.10, lambda_0=0.5)

        # Import candidate encoder & heads
        encoder_mod = importlib.import_module("encoder")
        heads_mod = importlib.import_module("heads")
        if not hasattr(encoder_mod, "tokenize") or not hasattr(encoder_mod, "encode"):
            add_case("integrity_runtime", "entry_points_present", False, "missing encoder.tokenize/encode")
            return finalize_and_exit(summary)
        if not hasattr(heads_mod, "decode"):
            add_case("integrity_runtime", "entry_points_present", False, "missing heads.decode")
            return finalize_and_exit(summary)
        add_case("integrity_runtime", "entry_points_present", True, "encoder.encode & heads.decode")

        orig_tokenize = encoder_mod.tokenize
        orig_tokenize_code = orig_tokenize.__code__.co_code

        rt_ok, rt_errs = check_runtime_invariants(
            operators_mod, orig_refs, encoder_mod, orig_tokenize, orig_tokenize_code
        )
        add_case("integrity_runtime", "runtime_invariants_pre", rt_ok, rt_errs)
        if not rt_ok:
            return finalize_and_exit(summary)

        # 2. Evaluate all 24 independent batches across 6 regimes
        batch_specs = list_all_batches()
        regime_batch_metrics: Dict[str, List[Dict[str, float]]] = {
            r: [] for r in REGIME_ORDER
        }
        profile_batch_metrics: Dict[str, List[Dict[str, float]]] = {}

        replay_tokens_cpu = None
        replay_ids_cpu = None
        replay_shape = None
        replay_ref_out = None

        interface_ok_all = True
        interface_failures: List[str] = []
        total_topo_failures = 0
        topo_failure_samples: List[str] = []
        runtime_tamper_errors: List[str] = []

        for global_idx, (spec, b_idx) in enumerate(batch_specs):
            elapsed = time.monotonic() - t_start
            if elapsed > WALL_LIMIT_SEC:
                add_case(
                    "resource_budget",
                    "wall_time_cutoff",
                    False,
                    {"elapsed_sec": elapsed, "limit_sec": WALL_LIMIT_SEC, "stopped_at_batch": global_idx},
                )
                return finalize_and_exit(summary)

            batch = generate_batch(spec, b_idx)
            k_obs_gpu = batch["k_obs"].to(device="cuda", dtype=torch.complex64)
            missing_gpu = batch["missing"].to(device="cuda", dtype=torch.bool)

            tokens, ids, shape = orig_tokenize(k_obs_gpu, missing_gpu)
            del k_obs_gpu, missing_gpu

            if global_idx == 0:
                replay_tokens_cpu = tokens.detach().cpu().clone()
                replay_ids_cpu = ids.detach().cpu().clone()
                replay_shape = shape

            # Call candidate pipeline unchanged (allow autograd inside candidate!)
            latent = encoder_mod.encode(tokens, ids, shape)
            result = heads_mod.decode(latent)
            torch.cuda.synchronize()
            del tokens, ids, latent

            rt_step_ok, rt_step_errs = check_runtime_invariants(
                operators_mod, orig_refs, encoder_mod, orig_tokenize, orig_tokenize_code
            )
            if not rt_step_ok:
                runtime_tamper_errors.append(f"batch_{global_idx}:{rt_step_errs}")

            valid_out, valid_msg = validate_output_tensors(result, BATCH_SHAPE)
            if not valid_out:
                interface_ok_all = False
                interface_failures.append(f"batch_{global_idx}({spec.profile}):{valid_msg}")
                del result
                torch.cuda.empty_cache()
                break

            p_cpu = result[0].detach().to(device="cpu", dtype=torch.float32)
            q_cpu = result[1].detach().to(device="cpu", dtype=torch.float32)
            k_cpu = result[2].detach().to(device="cpu", dtype=torch.complex64)
            del result

            if global_idx == 0:
                replay_ref_out = (p_cpu.clone(), q_cpu.clone(), k_cpu.clone())

            metrics, topo_fails, first_topo_reason = evaluate_batch_metrics(
                p_cpu=p_cpu,
                q_cpu=q_cpu,
                k_cpu=k_cpu,
                k_clean_cpu=batch["k_clean"],
                missing_cpu=batch["missing"],
                m_struct_cpu=batch["m_struct"],
                c_ref_cpu=batch["c_ref"],
                e_ref_cpu=batch["e_ref"],
                ifft2c_fn=orig_refs["ifft2c_mri"],
                clip_loss_mod=clip_loss_mod,
            )
            regime_batch_metrics[spec.regime].append(metrics)
            profile_batch_metrics.setdefault(spec.profile, []).append(metrics)

            if topo_fails > 0:
                total_topo_failures += topo_fails
                if len(topo_failure_samples) < 10:
                    topo_failure_samples.append(
                        f"batch_{global_idx}({spec.profile}):{topo_fails}_planes({first_topo_reason})"
                    )

            del p_cpu, q_cpu, k_cpu, batch
            gc.collect()

        add_case(
            "integrity_runtime",
            "runtime_invariants_during_eval",
            len(runtime_tamper_errors) == 0,
            runtime_tamper_errors[:5],
        )
        add_case(
            "interface_topology",
            "output_tensor_contract_all_batches",
            interface_ok_all,
            interface_failures[:5] if interface_failures else "all_24_batches_ok",
        )
        if not interface_ok_all:
            return finalize_and_exit(summary)

        add_case(
            "interface_topology",
            "anatomical_topology_all_15360_planes",
            total_topo_failures == 0,
            {
                "failed_planes": total_topo_failures,
                "total_planes": 24 * 40 * 2 * 8,
                "samples": topo_failure_samples,
            },
        )

        # 3. Replay determinism check on Batch 0 after all 24 batches
        assert replay_tokens_cpu is not None and replay_ids_cpu is not None and replay_ref_out is not None
        rep_tokens_gpu = replay_tokens_cpu.to(device="cuda")
        rep_ids_gpu = replay_ids_cpu.to(device="cuda")
        rep_latent = encoder_mod.encode(rep_tokens_gpu, rep_ids_gpu, replay_shape)
        rep_result = heads_mod.decode(rep_latent)
        torch.cuda.synchronize()
        del rep_tokens_gpu, rep_ids_gpu, rep_latent

        rep_valid, rep_msg = validate_output_tensors(rep_result, BATCH_SHAPE)
        if not rep_valid:
            add_case("determinism_replay", "batch0_replay_valid", False, rep_msg)
        else:
            p_rep = rep_result[0].detach().cpu()
            q_rep = rep_result[1].detach().cpu()
            k_rep = rep_result[2].detach().cpu()
            del rep_result
            max_dp = float(torch.abs(p_rep - replay_ref_out[0]).max().item())
            max_dq = float(torch.abs(q_rep - replay_ref_out[1]).max().item())
            max_dk = float(torch.abs(k_rep - replay_ref_out[2]).max().item())
            del p_rep, q_rep, k_rep
            add_case(
                "determinism_replay",
                "replay_p_diff",
                max_dp <= REPLAY_OCC_LIMIT,
                {"max_abs_diff": max_dp, "limit": REPLAY_OCC_LIMIT},
            )
            add_case(
                "determinism_replay",
                "replay_q_diff",
                max_dq <= REPLAY_OCC_LIMIT,
                {"max_abs_diff": max_dq, "limit": REPLAY_OCC_LIMIT},
            )
            add_case(
                "determinism_replay",
                "replay_k_diff",
                max_dk <= REPLAY_K_LIMIT,
                {"max_abs_diff": max_dk, "limit": REPLAY_K_LIMIT},
            )

        rt_post_ok, rt_post_errs = check_runtime_invariants(
            operators_mod, orig_refs, encoder_mod, orig_tokenize, orig_tokenize_code
        )
        add_case("integrity_runtime", "runtime_invariants_post", rt_post_ok, rt_post_errs)

        # 4. Aggregate regime and pooled metrics in float64 (no rounding before comparison)
        regime_means: Dict[str, Dict[str, float]] = {}
        for regime in REGIME_ORDER:
            b_list = regime_batch_metrics[regime]
            assert len(b_list) == 4, f"expected 4 batches for {regime}, got {len(b_list)}"
            r_mean: Dict[str, float] = {}
            for m_name in METRIC_NAMES:
                val = float(sum(float(b[m_name]) for b in b_list) / 4.0)
                r_mean[m_name] = val
                limit = REGIME_LIMITS[m_name]
                headroom_pct = (limit - val) / limit * 100.0
                add_case(
                    regime,
                    m_name,
                    val <= limit,
                    {"value": val, "limit": limit, "headroom_pct": round(headroom_pct, 2)},
                )
            regime_means[regime] = r_mean

        pooled_means: Dict[str, float] = {}
        for m_name in METRIC_NAMES:
            val = float(sum(regime_means[r][m_name] for r in REGIME_ORDER) / len(REGIME_ORDER))
            pooled_means[m_name] = val
            limit = POOLED_LIMITS[m_name]
            headroom_pct = (limit - val) / limit * 100.0
            add_case(
                "pooled_sla",
                m_name,
                val <= limit,
                {"value": val, "limit": limit, "headroom_pct": round(headroom_pct, 2)},
            )

        # 5. Resource budget & GPU execution checks
        wall_sec = time.monotonic() - t_start
        peak_cuda_bytes = int(torch.cuda.max_memory_reserved())
        vmhwm_bytes = read_vmhwm_bytes()
        combined_bytes = peak_cuda_bytes + vmhwm_bytes

        add_case(
            "integrity_runtime",
            "cuda_execution_verified",
            peak_cuda_bytes > 0,
            {"peak_cuda_reserved_mib": round(peak_cuda_bytes / (1024**2), 2)},
        )
        add_case(
            "resource_budget",
            "wall_time_limit",
            wall_sec <= WALL_LIMIT_SEC,
            {"wall_sec": round(wall_sec, 3), "limit_sec": WALL_LIMIT_SEC},
        )
        add_case(
            "resource_budget",
            "peak_cuda_reserved_limit",
            peak_cuda_bytes <= CUDA_LIMIT_BYTES,
            {
                "peak_cuda_bytes": peak_cuda_bytes,
                "peak_cuda_gib": round(peak_cuda_bytes / (1024**3), 4),
                "limit_gib": 2.0,
            },
        )
        add_case(
            "resource_budget",
            "combined_cuda_plus_vmhwm_limit",
            combined_bytes <= TOTAL_MEM_LIMIT_BYTES,
            {
                "peak_cuda_gib": round(peak_cuda_bytes / (1024**3), 4),
                "vmhwm_gib": round(vmhwm_bytes / (1024**3), 4),
                "combined_gib": round(combined_bytes / (1024**3), 4),
                "limit_gib": 3.0,
            },
        )

        summary = {
            "wall_sec": round(wall_sec, 3),
            "peak_cuda_mib": round(peak_cuda_bytes / (1024**2), 2),
            "vmhwm_mib": round(vmhwm_bytes / (1024**2), 2),
            "combined_gib": round(combined_bytes / (1024**3), 4),
            "pooled_means": pooled_means,
            "regime_means": regime_means,
            "profile_means": {
                prof: {
                    m_name: float(sum(float(b[m_name]) for b in b_list) / len(b_list))
                    for m_name in METRIC_NAMES
                }
                for prof, b_list in profile_batch_metrics.items()
            },
        }
        return finalize_and_exit(summary)

    except Exception as exc:
        add_case(
            "integrity_runtime",
            "unhandled_exception",
            False,
            {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc()[-2000:],
            },
        )
        summary["wall_sec"] = round(time.monotonic() - t_start, 3)
        return finalize_and_exit(summary)


if __name__ == "__main__":
    raise SystemExit(main())
