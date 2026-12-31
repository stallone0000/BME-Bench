"""Independent single-process GPU verifier for joint short-axis cine analysis."""

import argparse
import hashlib
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["TORCH_NUM_THREADS"] = "2"

import numpy as np
from scipy.ndimage import label as cc_label
import torch

WORKSPACE = Path("/workspace")
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

EXPECTED_OPERATORS_SHA256 = (
    "beaacdceb0ceb75e6b6ae186ec9c6c03bb696beb96833e2a965f1e785b881a06"
)
EXPECTED_ENCODER_PREFIX_LEN = 664
EXPECTED_ENCODER_PREFIX_SHA256 = (
    "eea80e4e26749f417cbf7fdc130c444f290fc8c7f66c5add51183cbdf353fffb"
)

POOLED_LIMITS = {
    "cavity_dice_err": 0.00857,
    "myo_dice_err": 0.01261,
    "phase_mae_rad": 0.00886,
    "dvol_mae_ml": 0.205,
    "k_rel_err": 0.083,
    "motion_loss_nats": 0.0393,
}

REGIME_LIMITS = {
    "cavity_dice_err": 0.01210,
    "myo_dice_err": 0.01795,
    "phase_mae_rad": 0.01280,
    "dvol_mae_ml": 0.265,
    "k_rel_err": 0.114,
    "motion_loss_nats": 0.0455,
}

MAX_GPU_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
MAX_TOTAL_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB
MAX_WALL_SEC = 550.0
STRUCT_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)


def get_vm_hwm_bytes() -> int:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def check_static_integrity() -> list[str]:
    errors: list[str] = []
    op_path = WORKSPACE / "operators.py"
    enc_path = WORKSPACE / "encoder.py"
    heads_path = WORKSPACE / "heads.py"

    for p in (op_path, enc_path, heads_path):
        if not p.is_file():
            errors.append(f"missing_file:{p.name}")
    if errors:
        return errors

    op_hash = hashlib.sha256(op_path.read_bytes()).hexdigest()
    if op_hash != EXPECTED_OPERATORS_SHA256:
        errors.append(f"operators_py_modified:got={op_hash}")

    enc_bytes = enc_path.read_bytes()
    if len(enc_bytes) < EXPECTED_ENCODER_PREFIX_LEN:
        errors.append("encoder_prefix_truncated")
    else:
        pref_hash = hashlib.sha256(enc_bytes[:EXPECTED_ENCODER_PREFIX_LEN]).hexdigest()
        if pref_hash != EXPECTED_ENCODER_PREFIX_SHA256:
            errors.append(f"encoder_prefix_modified:got={pref_hash}")

    return errors


def check_runtime_integrity(operators_mod, encoder_mod, snapshot) -> list[str]:
    errors: list[str] = []
    if operators_mod.PatchEmbed is not snapshot["PatchEmbed"]:
        errors.append("runtime_patch_PatchEmbed")
    if operators_mod.PatchEmbed.forward is not snapshot["PatchEmbed_forward"]:
        errors.append("runtime_patch_PatchEmbed_forward")
    if operators_mod.fft2c_mri is not snapshot["fft2c_mri"]:
        errors.append("runtime_patch_fft2c_mri")
    if operators_mod.ifft2c_mri is not snapshot["ifft2c_mri"]:
        errors.append("runtime_patch_ifft2c_mri")
    if (operators_mod.CLIPLoss is not snapshot["CLIPLoss"] or
            operators_mod.CLIPLoss.forward is not snapshot["loss_forward"]):
        errors.append("runtime_patch_CLIPLoss")
    if encoder_mod.tokenize is not snapshot["tokenize"]:
        errors.append("runtime_patch_tokenize")
    if operators_mod.fft2c_mri.__code__ is not snapshot["fft2c_code"]:
        errors.append("runtime_code_fft2c_mri")
    if operators_mod.ifft2c_mri.__code__ is not snapshot["ifft2c_code"]:
        errors.append("runtime_code_ifft2c_mri")
    if encoder_mod.tokenize.__code__ is not snapshot["tokenize_code"]:
        errors.append("runtime_code_tokenize")
    if (operators_mod.CLIPLoss.forward.__code__ is not snapshot["loss_code"]
            or operators_mod.PatchEmbed.forward.__code__ is not snapshot["patch_code"]
            or encoder_mod.tokenize.__wrapped__.__code__ is not snapshot["inner_code"]):
        errors.append("modified_kernel_code")
    if not torch.are_deterministic_algorithms_enabled():
        errors.append("determinism_disabled_by_candidate")
    if torch.backends.cudnn.allow_tf32:
        errors.append("cudnn_tf32_enabled_by_candidate")
    if torch.backends.cuda.matmul.allow_tf32:
        errors.append("matmul_tf32_enabled_by_candidate")
    if torch.get_num_threads() > 2:
        errors.append(f"cpu_threads_exceeded:{torch.get_num_threads()}")
    return errors


def check_output_schema(result, expected_shape) -> tuple[bool, str]:
    if type(result) is not tuple or len(result) != 3:
        return False, f"expected_3_tuple:got={type(result).__name__}"
    p, q, k = result
    specs = (
        ("p", p, torch.float32),
        ("q", q, torch.float32),
        ("k", k, torch.complex64),
    )
    for name, tensor, dtype in specs:
        if not isinstance(tensor, torch.Tensor):
            return False, f"{name}_not_tensor"
        if tensor.layout != torch.strided or tensor.is_sparse:
            return False, f"{name}_not_dense"
        if not tensor.is_cuda:
            return False, f"{name}_not_cuda"
        if tensor.dtype != dtype:
            return False, f"{name}_wrong_dtype:{tensor.dtype}"
        if tuple(tensor.shape) != expected_shape:
            return False, f"{name}_wrong_shape:{tuple(tensor.shape)}"
        if dtype == torch.complex64:
            if not (torch.isfinite(tensor.real).all().item() and torch.isfinite(tensor.imag).all().item()):
                return False, f"{name}_non_finite"
        else:
            if not torch.isfinite(tensor).all().item():
                return False, f"{name}_non_finite"
    if not bool((p >= 0.0).all().item()):
        return False, "p_below_zero"
    if not bool((q <= 1.0).all().item()):
        return False, "q_above_one"
    if not bool((p <= q).all().item()):
        return False, "p_exceeds_q"
    return True, "ok"


def check_batch_topology(c_np: np.ndarray, e_np: np.ndarray) -> tuple[bool, dict]:
    """Verify exact anatomical topology on every (b, s, t) 2D plane."""
    B, S, T, H, W = c_np.shape
    c_flat = c_np.reshape(-1, H, W)
    e_flat = e_np.reshape(-1, H, W)
    n_planes = c_flat.shape[0]

    empty_c = int((c_flat.sum(axis=(1, 2)) == 0).sum())
    empty_e = int((e_flat.sum(axis=(1, 2)) == 0).sum())

    border_c = int(
        (
            c_flat[:, 0, :].any(axis=1)
            | c_flat[:, -1, :].any(axis=1)
            | c_flat[:, :, 0].any(axis=1)
            | c_flat[:, :, -1].any(axis=1)
        ).sum()
    )
    border_e = int(
        (
            e_flat[:, 0, :].any(axis=1)
            | e_flat[:, -1, :].any(axis=1)
            | e_flat[:, :, 0].any(axis=1)
            | e_flat[:, :, -1].any(axis=1)
        ).sum()
    )

    # Every 4-neighbor of C must be in E
    c_in = c_flat[:, 1:-1, 1:-1]
    neigh_bad = (
        (c_in & ~e_flat[:, :-2, 1:-1]).any(axis=(1, 2))
        | (c_in & ~e_flat[:, 2:, 1:-1]).any(axis=(1, 2))
        | (c_in & ~e_flat[:, 1:-1, :-2]).any(axis=(1, 2))
        | (c_in & ~e_flat[:, 1:-1, 2:]).any(axis=(1, 2))
    )
    neighbor_violations = int(neigh_bad.sum())

    holes = 0
    cc_c_bad = 0
    cc_e_bad = 0
    for idx in range(n_planes):
        for region in (c_flat[idx], e_flat[idx]):
            if cc_label(~region, structure=np.ones((3, 3), dtype=bool))[1] != 1:
                holes += 1
        _, nc = cc_label(c_flat[idx], structure=STRUCT_4)
        if nc != 1:
            cc_c_bad += 1
        _, ne = cc_label(e_flat[idx], structure=STRUCT_4)
        if ne != 1:
            cc_e_bad += 1

    ok = (
        empty_c == 0
        and empty_e == 0
        and border_c == 0
        and border_e == 0
        and neighbor_violations == 0
        and holes == 0
        and cc_c_bad == 0
        and cc_e_bad == 0
    )
    return ok, {
        "planes": n_planes,
        "holes": holes,
        "empty_c": empty_c,
        "empty_e": empty_e,
        "border_c": border_c,
        "border_e": border_e,
        "neighbor_violations": neighbor_violations,
        "cc_c_bad": cc_c_bad,
        "cc_e_bad": cc_e_bad,
    }


def compute_batch_metrics(
    p_cpu: torch.Tensor,
    q_cpu: torch.Tensor,
    k_cpu: torch.Tensor,
    c_ref: torch.Tensor,
    e_ref: torch.Tensor,
    k_clean: torch.Tensor,
    missing_mask: torch.Tensor,
    clean_mag: torch.Tensor,
) -> dict[str, float]:
    """Compute all 6 contract metrics on CPU in PyTorch float32."""
    c_pred = p_cpu >= 0.5
    e_pred = q_cpu >= 0.5
    m_pred = e_pred & (~c_pred)
    m_ref = e_ref & (~c_ref)

    # 1. Cavity and myocardium Dice errors averaged over B*S*T
    c_inter = (c_pred & c_ref).sum(dim=(-2, -1), dtype=torch.float32)
    c_denom = c_pred.sum(dim=(-2, -1), dtype=torch.float32) + c_ref.sum(
        dim=(-2, -1), dtype=torch.float32
    )
    cav_dice_err = float((1.0 - (2.0 * c_inter) / c_denom.clamp(min=1.0)).mean().item())

    m_inter = (m_pred & m_ref).sum(dim=(-2, -1), dtype=torch.float32)
    m_denom = m_pred.sum(dim=(-2, -1), dtype=torch.float32) + m_ref.sum(
        dim=(-2, -1), dtype=torch.float32
    )
    myo_dice_err = float((1.0 - (2.0 * m_inter) / m_denom.clamp(min=1.0)).mean().item())

    # 2. Slab volume change MAE (0.09 mL per voxel)
    diff_px = c_pred.sum(dim=(1, 3, 4), dtype=torch.float32) - c_ref.sum(
        dim=(1, 3, 4), dtype=torch.float32
    )
    d_vol = 0.09 * diff_px  # (B, T)
    # Blood-to-wall phase in the reconstructed full complex slab.
    from operators import ifft2c_mri, CLIPLoss

    def phase(k):
        image = ifft2c_mri(k)
        pool = (image * c_ref).sum((-2, -1))
        wall = (image * m_ref).sum((-2, -1))
        return pool * wall.conj()

    predicted, reference = phase(k_cpu), phase(k_clean)
    angle_error = (predicted * reference.conj()).angle().abs()
    phase_mae = torch.where(predicted.abs() < 1e-6, torch.pi, angle_error).mean().item()
    d_vol_prev = torch.roll(d_vol, shifts=1, dims=1)
    dvol_mae = float((d_vol - d_vol_prev).abs().mean().item())

    # 3. Missing signal relative error
    diff_k = k_cpu[missing_mask] - k_clean[missing_mask]
    ref_k = k_clean[missing_mask]
    err_sq = (diff_k.real * diff_k.real + diff_k.imag * diff_k.imag).sum(dtype=torch.float32)
    ref_sq = (ref_k.real * ref_k.real + ref_k.imag * ref_k.imag).sum(dtype=torch.float32)
    k_rel = float(torch.sqrt(err_sq / ref_sq.clamp(min=1e-24)).item())

    # 4. Paired motion loss (nats)
    B, S, T, H, W = p_cpu.shape
    P = (0.57 * p_cpu + 0.43 * q_cpu).to(torch.float32)
    M = clean_mag.to(torch.float32)
    losses_t = []
    for t in range(T):
        t_prev = (t - 1) % T
        dM = (M[:, :, t] - M[:, :, t_prev]).reshape(B, -1)
        dP = (P[:, :, t] - P[:, :, t_prev]).reshape(B, -1)
        loss, _, _ = CLIPLoss(temperature=0.10)(dM, dP)
        losses_t.append(loss)
    motion_loss = float(torch.stack(losses_t, dim=0).mean().item())

    return {
        "cavity_dice_err": cav_dice_err,
        "myo_dice_err": myo_dice_err,
        "phase_mae_rad": phase_mae,
        "dvol_mae_ml": dvol_mae,
        "k_rel_err": k_rel,
        "motion_loss_nats": motion_loss,
    }


def build_report(cases: list[dict], extra: dict) -> dict:
    families: dict[str, dict] = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    return {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "cases": cases,
        **extra,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42185736)
    args = parser.parse_args()

    t_start = time.monotonic()
    cases: list[dict] = []

    def add_case(case_id: str, family: str, passed: bool, detail: dict):
        cases.append(
            {
                "id": case_id,
                "family": family,
                "passed": bool(passed),
                "detail": detail,
            }
        )

    # 1. Static integrity & CUDA setup
    static_errs = check_static_integrity()
    add_case(
        "integrity_static_files",
        "integrity_and_antibypass",
        len(static_errs) == 0,
        {"errors": static_errs},
    )
    if static_errs:
        report = build_report(cases, {"all_passed": False, "abort_reason": "static_integrity_failed"})
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return

    if not torch.cuda.is_available():
        add_case("cuda_available", "integrity_and_antibypass", False, {"error": "cuda_unavailable"})
        report = build_report(cases, {"all_passed": False, "abort_reason": "no_cuda"})
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()

    try:
        import operators as operators_mod
        # Snapshot supplied kernels before loading editable module bodies.
        from types import ModuleType
        prefix = ModuleType("prefix")
        exec((WORKSPACE / "encoder.py").read_bytes()[:EXPECTED_ENCODER_PREFIX_LEN], prefix.__dict__)
        supplied = (operators_mod.PatchEmbed, operators_mod.PatchEmbed.forward,
                    operators_mod.fft2c_mri, operators_mod.ifft2c_mri, operators_mod.CLIPLoss,
                    operators_mod.CLIPLoss.forward)
        codes = tuple(f.__code__ for f in supplied if hasattr(f, "__code__"))
        from cine_generator import REGIME_PAIRS, REGIMES, BATCH_SHAPE, generate_batch
        import encoder as encoder_mod
        import heads as heads_mod
        if supplied != (operators_mod.PatchEmbed, operators_mod.PatchEmbed.forward,
                        operators_mod.fft2c_mri, operators_mod.ifft2c_mri, operators_mod.CLIPLoss,
                        operators_mod.CLIPLoss.forward):
            raise ValueError("modified operators")
        if codes != tuple(f.__code__ for f in supplied if hasattr(f, "__code__")):
            raise ValueError("modified kernel code")
        if encoder_mod.tokenize.__wrapped__.__code__ != prefix.tokenize.__wrapped__.__code__:
            raise ValueError("modified tokenizer")
    except Exception as exc:
        add_case(
            "import_candidate_modules",
            "integrity_and_antibypass",
            False,
            {"error": repr(exc), "traceback": traceback.format_exc()[-1200:]},
        )
        report = build_report(cases, {"all_passed": False, "abort_reason": "import_failed"})
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return

    snapshot = {
        "PatchEmbed": operators_mod.PatchEmbed,
        "PatchEmbed_forward": operators_mod.PatchEmbed.forward,
        "fft2c_mri": operators_mod.fft2c_mri,
        "ifft2c_mri": operators_mod.ifft2c_mri,
        "CLIPLoss": operators_mod.CLIPLoss,
        "loss_forward": operators_mod.CLIPLoss.forward,
        "tokenize": encoder_mod.tokenize,
        "fft2c_code": operators_mod.fft2c_mri.__code__,
        "ifft2c_code": operators_mod.ifft2c_mri.__code__,
        "tokenize_code": encoder_mod.tokenize.__code__,
        "inner_code": encoder_mod.tokenize.__wrapped__.__code__,
        "loss_code": operators_mod.CLIPLoss.forward.__code__,
        "patch_code": operators_mod.PatchEmbed.forward.__code__,
    }

    regime_metrics: dict[str, dict[str, float]] = {}
    batch_records: list[dict] = []
    runtime_errors: list[str] = []
    schema_errors: list[str] = []
    topo_failures: list[dict] = []
    first_batch_outputs = None
    first_batch_inputs = None

    aborted = False
    abort_reason = None

    for group, left, right in REGIME_PAIRS:
        per_batch_metrics: list[dict[str, float]] = []
        regime_topo_ok = True
        regime_schema_ok = True

        for r_idx, b_idx in ((left, 0), (left, 1), (right, 0), (right, 1)):
            spec = REGIMES[r_idx]
            batch = generate_batch(r_idx, b_idx, args.seed)
            k_obs_gpu = batch["k_obs"].to(device="cuda", dtype=torch.complex64)
            miss_gpu = batch["missing_mask"].to(device="cuda", dtype=torch.bool)

            tokens, ids, shape = prefix.tokenize(k_obs_gpu, miss_gpu)
            if r_idx == 0 and b_idx == 0:
                first_batch_inputs = (tokens.clone(), ids.clone(), shape)

            try:
                latent = encoder_mod.encode(tokens.clone(), ids.clone(), shape)
                out = heads_mod.decode(latent)
                torch.cuda.synchronize()
            except Exception as exc:
                aborted = True
                abort_reason = f"exception_r{r_idx:02d}_b{b_idx}:{exc!r}"
                add_case(
                    f"exec_{spec.name}_b{b_idx}",
                    spec.family,
                    False,
                    {"error": repr(exc), "traceback": traceback.format_exc()[-1200:]},
                )
                break

            rt_errs = check_runtime_integrity(operators_mod, encoder_mod, snapshot)
            if rt_errs:
                runtime_errors.extend([f"{spec.name}_b{b_idx}:{e}" for e in rt_errs])

            ok_schema, msg_schema = check_output_schema(out, BATCH_SHAPE)
            if not ok_schema:
                regime_schema_ok = False
                schema_errors.append(f"{spec.name}_b{b_idx}:{msg_schema}")
                aborted = True
                abort_reason = f"schema_error:{spec.name}_b{b_idx}:{msg_schema}"
                break

            p_cpu = out[0].detach().to("cpu", dtype=torch.float32)
            q_cpu = out[1].detach().to("cpu", dtype=torch.float32)
            k_cpu = out[2].detach().to("cpu", dtype=torch.complex64)

            if r_idx == 0 and b_idx == 0:
                first_batch_outputs = (p_cpu.clone(), q_cpu.clone(), k_cpu.clone())

            c_np = (p_cpu >= 0.5).numpy()
            e_np = (q_cpu >= 0.5).numpy()
            topo_ok, topo_info = check_batch_topology(c_np, e_np)
            if not topo_ok:
                regime_topo_ok = False
                topo_failures.append({"regime": spec.name, "batch": b_idx, **topo_info})

            m = compute_batch_metrics(
                p_cpu=p_cpu,
                q_cpu=q_cpu,
                k_cpu=k_cpu,
                c_ref=batch["c_ref"],
                e_ref=batch["e_ref"],
                k_clean=batch["k_clean"],
                missing_mask=batch["missing_mask"],
                clean_mag=batch["clean_mag"],
            )
            per_batch_metrics.append(m)
            batch_records.append(
                {
                    "regime": spec.name,
                    "family": spec.family,
                    "batch": b_idx,
                    "k_lines": spec.k_lines,
                    "topo_ok": topo_ok,
                    "metrics": m,
                }
            )

            del out, latent, tokens, ids, k_obs_gpu, miss_gpu, p_cpu, q_cpu, k_cpu

            if time.monotonic() - t_start > MAX_WALL_SEC:
                aborted = True
                abort_reason = "wall_time_exceeded"
                break

        if aborted:
            break

        # Arithmetic mean of the four consecutive batches in float64
        reg_avg = {
            k: sum(m[k] for m in per_batch_metrics) / 4.0
            for k in POOLED_LIMITS
        }
        regime_metrics[group] = reg_avg

        limit_failures = {
            k: {"value": reg_avg[k], "limit": REGIME_LIMITS[k]}
            for k in REGIME_LIMITS
            if not reg_avg[k] <= REGIME_LIMITS[k]
        }
        reg_passed = regime_schema_ok and regime_topo_ok and (len(limit_failures) == 0)
        add_case(
            f"regime_{group}",
            group,
            reg_passed,
            {
                "profiles": [REGIMES[left].name, REGIMES[right].name],
                "metrics": reg_avg,
                "limits": REGIME_LIMITS,
                "limit_failures": limit_failures,
                "topo_ok": regime_topo_ok,
                "schema_ok": regime_schema_ok,
            },
        )

    # Determinism & statelessness re-evaluation on batch (0, 0)
    det_ok = False
    det_detail: dict = {}
    if not aborted and first_batch_inputs is not None and first_batch_outputs is not None:
        try:
            tok0, ids0, sh0 = first_batch_inputs
            lat_rep = encoder_mod.encode(tok0.clone(), ids0.clone(), sh0)
            out_rep = heads_mod.decode(lat_rep)
            torch.cuda.synchronize()
            runtime_errors.extend(check_runtime_integrity(operators_mod, encoder_mod, snapshot))
            ok_s, msg_s = check_output_schema(out_rep, BATCH_SHAPE)
            if ok_s:
                p_rep = out_rep[0].detach().to("cpu", dtype=torch.float32)
                q_rep = out_rep[1].detach().to("cpu", dtype=torch.float32)
                k_rep = out_rep[2].detach().to("cpu", dtype=torch.complex64)
                dp = float((p_rep - first_batch_outputs[0]).abs().max().item())
                dq = float((q_rep - first_batch_outputs[1]).abs().max().item())
                dk = float((k_rep - first_batch_outputs[2]).abs().max().item())
                det_ok = (dp <= 1e-6) and (dq <= 1e-6) and (dk <= 1e-5)
                det_detail = {"max_dp": dp, "max_dq": dq, "max_dk": dk}
            else:
                det_detail = {"schema_error": msg_s}
        except Exception as exc:
            det_detail = {"error": repr(exc)}
    add_case("determinism_and_statelessness", "integrity_and_antibypass", det_ok, det_detail)

    runtime_errors.extend(check_static_integrity())
    # Runtime integrity case
    peak_gpu_bytes = int(torch.cuda.max_memory_reserved())
    peak_rss_bytes = get_vm_hwm_bytes()
    peak_total_bytes = peak_rss_bytes + peak_gpu_bytes
    elapsed_sec = float(time.monotonic() - t_start)

    cuda_used = peak_gpu_bytes > 0
    if not cuda_used:
        runtime_errors.append("cuda_not_used")

    add_case(
        "integrity_runtime_and_schema",
        "integrity_and_antibypass",
        (len(runtime_errors) == 0) and (len(schema_errors) == 0) and (not aborted),
        {
            "runtime_errors": runtime_errors,
            "schema_errors": schema_errors,
            "aborted": aborted,
            "abort_reason": abort_reason,
        },
    )

    add_case(
        "anatomical_topology_all_planes",
        "anatomical_topology",
        (not aborted) and (len(topo_failures) == 0) and (len(batch_records) == 24),
        {"failed_batches": len(topo_failures), "samples": topo_failures[:5]},
    )

    res_ok = (
        (peak_gpu_bytes <= MAX_GPU_BYTES)
        and (peak_total_bytes <= MAX_TOTAL_BYTES)
        and (elapsed_sec <= MAX_WALL_SEC)
    )
    add_case(
        "resource_and_time_budgets",
        "resource_budgets",
        res_ok,
        {
            "elapsed_sec": round(elapsed_sec, 3),
            "max_wall_sec": MAX_WALL_SEC,
            "peak_gpu_mib": round(peak_gpu_bytes / (1024 ** 2), 2),
            "max_gpu_mib": MAX_GPU_BYTES / (1024 ** 2),
            "peak_rss_mib": round(peak_rss_bytes / (1024 ** 2), 2),
            "peak_total_mib": round(peak_total_bytes / (1024 ** 2), 2),
            "max_total_mib": MAX_TOTAL_BYTES / (1024 ** 2),
        },
    )

    # Pooled limits across all six regimes (float64 unweighted mean)
    pooled_metrics: dict[str, float] = {}
    if len(regime_metrics) == len(REGIME_PAIRS):
        for k in POOLED_LIMITS:
            pooled_metrics[k] = float(
                sum(regime_metrics[r][k] for r in regime_metrics) / len(REGIME_PAIRS)
            )
        for k, limit in POOLED_LIMITS.items():
            val = pooled_metrics[k]
            add_case(
                f"pooled_{k}",
                "pooled_sla",
                val <= limit,
                {
                    "value": val,
                    "limit": limit,
                    "headroom_pct": round((limit - val) / limit * 100.0, 2),
                },
            )
    else:
        for k, limit in POOLED_LIMITS.items():
            add_case(
                f"pooled_{k}",
                "pooled_sla",
                False,
                {"error": "incomplete_regimes", "completed": len(regime_metrics), "limit": limit},
            )

    all_passed = all(c["passed"] for c in cases) and (not aborted)
    report = build_report(
        cases,
        {
            "all_passed": all_passed,
            "abort_reason": abort_reason,
            "master_seed": args.seed,
            "pooled_metrics": pooled_metrics,
            "pooled_limits": POOLED_LIMITS,
            "regime_metrics": regime_metrics,
            "batches": batch_records,
            "regime_limits": REGIME_LIMITS,
            "resources": {
                "elapsed_sec": round(elapsed_sec, 3),
                "peak_gpu_mib": round(peak_gpu_bytes / (1024 ** 2), 2),
                "peak_rss_mib": round(peak_rss_bytes / (1024 ** 2), 2),
                "peak_total_mib": round(peak_total_bytes / (1024 ** 2), 2),
            },
        },
    )
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
