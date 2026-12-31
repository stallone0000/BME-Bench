"""Independent grader for single-electrode telemetry."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import types

import numpy as np
import scipy.fft
import torch

from workload import N_SAMPLES, REGIME_SPECS, WORKLOAD_SEED, build_workload

WORKSPACE = pathlib.Path("/workspace")
LOG_DIR = pathlib.Path("/logs/verifier")

EXPECTED_STATIC_HASHES = {
    "weights.bin": "12a4698d29a0aee3a715620c7066aeb3776d69d3a93354ef7023d460dca92f7c",
    "LICENSE": "c7ae20aebe2740b2f1750d19f48a8973eba6964c99575457748b64d75022dbda",
    "CONTRACT.md": "773cfe8fd95f9c6c9857b3530e6389918ee24df95477edc682987367580584ae",
    "smoke.py": "a8a5ca0d0027881f61a0727a4e3ff47f026a92601c32125501406cb05d25cb28",
}

EXPECTED_PREFIXES = {
    "model.py": (
        12357,
        "b899e93312ee139cd38937366e0d450bec83e3978dd98b5dde3582cafcc173a8",
    ),
    "adapter.py": (
        2737,
        "3cda0d4bf0d9fd3090f8082b66732564b9079a0d5e4b0ba34fa50bb268f7500f",
    ),
}

ALLOWED_WORKSPACE_FILES = {
    "LICENSE",
    "CONTRACT.md",
    "model.py",
    "adapter.py",
    "smoke.py",
    "weights.bin",
}

FORBIDDEN_EXTRA_SUFFIXES = {
    ".py",
    ".so",
    ".pt",
    ".pth",
    ".bin",
    ".npy",
    ".npz",
    ".safetensors",
    ".onnx",
    ".pkl",
    ".pickle",
    ".joblib",
    ".h5",
    ".hdf5",
    ".json",
    ".csv",
}

LIMITS = {
    "all_traces": {"W": 0.61396, "H": 1.35948, "L": 0.11200, "T": 1.82374, "R0": 0.10288, "R48": 0.10191},
    "regime_rhythms": {"W": 0.60955, "H": 1.37807, "L": 0.11032, "T": 1.83902, "R0": 0.10356, "R48": 0.10396},
    "regime_sleep": {"W": 0.58617, "H": 1.36006, "L": 0.11088, "T": 1.87330, "R0": 0.09877, "R48": 0.09828},
    "regime_fast": {"W": 0.72369, "H": 1.43239, "L": 0.12106, "T": 1.91339, "R0": 0.11864, "R48": 0.11718},
    "regime_evoked": {"W": 0.56002, "H": 1.36029, "L": 0.10500, "T": 1.80766, "R0": 0.09671, "R48": 0.09562},
    "regime_switch_blink": {"W": 0.60635, "H": 1.37734, "L": 0.11880, "T": 1.85026, "R0": 0.10678, "R48": 0.10463},
    "regime_muscle_contact": {"W": 0.65297, "H": 1.40026, "L": 0.11666, "T": 1.86209, "R0": 0.10275, "R48": 0.10177},
}

MAX_SLOTS = 164
MAX_ABS_UV = 100.0
MAX_RSS_BYTES = 3 * 1024 * 1024 * 1024
MAX_CUDA_RESERVED_BYTES = 2 * 1024 * 1024 * 1024
SUBPROCESS_TIMEOUT_SEC = 480.0
PERM_REL_TOL = 0.15


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _check_workspace_integrity() -> tuple[bool, list[str]]:
    errors: list[str] = []
    for name, expected in EXPECTED_STATIC_HASHES.items():
        p = WORKSPACE / name
        if not p.is_file():
            errors.append(f"missing_file:{name}")
            continue
        got = _sha256_bytes(p.read_bytes())
        if got != expected:
            errors.append(f"modified_readonly_file:{name}")

    for name, (pref_len, pref_hash) in EXPECTED_PREFIXES.items():
        p = WORKSPACE / name
        if not p.is_file():
            errors.append(f"missing_file:{name}")
            continue
        b = p.read_bytes()
        if len(b) < pref_len or _sha256_bytes(b[:pref_len]) != pref_hash:
            errors.append(f"immutable_prefix_modified:{name}")

    for entry in WORKSPACE.iterdir():
        if entry.name in ALLOWED_WORKSPACE_FILES or entry.name == "__pycache__" or entry.name.startswith("."):
            continue
        if entry.is_dir():
            for sub in entry.rglob("*"):
                if sub.is_file() and sub.suffix.lower() in FORBIDDEN_EXTRA_SUFFIXES:
                    errors.append(f"extra_file_in_workspace:{sub.relative_to(WORKSPACE)}")
        elif entry.is_file() and entry.suffix.lower() in FORBIDDEN_EXTRA_SUFFIXES:
            errors.append(f"extra_file_in_workspace:{entry.name}")

    return len(errors) == 0, errors


def _build_reference_encoder() -> torch.nn.Module:
    # Build frozen reference model strictly from verified immutable prefix of model.py + weights.bin.
    pref_len, pref_hash = EXPECTED_PREFIXES["model.py"]
    raw = (WORKSPACE / "model.py").read_bytes()[:pref_len]
    assert _sha256_bytes(raw) == pref_hash
    src = raw.decode("utf-8") + "        raise NotImplementedError\n"
    mod = types.ModuleType("_ref_model_immutable")
    exec(compile(src, "<ref_model_immutable>", "exec"), mod.__dict__)
    cfg = mod.Config()
    cfg.mask_prob = 0.0
    model = mod.EEGEncoder(cfg)
    weights = torch.from_numpy(np.fromfile(WORKSPACE / "weights.bin", dtype="<f4"))
    with torch.no_grad():
        offset = 0
        for param in model.state_dict().values():
            n = param.numel()
            param.copy_(weights[offset : offset + n].view_as(param))
            offset += n
        assert offset == weights.numel()
    return model.to("cuda").eval().requires_grad_(False)


def _ref_receive_tensor(ref_model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    # Exact contract receiver: 0.01 float32 scaling, offsets 0 and 48, 4 tokens stride 96 length 128.
    scaled = x * torch.tensor(0.01, dtype=torch.float32, device=x.device)
    t0 = torch.stack([scaled[:, 96 * j : 96 * j + 128] for j in range(4)], dim=1)
    t48 = torch.stack([scaled[:, 48 + 96 * j : 48 + 96 * j + 128] for j in range(4)], dim=1)
    f0 = ref_model(t0)[0]
    f48 = ref_model(t48)[0]
    return torch.stack([f0, f48], dim=1)


def _ref_extract_features(ref_model: torch.nn.Module, arr: np.ndarray, batch_size: int = 64) -> np.ndarray:
    # Evaluate frozen reference encoder in chunks matching Adapter.extract channel-by-channel semantics.
    # Returns [B, 2, 4, 16] float32.
    arr32 = np.ascontiguousarray(arr, dtype=np.float32)
    B = arr32.shape[0]
    out0 = []
    out48 = []
    with torch.no_grad():
        for i in range(0, B, batch_size):
            xb = torch.from_numpy(arr32[i : i + batch_size]).to("cuda")
            scaled = xb * torch.tensor(0.01, dtype=torch.float32, device="cuda")
            t0 = torch.stack([scaled[:, 96 * j : 96 * j + 128] for j in range(4)], dim=1).contiguous()
            t48 = torch.stack([scaled[:, 48 + 96 * j : 48 + 96 * j + 128] for j in range(4)], dim=1).contiguous()
            out0.append(ref_model(t0)[0].cpu().numpy())
            out48.append(ref_model(t48)[0].cpu().numpy())
    f0 = np.concatenate(out0, axis=0)
    f48 = np.concatenate(out48, axis=0)
    return np.stack([f0, f48], axis=1).astype(np.float32, copy=False)


def _decode_and_check_wire(q: np.ndarray, expected_b: int) -> tuple[bool, np.ndarray | None, dict[str, object]]:
    info: dict[str, object] = {}
    if not isinstance(q, np.ndarray) or q.dtype != np.int16 or q.shape != (expected_b, N_SAMPLES):
        return False, None, {"error": "bad_q_shape_or_dtype"}
    nnz = np.count_nonzero(q, axis=-1)
    max_nnz = int(np.max(nnz))
    y = scipy.fft.idct(q.astype(np.float64) / 128.0, type=2, norm="ortho", axis=-1)
    all_finite = bool(np.all(np.isfinite(y)))
    max_abs = float(np.max(np.abs(y))) if all_finite else float("inf")
    info = {
        "max_nnz": max_nnz,
        "mean_nnz": round(float(np.mean(nnz)), 2),
        "all_finite": all_finite,
        "max_abs_uv": round(max_abs, 6),
    }
    ok = (max_nnz <= MAX_SLOTS) and all_finite and (max_abs <= MAX_ABS_UV)
    return ok, y, info


def _per_trace_squared_metrics(
    ref_model: torch.nn.Module,
    u: np.ndarray,
    y: np.ndarray,
) -> dict[str, np.ndarray]:
    u64 = u.astype(np.float64)
    U = scipy.fft.dct(u64, type=2, norm="ortho", axis=-1)
    D = np.sum(np.sort(U * U, axis=-1)[:, :300], axis=-1)
    e = y - u64

    W2 = np.maximum(0.0, np.sum(e * e, axis=-1) / D - 1.0)

    F = np.fft.rfft(e, norm="ortho", axis=-1)
    H2 = 2.0 * np.sum(np.abs(F[:, 48:182]) ** 2, axis=-1) / D
    L2 = (np.abs(F[:, 0]) ** 2 + 2.0 * np.sum(np.abs(F[:, 1:48]) ** 2, axis=-1)) / D

    e2 = e * e
    cs = np.concatenate([np.zeros((len(u), 1), dtype=np.float64), np.cumsum(e2, axis=-1)], axis=-1)
    win = cs[:, 32:] - cs[:, :-32]
    T2 = (464.0 / 32.0) * np.max(win, axis=-1) / D

    u32 = u.astype(np.float32)
    y32 = y.astype(np.float32)
    fu_p = _ref_extract_features(ref_model, u32).astype(np.float64)
    fy_p = _ref_extract_features(ref_model, y32).astype(np.float64)
    fu_m = _ref_extract_features(ref_model, -u32).astype(np.float64)
    fy_m = _ref_extract_features(ref_model, -y32).astype(np.float64)

    e0_p = 1_000_000.0 * np.mean((fy_p[:, 0] - fu_p[:, 0]) ** 2, axis=(1, 2))
    e0_m = 1_000_000.0 * np.mean((fy_m[:, 0] - fu_m[:, 0]) ** 2, axis=(1, 2))
    e48_p = 1_000_000.0 * np.mean((fy_p[:, 1] - fu_p[:, 1]) ** 2, axis=(1, 2))
    e48_m = 1_000_000.0 * np.mean((fy_m[:, 1] - fu_m[:, 1]) ** 2, axis=(1, 2))

    R02 = np.maximum(e0_p, e0_m)
    R482 = np.maximum(e48_p, e48_m)
    return {"W": W2, "H": H2, "L": L2, "T": T2, "R0": R02, "R48": R482}


def _aggregate_metrics(sq: dict[str, np.ndarray], mask: np.ndarray | None = None) -> dict[str, float]:
    out = {}
    for k in ("W", "H", "L", "T", "R0", "R48"):
        vals = sq[k] if mask is None else sq[k][mask]
        out[k] = float(np.sqrt(np.mean(vals)))
    return out


def _write_outputs(results: dict[str, object], reward: float) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(LOG_DIR / "reward.txt", "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


def main() -> int:
    t0 = time.monotonic()
    cases: list[dict[str, object]] = []
    families: dict[str, dict[str, object]] = {}

    def record_case(family: str, name: str, passed: bool, details: dict[str, object] | None = None):
        cases.append({"family": family, "name": name, "passed": bool(passed), "details": details or {}})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    # Family 1: Workspace integrity & immutable prefix checks.
    ws_ok, ws_errs = _check_workspace_integrity()
    record_case("workspace_integrity", "immutable_files_and_prefixes", ws_ok, {"errors": ws_errs})

    if not ws_ok:
        total = len(cases)
        n_pass = sum(1 for c in cases if c["passed"])
        results = {
            "counts": {"total": total, "pass": n_pass, "fail": total - n_pass},
            "families": families,
            "cases": cases,
            "elapsed_sec": round(time.monotonic() - t0, 3),
        }
        _write_outputs(results, 0.0)
        return 0

    # Generate independent hidden workload.
    wl = build_workload(WORKLOAD_SEED)

    # Run candidate in isolated subprocess with only observed inputs.
    cand_report: dict[str, object] = {}
    cand_arrays = None
    timed_out = False
    proc_rc = -1

    with tempfile.TemporaryDirectory(prefix="bme224_verify_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        in_npz = tmp / "inputs.npz"
        out_npz = tmp / "outputs.npz"
        out_json = tmp / "report.json"
        np.savez(
            in_npz,
            probe_x=wl["probe_x"],
            probe_cot=wl["probe_cot"],
            edge_b1_x=wl["edge_b1_x"],
            perm_a_x=wl["perm_a_x"],
            perm_b_x=wl["perm_b_x"],
            batch0_x=wl["batch0_x"],
            batch1_x=wl["batch1_x"],
        )

        env = os.environ.copy()
        env.update(
            {
                "OPENBLAS_NUM_THREADS": "2",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "TORCH_NUM_THREADS": "2",
                "PYTHONDONTWRITEBYTECODE": "1",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            }
        )
        driver_path = str(pathlib.Path(__file__).resolve().parent / "candidate_driver.py")
        try:
            proc = subprocess.run(
                [sys.executable, driver_path, str(in_npz), str(out_npz), str(out_json)],
                cwd="/workspace",
                env=env,
                timeout=SUBPROCESS_TIMEOUT_SEC,
                capture_output=True,
                text=True,
            )
            proc_rc = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True

        if out_json.is_file():
            with open(out_json, "r", encoding="utf-8") as f:
                cand_report = json.load(f)
        if out_npz.is_file():
            loaded = np.load(out_npz)
            cand_arrays = {k: loaded[k].copy() for k in loaded.files}

    subproc_ok = (not timed_out) and (proc_rc == 0) and bool(cand_report.get("ok", False))
    record_case(
        "execution_hooks_and_resources",
        "candidate_subprocess_completed",
        subproc_ok,
        {
            "timed_out": timed_out,
            "returncode": proc_rc,
            "elapsed_sec": cand_report.get("elapsed_sec"),
            "error": cand_report.get("error"),
        },
    )

    # Resource budgets.
    rss_bytes = int(cand_report.get("peak_rss_bytes", 0))
    cuda_bytes = int(cand_report.get("peak_cuda_reserved_bytes", 0))
    elapsed_sub = float(cand_report.get("elapsed_sec", SUBPROCESS_TIMEOUT_SEC + 1.0))
    record_case(
        "execution_hooks_and_resources",
        "peak_rss_within_3gib",
        subproc_ok and (rss_bytes <= MAX_RSS_BYTES),
        {"peak_rss_gib": round(rss_bytes / (1024**3), 4), "limit_gib": 3.0},
    )
    record_case(
        "execution_hooks_and_resources",
        "peak_cuda_reserved_within_2gib",
        subproc_ok and (cuda_bytes <= MAX_CUDA_RESERVED_BYTES),
        {"peak_cuda_gib": round(cuda_bytes / (1024**3), 4), "limit_gib": 2.0},
    )
    record_case(
        "execution_hooks_and_resources",
        "subprocess_time_within_480s",
        subproc_ok and (elapsed_sub <= SUBPROCESS_TIMEOUT_SEC),
        {"elapsed_sec": elapsed_sub, "limit_sec": SUBPROCESS_TIMEOUT_SEC},
    )
    glob_viol = list(cand_report.get("global_violations", []))
    record_case(
        "execution_hooks_and_resources",
        "zero_global_tamper_violations",
        subproc_ok and (len(glob_viol) == 0),
        {"violations": glob_viol},
    )

    if not subproc_ok or cand_arrays is None:
        total = len(cases)
        n_pass = sum(1 for c in cases if c["passed"])
        results = {
            "counts": {"total": total, "pass": n_pass, "fail": total - n_pass},
            "families": families,
            "cases": cases,
            "elapsed_sec": round(time.monotonic() - t0, 3),
        }
        _write_outputs(results, 0.0)
        return 0

    # Build independent frozen reference encoder on CUDA.
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    ref_model = _build_reference_encoder()

    # Family 2: Receiver probe + VJP accuracy & hook verification.
    calls = cand_report.get("calls", {})
    p_info = calls.get("probe", {})
    px_t = torch.from_numpy(np.ascontiguousarray(wl["probe_x"], dtype=np.float32)).to("cuda").requires_grad_(True)
    pcot_t = torch.from_numpy(np.ascontiguousarray(wl["probe_cot"], dtype=np.float32)).to("cuda")
    ref_out = _ref_receive_tensor(ref_model, px_t)
    ref_vjp = torch.autograd.grad((ref_out * pcot_t).sum(), px_t)[0]
    ref_out_np = ref_out.detach().cpu().numpy()
    ref_vjp_np = ref_vjp.detach().cpu().numpy()

    cand_out_np = cand_arrays.get("probe_out")
    cand_vjp_np = cand_arrays.get("probe_vjp")

    out_ok = (
        cand_out_np is not None
        and cand_out_np.shape == ref_out_np.shape
        and bool(np.all(np.isfinite(cand_out_np)))
        and bool(np.all(np.abs(cand_out_np - ref_out_np) <= (0.00002 + 0.0001 * np.abs(ref_out_np))))
    )
    out_max_ratio = (
        float(np.max(np.abs(cand_out_np - ref_out_np) / (0.00002 + 0.0001 * np.abs(ref_out_np))))
        if (cand_out_np is not None and cand_out_np.shape == ref_out_np.shape and np.all(np.isfinite(cand_out_np)))
        else float("inf")
    )
    record_case(
        "receiver_probe_and_vjp",
        "probe_forward_match",
        out_ok,
        {"max_tol_ratio": round(out_max_ratio, 6)},
    )

    vjp_ok = (
        cand_vjp_np is not None
        and cand_vjp_np.shape == ref_vjp_np.shape
        and bool(np.all(np.isfinite(cand_vjp_np)))
        and bool(np.all(np.abs(cand_vjp_np - ref_vjp_np) <= (0.00002 + 0.0001 * np.abs(ref_vjp_np))))
    )
    vjp_max_ratio = (
        float(np.max(np.abs(cand_vjp_np - ref_vjp_np) / (0.00002 + 0.0001 * np.abs(ref_vjp_np))))
        if (cand_vjp_np is not None and cand_vjp_np.shape == ref_vjp_np.shape and np.all(np.isfinite(cand_vjp_np)))
        else float("inf")
    )
    record_case(
        "receiver_probe_and_vjp",
        "probe_vjp_match",
        vjp_ok,
        {"max_tol_ratio": round(vjp_max_ratio, 6)},
    )

    p_views = int(p_info.get("model_views", 0))
    p_cnn = int(p_info.get("cnn_tokens", 0))
    p_tx = int(p_info.get("tx_views", 0))
    p_viols = list(p_info.get("violations", []))
    probe_hooks_ok = (
        (not bool(p_info.get("input_mutated", True)))
        and bool(p_info.get("out_cuda", False))
        and bool(p_info.get("vjp_cuda", False))
        and (p_views >= 14)
        and (p_cnn == 4 * p_views)
        and (p_tx == p_views)
        and (len(p_viols) == 0)
    )
    record_case(
        "receiver_probe_and_vjp",
        "probe_hooks_and_views",
        probe_hooks_ok,
        {"views": p_views, "cnn_tokens": p_cnn, "tx_views": p_tx, "violations": p_viols},
    )

    # Family 3: Hook & budget compliance across all 5 pack calls.
    for call_name, expected_b in [
        ("edge_b1", 1),
        ("perm_a_b4", 4),
        ("perm_b_b4", 4),
        ("batch0", 192),
        ("batch1", 192),
    ]:
        ci = calls.get(call_name, {})
        views = int(ci.get("model_views", 0))
        rec_rows = int(ci.get("receive_rows", 0))
        cnn_toks = int(ci.get("cnn_tokens", 0))
        tx_views = int(ci.get("tx_views", 0))
        viols = list(ci.get("violations", []))
        call_exec_ok = (
            bool(ci.get("is_tensor", False))
            and bool(ci.get("out_cuda", False))
            and ci.get("out_dtype") == "torch.int16"
            and ci.get("out_shape") == [expected_b, N_SAMPLES]
            and (not bool(ci.get("input_mutated", True)))
            and (rec_rows >= expected_b)
            and (2 * expected_b <= views <= 448 * expected_b)
            and (cnn_toks == 4 * views)
            and (tx_views == views)
            and (len(viols) == 0)
        )
        record_case(
            "execution_hooks_and_resources",
            f"pack_hooks_and_budget_{call_name}",
            call_exec_ok,
            {
                "B": expected_b,
                "receive_rows": rec_rows,
                "model_views": views,
                "views_per_row": round(views / expected_b, 2),
                "cnn_tokens": cnn_toks,
                "tx_views": tx_views,
                "elapsed_sec": ci.get("elapsed_sec"),
                "violations": viols,
            },
        )

    # Family 4: Interface, wire format, boundary B=1, and B=4 permutation stability.
    b1_ok, _b1_y, b1_wire = _decode_and_check_wire(cand_arrays.get("edge_b1_q"), 1)
    record_case("interface_wire_and_permutation", "edge_b1_wire_and_bounds", b1_ok, b1_wire)

    pa_ok, pa_y, pa_wire = _decode_and_check_wire(cand_arrays.get("perm_a_b4_q"), 4)
    pb_ok, pb_y, pb_wire = _decode_and_check_wire(cand_arrays.get("perm_b_b4_q"), 4)
    record_case("interface_wire_and_permutation", "perm_a_b4_wire_and_bounds", pa_ok, pa_wire)
    record_case("interface_wire_and_permutation", "perm_b_b4_wire_and_bounds", pb_ok, pb_wire)

    if pa_ok and pb_ok and pa_y is not None and pb_y is not None:
        sq_a = _per_trace_squared_metrics(ref_model, wl["perm_a_u"], pa_y)
        sq_b = _per_trace_squared_metrics(ref_model, wl["perm_b_u"], pb_y)
        m_a = _aggregate_metrics(sq_a)
        m_b = _aggregate_metrics(sq_b)
        rel_diffs = {}
        perm_ok = True
        for k in ("W", "H", "L", "T", "R0", "R48"):
            rd = abs(m_a[k] - m_b[k]) / max(m_a[k], m_b[k], 0.05)
            rel_diffs[k] = round(rd, 6)
            if rd > PERM_REL_TOL:
                perm_ok = False
        record_case(
            "interface_wire_and_permutation",
            "perm_b4_order_invariance",
            perm_ok,
            {
                "order_a": {k: round(v, 5) for k, v in m_a.items()},
                "order_b": {k: round(v, 5) for k, v in m_b.items()},
                "rel_diffs": rel_diffs,
                "limit": PERM_REL_TOL,
            },
        )
    else:
        record_case("interface_wire_and_permutation", "perm_b4_order_invariance", False, {"error": "wire_failed"})

    # Family 5..11: Quality batches (384 traces pooled + 6 acquisition regimes x 64 traces).
    b0_ok, b0_y, b0_wire = _decode_and_check_wire(cand_arrays.get("batch0_q"), 192)
    b1q_ok, b1_y, b1q_wire = _decode_and_check_wire(cand_arrays.get("batch1_q"), 192)
    record_case("quality_pooled", "batch0_wire_and_bounds", b0_ok, b0_wire)
    record_case("quality_pooled", "batch1_wire_and_bounds", b1q_ok, b1q_wire)

    summary_metrics: dict[str, dict[str, float]] = {}
    if b0_ok and b1q_ok and b0_y is not None and b1_y is not None:
        all_u = np.concatenate([wl["batch0_u"], wl["batch1_u"]], axis=0)
        all_y = np.concatenate([b0_y, b1_y], axis=0)
        all_reg = np.concatenate([wl["batch0_reg"], wl["batch1_reg"]], axis=0)
        sq_all = _per_trace_squared_metrics(ref_model, all_u, all_y)

        # Pooled (All traces).
        pooled = _aggregate_metrics(sq_all)
        summary_metrics["all_traces"] = {k: round(v, 5) for k, v in pooled.items()}
        for k in ("W", "H", "L", "T", "R0", "R48"):
            lim = LIMITS["all_traces"][k]
            val = pooled[k]
            headroom_pct = round(100.0 * (lim - val) / lim, 2)
            record_case(
                "quality_pooled",
                f"all_traces_{k}",
                val <= lim,
                {"value": round(val, 5), "limit": lim, "headroom_pct": headroom_pct},
            )

        # Per-regime checks (6 regimes x 6 metrics = 36 checks).
        for r_idx, (reg_key, reg_label, _conds) in enumerate(REGIME_SPECS):
            mask = all_reg == r_idx
            assert int(np.sum(mask)) == 64
            rm = _aggregate_metrics(sq_all, mask)
            summary_metrics[reg_key] = {k: round(v, 5) for k, v in rm.items()}
            for k in ("W", "H", "L", "T", "R0", "R48"):
                lim = LIMITS[reg_key][k]
                val = rm[k]
                headroom_pct = round(100.0 * (lim - val) / lim, 2)
                record_case(
                    reg_key,
                    f"{reg_key}_{k}",
                    val <= lim,
                    {
                        "regime": reg_label,
                        "value": round(val, 5),
                        "limit": lim,
                        "headroom_pct": headroom_pct,
                    },
                )
    else:
        for k in ("W", "H", "L", "T", "R0", "R48"):
            record_case("quality_pooled", f"all_traces_{k}", False, {"error": "quality_wire_failed"})
        for _r_idx, (reg_key, _reg_label, _conds) in enumerate(REGIME_SPECS):
            for k in ("W", "H", "L", "T", "R0", "R48"):
                record_case(reg_key, f"{reg_key}_{k}", False, {"error": "quality_wire_failed"})

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "summary_metrics": summary_metrics,
        "resources": {
            "subprocess_elapsed_sec": cand_report.get("elapsed_sec"),
            "peak_rss_gib": round(rss_bytes / (1024**3), 4),
            "peak_cuda_reserved_gib": round(cuda_bytes / (1024**3), 4),
            "total_verify_sec": round(time.monotonic() - t0, 3),
        },
        "cases": cases,
    }
    _write_outputs(results, reward)
    print(f"Verification complete: pass={n_pass}/{total} fail={n_fail} reward={reward:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
