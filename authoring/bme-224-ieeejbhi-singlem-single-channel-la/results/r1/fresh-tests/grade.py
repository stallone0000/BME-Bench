"""Independent hidden grader for single-electrode two-grid telemetry task."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import numpy as np
import scipy.fft
import torch

from workloads import (
    REGIME_SPECS,
    load_frozen_reference_encoder,
    make_probe_7,
    make_quality_suite_192,
    make_small_and_edge_probes,
    reference_receive,
)

# Exact SHA-256 digests of immutable starter files & editable-file prefixes
IMMUTABLE_FILES = {
    "LICENSE": (1070, "c7ae20aebe2740b2f1750d19f48a8973eba6964c99575457748b64d75022dbda"),
    "CONTRACT.md": (8811, "9f7d365a31e9252433c4fb52e97ab8844ffeb3fb053e8f5429786a33bd6a53ae"),
    "smoke.py": (571, "a8a5ca0d0027881f61a0727a4e3ff47f026a92601c32125501406cb05d25cb28"),
    "weights.bin": (13086916, "12a4698d29a0aee3a715620c7066aeb3776d69d3a93354ef7023d460dca92f7c"),
}
IMMUTABLE_PREFIXES = {
    "model.py": (
        12357,
        "b899e93312ee139cd38937366e0d450bec83e3978dd98b5dde3582cafcc173a8",
        b"    def receive(self, x):\n",
    ),
    "adapter.py": (
        2737,
        "3cda0d4bf0d9fd3090f8082b66732564b9079a0d5e4b0ba34fa50bb268f7500f",
        b"    def pack(self, x):\n",
    ),
}

POOLED_LIMITS = {'W': 0.731, 'H': 1.425, 'L': 0.117, 'T': 1.92, 'R0': 0.114, 'R48': 0.114}
REGIME_LIMITS = [
    {'W': 0.726, 'H': 1.43, 'L': 0.12, 'T': 1.92, 'R0': 0.115, 'R48': 0.113},
    {'W': 0.68, 'H': 1.4, 'L': 0.108, 'T': 1.9, 'R0': 0.109, 'R48': 0.109},
    {'W': 0.79, 'H': 1.47, 'L': 0.124, 'T': 1.97, 'R0': 0.121, 'R48': 0.12},
    {'W': 0.7, 'H': 1.43, 'L': 0.109, 'T': 1.92, 'R0': 0.11, 'R48': 0.11},
    {'W': 0.777, 'H': 1.46, 'L': 0.122, 'T': 1.98, 'R0': 0.121, 'R48': 0.119},
    {'W': 0.815, 'H': 1.48, 'L': 0.122, 'T': 2.02, 'R0': 0.122, 'R48': 0.124},
]
MAX_SLOTS = 164
MAX_UV = 100.0
MAX_GPU_BYTES = 2 * 1024**3
MAX_TOTAL_BYTES = 3 * 1024**3
VJP_ATOL = 2e-5
VJP_RTOL = 1e-4


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _decode_packet(q: np.ndarray) -> np.ndarray:
    return scipy.fft.idct(q.astype(np.float64) / 128.0, type=2, norm="ortho", axis=-1)


def _check_wire_format(q: np.ndarray) -> dict:
    if q.dtype != np.int16 or q.ndim != 2 or q.shape[1] != 464:
        return {"ok": False, "reason": f"bad shape/dtype {q.shape}/{q.dtype}"}
    nnz = np.count_nonzero(q, axis=-1)
    max_nnz = int(np.max(nnz))
    y = _decode_packet(q)
    finite = bool(np.isfinite(y).all())
    max_abs = float(np.max(np.abs(y))) if finite else float("inf")
    ok = (max_nnz <= MAX_SLOTS) and finite and (max_abs <= MAX_UV)
    return {
        "ok": ok,
        "max_nnz": max_nnz,
        "finite": finite,
        "max_abs_uv": max_abs,
        "y64": y,
    }


def _compute_per_trace_sq_metrics(
    x32: np.ndarray,
    y64: np.ndarray,
    ref_model: torch.nn.Module,
    device: torch.device,
) -> dict[str, np.ndarray]:
    x64 = x32.astype(np.float64)
    c64 = scipy.fft.dct(x64, type=2, norm="ortho", axis=-1)
    c2_sorted = np.sort(c64**2, axis=-1)
    d_denom = np.sum(c2_sorted[:, :300], axis=-1)

    err = y64 - x64
    e2_sum = np.sum(err**2, axis=-1)
    w_sq = np.maximum(0.0, e2_sum / d_denom - 1.0)

    fft_e = np.fft.rfft(err, norm="ortho", axis=-1)
    h_sq = 2.0 * np.sum(np.abs(fft_e[:, 48:182]) ** 2, axis=-1) / d_denom

    l_sq = (np.abs(fft_e[:, 0])**2 + 2*np.sum(np.abs(fft_e[:, 1:48])**2, axis=1))/d_denom
    windows = np.lib.stride_tricks.sliding_window_view(err, 32, axis=1)
    t_sq = 464*np.max(np.mean(windows**2, axis=-1), axis=1)/d_denom

    with torch.no_grad():
        fx = reference_receive(ref_model, torch.from_numpy(np.ascontiguousarray(x32)).to(device)).double().cpu().numpy()
        y32 = np.ascontiguousarray(y64.astype(np.float32))
        fy = reference_receive(ref_model, torch.from_numpy(y32).to(device)).double().cpu().numpy()

    diff_sq = (fy - fx) ** 2
    r0_sq = 1_000_000.0 * np.mean(diff_sq[:, 0], axis=(1, 2))
    r48_sq = 1_000_000.0 * np.mean(diff_sq[:, 1], axis=(1, 2))
    return {"L_sq": l_sq, "T_sq": t_sq, "W_sq": w_sq, "H_sq": h_sq, "R0_sq": r0_sq, "R48_sq": r48_sq}


def _aggregate_metrics(sq: dict[str, np.ndarray], mask: np.ndarray | None = None) -> dict[str, float]:
    out = {}
    for k, src_k in [("L", "L_sq"), ("T", "T_sq"), ("W", "W_sq"), ("H", "H_sq"), ("R0", "R0_sq"), ("R48", "R48_sq")]:
        vals = sq[src_k] if mask is None else sq[src_k][mask]
        out[k] = float(np.sqrt(np.mean(vals)))
    return out


class Recorder:
    def __init__(self) -> None:
        self.cases: list[dict] = []

    def add(self, family: str, name: str, passed: bool, details: dict | None = None) -> None:
        self.cases.append(
            {
                "family": family,
                "name": name,
                "passed": bool(passed),
                "details": details or {},
            }
        )

    def summarize(self) -> dict:
        families: dict[str, dict] = {}
        n_pass = 0
        for c in self.cases:
            fam = c["family"]
            entry = families.setdefault(fam, {"total": 0, "pass": 0, "fail": 0})
            entry["total"] += 1
            if c["passed"]:
                entry["pass"] += 1
                n_pass += 1
            else:
                entry["fail"] += 1
        total = len(self.cases)
        return {
            "counts": {"total": total, "pass": n_pass, "fail": total - n_pass},
            "families": families,
            "cases": self.cases,
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--tmp-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--child-timeout", type=int, default=480)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rec = Recorder()
    t_start = time.perf_counter()

    # ------------------------------------------------------------------
    # Family 1: Static Integrity & Immutability
    # ------------------------------------------------------------------
    static_ok = True
    for fname, (exp_len, exp_sha) in IMMUTABLE_FILES.items():
        fpath = os.path.join(args.workspace, fname)
        if not os.path.isfile(fpath):
            rec.add("integrity_and_immutability", f"file_{fname}", False, {"reason": "missing"})
            static_ok = False
            continue
        raw = open(fpath, "rb").read()
        ok = (len(raw) == exp_len) and (_sha256_bytes(raw) == exp_sha)
        rec.add(
            "integrity_and_immutability",
            f"file_{fname}",
            ok,
            {"size": len(raw), "expected_size": exp_len, "sha_match": _sha256_bytes(raw) == exp_sha},
        )
        static_ok = static_ok and ok

    model_prefix_bytes: bytes | None = None
    for fname, (exp_len, exp_sha, marker) in IMMUTABLE_PREFIXES.items():
        fpath = os.path.join(args.workspace, fname)
        if not os.path.isfile(fpath):
            rec.add("integrity_and_immutability", f"prefix_{fname}", False, {"reason": "missing"})
            static_ok = False
            continue
        raw = open(fpath, "rb").read()
        pref = raw[:exp_len]
        ok = (len(raw) >= exp_len) and (_sha256_bytes(pref) == exp_sha) and pref.endswith(marker)
        if fname == "model.py" and ok:
            model_prefix_bytes = pref
        rec.add(
            "integrity_and_immutability",
            f"prefix_{fname}",
            ok,
            {"total_size": len(raw), "prefix_len": len(pref), "sha_match": _sha256_bytes(pref) == exp_sha},
        )
        static_ok = static_ok and ok

    # ------------------------------------------------------------------
    # Generate all hidden workloads deterministically
    # ------------------------------------------------------------------
    x_probe, cotangent = make_probe_7()
    small_edge = make_small_and_edge_probes()
    seeds = (493770199189634,774042346164489)
    suites = [make_quality_suite_192(seed) for seed in seeds]
    suite = {key: np.concatenate([part[key] for part in suites])
             for key in ("observed", "x_shuffled", "regime_ids_shuffled")}

    inputs_npz = os.path.join(args.tmp_dir, "inputs.npz")
    cand_npz = os.path.join(args.tmp_dir, "cand_outputs.npz")
    cand_json = os.path.join(args.tmp_dir, "cand_telemetry.json")

    np.savez(
        inputs_npz,
        x_probe=x_probe,
        cotangent=cotangent,
        small_1=small_edge["small_1"],
        perm_4=small_edge["edge_4"],
        perm_idx=small_edge["perm_idx"],
        x_shuffled=suite["observed"],
    )

    # ------------------------------------------------------------------
    # Execute candidate in isolated subprocess
    # ------------------------------------------------------------------
    child_env = os.environ.copy()
    child_env.update(
        {
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        }
    )
    child_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "candidate_exec.py")
    child_cmd = [
        sys.executable,
        child_script,
        "--workspace",
        args.workspace,
        "--inputs",
        inputs_npz,
        "--out-npz",
        cand_npz,
        "--out-json",
        cand_json,
    ]
    child_rc = -1
    child_timeout_hit = False
    try:
        proc = subprocess.run(
            child_cmd,
            env=child_env,
            capture_output=True,
            text=True,
            timeout=args.child_timeout,
        )
        child_rc = proc.returncode
        child_stderr = proc.stderr[-2000:] if proc.stderr else ""
    except subprocess.TimeoutExpired:
        child_timeout_hit = True
        child_stderr = f"Candidate execution exceeded timeout ({args.child_timeout}s)"

    telemetry = {}
    if os.path.isfile(cand_json):
        with open(cand_json, "r", encoding="utf-8") as fh:
            telemetry = json.load(fh)

    child_ok = (child_rc == 0) and (not child_timeout_hit) and bool(telemetry.get("ok")) and os.path.isfile(cand_npz)
    rec.add(
        "integrity_and_immutability",
        "candidate_subprocess_clean",
        child_ok,
        {
            "returncode": child_rc,
            "timeout": child_timeout_hit,
            "error": telemetry.get("error"),
            "stderr_tail": child_stderr,
        },
    )

    if not child_ok or model_prefix_bytes is None:
        # Record explicit failures for remaining families so report is complete
        for fam, cname in [
            ("receiver_vjp_probe", "probe_output_and_vjp"),
            ("interface_edge_and_invariance", "small_and_edge_batches"),
            ("anti_bypass_and_resource_budget", "hooks_and_memory_budget"),
            ("pooled_quality_sla", "pooled_384_metrics"),
        ]:
            rec.add(fam, cname, False, {"reason": "candidate_failed_or_prefix_invalid"})
        for rname, rfam in REGIME_SPECS:
            rec.add(rfam, rname, False, {"reason": "candidate_failed_or_prefix_invalid"})
        summary = rec.summarize()
        summary["elapsed_sec"] = time.perf_counter() - t_start
        _write_outputs(args.out_dir, summary)
        return 0

    # Check model & PyTorch settings preservation
    init_m = telemetry.get("init_model_state", {})
    post_m = telemetry.get("post_model_state", {})
    init_s = telemetry.get("init_settings", {})
    post_s = telemetry.get("post_settings", {})
    state_ok = all(init_m.values()) and all(post_m.values()) and (init_s == post_s) and bool(post_s.get("deterministic")) and int(post_s.get("num_threads", 99)) <= 2
    rec.add(
        "integrity_and_immutability",
        "runtime_state_and_settings_preserved",
        state_ok,
        {"init_model": init_m, "post_model": post_m, "init_settings": init_s, "post_settings": post_s},
    )

    cand_out = np.load(cand_npz)

    # ------------------------------------------------------------------
    # Instantiate completely isolated frozen reference EEGEncoder in parent
    # ------------------------------------------------------------------
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")
    ref_model = load_frozen_reference_encoder(
        model_prefix_bytes,
        os.path.join(args.workspace, "weights.bin"),
        device,
    )

    # ------------------------------------------------------------------
    # Family 2: Differentiable Two-Grid Receiver & VJP 7-Row Probe
    # ------------------------------------------------------------------
    x_ref = torch.from_numpy(x_probe).to(device).requires_grad_(True)
    cot_ref = torch.from_numpy(cotangent).to(device)
    f_ref = reference_receive(ref_model, x_ref)
    vjp_ref = torch.autograd.grad((f_ref * cot_ref).sum(), x_ref)[0]
    torch.cuda.synchronize()
    f_ref_np = f_ref.detach().cpu().numpy()
    vjp_ref_np = vjp_ref.detach().cpu().numpy()

    probe_tel = telemetry["probe"]
    f_cand_np = cand_out["f_probe"] if "f_probe" in cand_out else None
    vjp_cand_np = cand_out["vjp_probe"] if "vjp_probe" in cand_out else None

    if f_cand_np is not None:
        f_err = np.abs(f_cand_np.astype(np.float64) - f_ref_np.astype(np.float64))
        f_tol = VJP_ATOL + VJP_RTOL * np.abs(f_ref_np.astype(np.float64))
        f_match = bool(np.all(f_err <= f_tol))
        f_max_ratio = float(np.max(f_err / f_tol))
        f_max_abs = float(np.max(f_err))
    else:
        f_match, f_max_ratio, f_max_abs = False, float("inf"), float("inf")

    if vjp_cand_np is not None:
        v_err = np.abs(vjp_cand_np.astype(np.float64) - vjp_ref_np.astype(np.float64))
        v_tol = VJP_ATOL + VJP_RTOL * np.abs(vjp_ref_np.astype(np.float64))
        v_match = bool(np.all(v_err <= v_tol))
        v_max_ratio = float(np.max(v_err / v_tol))
        v_max_abs = float(np.max(v_err))
    else:
        v_match, v_max_ratio, v_max_abs = False, float("inf"), float("inf")

    probe_cnt = probe_tel["counters"]
    probe_hooks_ok = (
        probe_cnt["model_fwd_views"] >= 14
        and probe_cnt["model_fwd_nonpos_or_bad"] == 0
        and probe_cnt["cnn_cuda_calls"] >= 1
        and probe_cnt["tx_cuda_calls"] >= 1
    )

    rec.add(
        "receiver_vjp_probe",
        "probe_7_forward_match",
        bool(probe_tel["valid_tensor"] and f_match and probe_tel["input_unmutated"]),
        {"max_abs_err": f_max_abs, "max_err_over_tol": f_max_ratio},
    )
    rec.add(
        "receiver_vjp_probe",
        "probe_7_vjp_match",
        bool(probe_tel["vjp_valid_tensor"] and v_match and probe_tel["params_no_grad"]),
        {"max_abs_err": v_max_abs, "max_err_over_tol": v_max_ratio},
    )
    rec.add(
        "receiver_vjp_probe",
        "probe_7_cuda_forward_hooks",
        probe_hooks_ok,
        probe_cnt,
    )

    # ------------------------------------------------------------------
    # Family 3: Small Batches, Permutation/Statelessness, and Edge Stress
    # ------------------------------------------------------------------
    for case_name, arr_key, min_rows in [
        ("small_1", "q_small_1", 1),
        ("perm_a", "q_perm_a", 4),
        ("perm_b", "q_perm_b", 4),
    ]:
        ctel = telemetry[case_name]
        wf = _check_wire_format(cand_out[arr_key]) if arr_key in cand_out else {"ok": False}
        cnt = ctel["counters"]
        ok = (
            bool(ctel["valid_tensor"])
            and bool(ctel["input_unmutated"])
            and bool(wf["ok"])
            and cnt["receive_cuda_rows"] >= min_rows
            and cnt["model_fwd_views"] >= 2 * min_rows
            and cnt["model_fwd_views"] <= 448 * min_rows
            and cnt["cnn_cuda_calls"] >= 1
            and cnt["tx_cuda_calls"] >= 1
            and cnt["model_fwd_nonpos_or_bad"] == 0
        )
        rec.add(
            "interface_edge_and_invariance",
            f"batch_{case_name}_wire_and_hooks",
            ok,
            {
                "max_nnz": wf.get("max_nnz"),
                "max_abs_uv": wf.get("max_abs_uv"),
                "input_unmutated": ctel["input_unmutated"],
                "receive_cuda_rows": cnt["receive_cuda_rows"],
                "model_fwd_views": cnt["model_fwd_views"],
            },
        )

    # Check permutation consistency: perm_b metrics should stay close to perm_a metrics
    if "q_perm_a" in cand_out and "q_perm_b" in cand_out:
        ya = _decode_packet(cand_out["q_perm_a"])
        yb = _decode_packet(cand_out["q_perm_b"])
        perm_idx = small_edge["perm_idx"]
        sq_a = _compute_per_trace_sq_metrics(small_edge["edge_4"], ya, ref_model, device)
        sq_b = _compute_per_trace_sq_metrics(
            np.ascontiguousarray(small_edge["edge_4"][perm_idx]), yb, ref_model, device
        )
        ma = _aggregate_metrics(sq_a)
        mb = _aggregate_metrics(sq_b)
        # Reordered rows should yield consistent quality (guard against batch-order cheating)
        max_rel_diff = max(abs(ma[k] - mb[k]) / max(ma[k], mb[k], 0.05) for k in ("W", "H", "L", "T", "R0", "R48"))
        perm_ok = max_rel_diff <= 0.15
        rec.add(
            "interface_edge_and_invariance",
            "permutation_invariance_consistency",
            perm_ok,
            {"metrics_orig": ma, "metrics_perm": mb, "max_rel_diff": max_rel_diff},
        )
    else:
        rec.add("interface_edge_and_invariance", "permutation_invariance_consistency", False, {})

    # ------------------------------------------------------------------
    # Family 4: Anti-Bypass Execution & Memory/Resource Budget on 192-Batch
    # ------------------------------------------------------------------
    for i in range(2):
        q192_tel = telemetry[f"quality_{i}"]
        q192_cnt = q192_tel["counters"]
        anti_bypass_ok = (
            bool(q192_tel["valid_tensor"])
            and bool(q192_tel["input_unmutated"])
            and q192_cnt["receive_calls"] >= 1
            and q192_cnt["receive_cuda_rows"] >= 192
            and q192_cnt["model_fwd_calls"] >= 1
            and q192_cnt["model_fwd_views"] >= 384
            and q192_cnt["model_fwd_views"] <= 448 * 192
            and q192_cnt["model_fwd_nonpos_or_bad"] == 0
            and q192_cnt["cnn_cuda_calls"] >= 1
            and q192_cnt["tx_cuda_calls"] >= 1
        )
        rec.add(
            "anti_bypass_and_resource_budget",
            f"pack_{i}_cuda_receive_and_hooks",
            anti_bypass_ok,
            {**q192_cnt, "pack_192_sec": q192_tel["elapsed_sec"]},
        )

    res = telemetry.get("resources", {})
    gpu_res_bytes = int(res.get("cuda_max_memory_reserved_bytes", MAX_GPU_BYTES + 1))
    rss_bytes = int(res.get("ru_maxrss_kb", (MAX_TOTAL_BYTES // 1024) + 1)) * 1024
    mem_ok = (gpu_res_bytes <= MAX_GPU_BYTES) and (rss_bytes <= MAX_TOTAL_BYTES)
    rec.add(
        "anti_bypass_and_resource_budget",
        "memory_budget_gpu_2gib_total_3gib",
        mem_ok,
        {
            "gpu_reserved_mib": round(gpu_res_bytes / 1024**2, 2),
            "gpu_limit_mib": 2048.0,
            "total_rss_mib": round(rss_bytes / 1024**2, 2),
            "total_limit_mib": 3072.0,
        },
    )

    # ------------------------------------------------------------------
    # Families 5-9: Wire Format + Pooled SLA + All 6 Hidden Clinical Regimes
    # ------------------------------------------------------------------
    wf = _check_wire_format(cand_out["q_all"]) if "q_all" in cand_out else {"ok": False}
    rec.add(
        "pooled_quality_sla",
        "wire_format_384_slots_and_uv_bounds",
        bool(wf["ok"]),
        {
            "max_nnz": wf.get("max_nnz"),
            "max_abs_uv": wf.get("max_abs_uv"),
            "finite": wf.get("finite"),
        },
    )

    if wf.get("ok"):
        x_shuf = suite["x_shuffled"]
        rids = suite["regime_ids_shuffled"]
        fingerprint = _sha256_bytes(cand_out["q_all"].tobytes())
        sq = _compute_per_trace_sq_metrics(x_shuf, wf["y64"], ref_model, device)
        pooled = _aggregate_metrics(sq)
        pooled_pass = all(pooled[k] <= POOLED_LIMITS[k] for k in ("W", "H", "L", "T", "R0", "R48"))
        rec.add(
            "pooled_quality_sla",
            "pooled_384_metrics",
            pooled_pass,
            {
                "packet_sha256": fingerprint,
                "metrics": {k: round(v, 6) for k, v in pooled.items()},
                "limits": POOLED_LIMITS,
                "headroom_pct": {
                    k: round(100.0 * (POOLED_LIMITS[k] - pooled[k]) / POOLED_LIMITS[k], 2)
                    for k in ("W", "H", "L", "T", "R0", "R48")
                },
            },
        )

        for r_idx, (rname, rfam) in enumerate(REGIME_SPECS):
            mask = rids == r_idx
            rmet = _aggregate_metrics(sq, mask=mask)
            rpass = all(rmet[k] <= REGIME_LIMITS[r_idx][k] for k in ("W", "H", "L", "T", "R0", "R48"))
            rec.add(
                rfam,
                rname,
                rpass,
                {
                    "n_traces": int(np.sum(mask)),
                    "metrics": {k: round(v, 6) for k, v in rmet.items()},
                    "limits": REGIME_LIMITS[r_idx],
                    "headroom_pct": {
                        k: round(100.0 * (REGIME_LIMITS[r_idx][k] - rmet[k]) / REGIME_LIMITS[r_idx][k], 2)
                        for k in ("W", "H", "L", "T", "R0", "R48")
                    },
                },
            )
    else:
        rec.add("pooled_quality_sla", "pooled_384_metrics", False, {"reason": "wire_format_failed"})
        for rname, rfam in REGIME_SPECS:
            rec.add(rfam, rname, False, {"reason": "wire_format_failed"})

    summary = rec.summarize()
    summary["elapsed_sec"] = round(time.perf_counter() - t_start, 3)
    _write_outputs(args.out_dir, summary)
    return 0


def _write_outputs(out_dir: str, summary: dict) -> None:
    res_path = os.path.join(out_dir, "results.json")
    rew_path = os.path.join(out_dir, "reward.txt")
    with open(res_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    counts = summary["counts"]
    reward = "1.0\n" if (counts["total"] > 0 and counts["fail"] == 0) else "0.0\n"
    with open(rew_path, "w", encoding="utf-8") as fh:
        fh.write(reward)


if __name__ == "__main__":
    raise SystemExit(main())
