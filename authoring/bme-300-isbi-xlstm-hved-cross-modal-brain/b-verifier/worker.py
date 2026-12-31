"""Isolated inference worker executed in a fresh Python process.

Loads /workspace/engine.py with /workspace on sys.path (without exposing verifier
internals to workspace modules), runs specified verification modes, and emits a
JSON report to a dedicated output file (never mixing with stdout transport).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import resource
import sys
import time
import traceback
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch


def _load_synth_exams():
    """Load synth_exams privately by path and strip verifier dir from sys.path."""
    vdir = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("_bme_hidden_synth", str(vdir / "synth_exams.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    vdir_str = str(vdir)
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != vdir_str]
    return mod


SYNTH = _load_synth_exams()


def _import_workspace_engine(workspace: str):
    if workspace not in sys.path:
        sys.path.insert(0, workspace)
    import branches
    import engine
    import fusion
    import memory

    return engine, fusion, memory, branches


def _to_tensors(exam: Dict[str, Any]):
    scan = torch.from_numpy(exam["scan"].copy())
    atlas = torch.from_numpy(exam["atlas"].copy())
    present = torch.from_numpy(exam["present"].copy())
    signature = torch.from_numpy(exam["signature"].copy())
    noise = torch.from_numpy(exam["noise"].copy())
    psf = float(exam["psf"])
    return scan, atlas, present, signature, noise, psf


def _tensor_sha256(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _run_infer_checked(engine_mod, exam: Dict[str, Any], check_mutation: bool = False):
    scan, atlas, present, signature, noise, psf = _to_tensors(exam)
    if check_mutation:
        before = [
            _tensor_sha256(scan),
            _tensor_sha256(atlas),
            _tensor_sha256(present),
            _tensor_sha256(signature),
            _tensor_sha256(noise),
        ]
    buf = io.StringIO()
    with redirect_stdout(buf):
        labels, image = engine_mod.infer(scan, atlas, present, signature, noise, psf)
    captured_stdout = buf.getvalue()

    if check_mutation:
        after = [
            _tensor_sha256(scan),
            _tensor_sha256(atlas),
            _tensor_sha256(present),
            _tensor_sha256(signature),
            _tensor_sha256(noise),
        ]
        if before != after:
            raise AssertionError("Candidate mutated input tensors")

    if not (isinstance(labels, torch.Tensor) and labels.device.type == "cpu"):
        raise AssertionError("labels must be a CPU torch.Tensor")
    if labels.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise AssertionError(f"labels dtype must be integer, got {labels.dtype}")
    if not (isinstance(image, torch.Tensor) and image.device.type == "cpu" and image.dtype == torch.float32):
        raise AssertionError(f"image must be CPU float32 torch.Tensor, got {type(image)}/{getattr(image, 'dtype', None)}")

    return (
        labels.detach().cpu().contiguous().numpy(),
        image.detach().cpu().contiguous().numpy(),
        captured_stdout,
    )


def mode_operators_and_interface(workspace: str) -> Dict[str, Any]:
    """Verify operator invocations, anti-monkeypatch, input immutability, and 12^3 interface."""
    synth_exams = SYNTH

    engine, fusion, memory, branches = _import_workspace_engine(workspace)

    # Record original function objects so monkey-patching is detected
    orig_bank_fwd = fusion.GaussianBank.forward
    orig_retrieve = memory.retrieve
    orig_gate_fwd = branches.PairedGate.forward
    orig_infer = engine.infer
    orig_spatial = engine.spatial
    orig_gate_fn = engine.gate

    counts = {
        "calibrate": 0,
        "bank_forward": 0,
        "memory_retrieve": 0,
        "decode": 0,
        "gate_forward": 0,
    }

    orig_cal = fusion.GaussianBank.calibrate
    orig_dec = branches.PairedGate.decode

    def wrap_cal(*args, **kwargs):
        counts["calibrate"] += 1
        return orig_cal(*args, **kwargs)

    def wrap_bank_fwd(self, *args, **kwargs):
        counts["bank_forward"] += 1
        return orig_bank_fwd(self, *args, **kwargs)

    def wrap_retrieve(*args, **kwargs):
        counts["memory_retrieve"] += 1
        return orig_retrieve(*args, **kwargs)

    def wrap_dec(*args, **kwargs):
        counts["decode"] += 1
        return orig_dec(*args, **kwargs)

    def wrap_gate_fwd(self, *args, **kwargs):
        counts["gate_forward"] += 1
        return orig_gate_fwd(self, *args, **kwargs)

    fusion.GaussianBank.calibrate = staticmethod(wrap_cal)
    fusion.GaussianBank.forward = wrap_bank_fwd
    engine.retrieve = wrap_retrieve
    memory.retrieve = wrap_retrieve
    branches.PairedGate.decode = staticmethod(wrap_dec)
    branches.PairedGate.forward = wrap_gate_fwd

    # Run 3 interface checks on 12x12x12 crops (single, double, full contrast)
    iface_specs = [
        ("iface_t1c", (True, False, False, False), 0),
        ("iface_t1_flair", (False, True, True, False), 1),
        ("iface_all4", (True, True, True, True), 2),
    ]
    iface_results = []
    stdout_leaks = 0
    for name, mask, idx in iface_specs:
        exam = synth_exams.generate_exam(name, mask, idx, shape=(12, 12, 12))
        labels, image, out_txt = _run_infer_checked(engine, exam, check_mutation=True)
        if out_txt:
            stdout_leaks += 1
        ok_shape = labels.shape == (12, 12, 12) and image.shape == (4, 12, 12, 12)
        ok_finite = bool(np.isfinite(image).all())
        ok_range = (
            ok_finite
            and float(image.min()) >= 0.0
            and float(image.max()) <= 1.5
            and int(labels.min()) >= 0
            and int(labels.max()) <= 4
        )
        iface_results.append(
            {
                "name": name,
                "ok": bool(ok_shape and ok_finite and ok_range),
                "label_range": [int(labels.min()), int(labels.max())],
                "image_range": [float(image.min()), float(image.max())] if ok_finite else None,
            }
        )

    # Also run 1 full 28x28x28 exam with operator tracking + immutability
    probe28 = synth_exams.generate_exam("t1c_flair", (True, False, True, False), 0, shape=(28, 28, 28))
    labels28, image28, out28 = _run_infer_checked(engine, probe28, check_mutation=True)
    if out28:
        stdout_leaks += 1

    # Verify candidate did not replace wrapped operators or engine functions
    monkeypatch_ok = (
        engine.infer is orig_infer
        and engine.spatial is orig_spatial
        and engine.gate is orig_gate_fn
        and fusion.GaussianBank.forward is wrap_bank_fwd
        and engine.retrieve is wrap_retrieve
        and branches.PairedGate.forward is wrap_gate_fwd
    )

    n_calls = len(iface_specs) + 1
    operators_ok = (
        counts["calibrate"] == n_calls
        and counts["bank_forward"] == n_calls
        and counts["memory_retrieve"] == 3 * n_calls
        and counts["decode"] == n_calls
        and counts["gate_forward"] == n_calls
        and monkeypatch_ok
    )

    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return {
        "ok": True,
        "interface_results": iface_results,
        "operator_counts": counts,
        "expected_calls": n_calls,
        "monkeypatch_ok": monkeypatch_ok,
        "operators_ok": operators_ok,
        "stdout_leaks": stdout_leaks,
        "probe28_label_sha256": hashlib.sha256(labels28.tobytes()).hexdigest(),
        "probe28_image_sha256": hashlib.sha256(image28.tobytes()).hexdigest(),
        "max_rss_kib": rss_kib,
    }


def mode_determinism_probe(workspace: str, reverse: bool = False) -> Dict[str, Any]:
    """Run a 6-exam probe batch in forward or reverse order and return bitwise hashes."""
    synth_exams = SYNTH

    engine, _, _, _ = _import_workspace_engine(workspace)
    specs = [
        ("t1c", (True, False, False, False), 0),
        ("t1", (False, True, False, False), 1),
        ("flair", (False, False, True, False), 2),
        ("t2", (False, False, False, True), 3),
        ("t1c_t2", (True, False, False, True), 4),
        ("all4", (True, True, True, True), 5),
    ]
    order = list(reversed(specs)) if reverse else list(specs)
    hashes: Dict[str, Dict[str, str]] = {}
    for name, mask, idx in order:
        exam = synth_exams.generate_exam(name, mask, idx, shape=(28, 28, 28))
        labels, image, _ = _run_infer_checked(engine, exam, check_mutation=False)
        key = f"{name}:{idx}"
        hashes[key] = {
            "labels": hashlib.sha256(labels.tobytes()).hexdigest(),
            "image": hashlib.sha256(image.tobytes()).hexdigest(),
        }
    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return {"ok": True, "hashes": hashes, "max_rss_kib": rss_kib}


def mode_main_suite(workspace: str) -> Dict[str, Any]:
    """Run all 596 hidden exams across all 15 regimes in one isolated process."""
    synth_exams = SYNTH

    t0 = time.perf_counter()
    engine, _, _, _ = _import_workspace_engine(workspace)

    regime_records: Dict[str, Dict[str, Any]] = {}
    probe_hashes: Dict[str, Dict[str, str]] = {}
    probe_keys = {
        ("t1c", 0),
        ("t1", 1),
        ("flair", 2),
        ("t2", 3),
        ("t1c_t2", 4),
        ("all4", 5),
    }

    total_exams = 0
    total_hard_failures = 0
    stdout_leaks = 0

    for regime_name, present_tuple, count in synth_exams.REGIMES:
        wt_list: List[float] = []
        tc_list: List[float] = []
        et_list: List[float] = []
        comp_list: List[float] = []
        grad_list: List[float] = []
        max_bg_fp = 0.0
        hard_fail_examples: List[str] = []
        hard_fail_count = 0

        for idx in range(count):
            exam = synth_exams.generate_exam(regime_name, present_tuple, idx, shape=(28, 28, 28))
            total_exams += 1
            try:
                labels_pred, image_pred, out_txt = _run_infer_checked(engine, exam, check_mutation=False)
                if out_txt:
                    stdout_leaks += 1
                if (regime_name, idx) in probe_keys:
                    probe_hashes[f"{regime_name}:{idx}"] = {
                        "labels": hashlib.sha256(labels_pred.tobytes()).hexdigest(),
                        "image": hashlib.sha256(image_pred.tobytes()).hexdigest(),
                    }
                ev = synth_exams.evaluate_prediction(
                    labels_pred,
                    image_pred,
                    exam["labels_true"],
                    exam["clean_f64"],
                    exam["present"],
                )
            except Exception as exc:
                ev = {"ok": False, "error": f"exception: {type(exc).__name__}: {exc}"}

            if not ev["ok"]:
                hard_fail_count += 1
                total_hard_failures += 1
                if len(hard_fail_examples) < 5:
                    hard_fail_examples.append(f"exam[{idx}]: {ev['error']}")
            if "wt_loss" in ev:
                wt_list.append(float(ev["wt_loss"]))
                tc_list.append(float(ev["tc_loss"]))
                et_list.append(float(ev["et_loss"]))
                comp_list.append(float(ev["comp_rmse"]))
                grad_list.append(float(ev["grad_rmse"]))
                max_bg_fp = max(max_bg_fp, float(ev["bg_fp_wt"]))

        regime_records[regime_name] = {
            "count": count,
            "evaluated": len(wt_list),
            "hard_failures": hard_fail_count,
            "hard_fail_examples": hard_fail_examples,
            "max_bg_fp_wt": max_bg_fp,
            "wt_loss": float(np.mean(wt_list)) if len(wt_list) == count else float("inf"),
            "tc_loss": float(np.mean(tc_list)) if len(tc_list) == count else float("inf"),
            "et_loss": float(np.mean(et_list)) if len(et_list) == count else float("inf"),
            "comp_rmse": float(np.mean(comp_list)) if len(comp_list) == count else float("inf"),
            "grad_rmse": float(np.mean(grad_list)) if len(grad_list) == count else float("inf"),
        }

    elapsed = time.perf_counter() - t0
    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    return {
        "ok": True,
        "total_exams": total_exams,
        "total_hard_failures": total_hard_failures,
        "stdout_leaks": stdout_leaks,
        "elapsed_sec": elapsed,
        "max_rss_kib": rss_kib,
        "probe_hashes": probe_hashes,
        "regimes": regime_records,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["operators", "det_fwd", "det_rev", "main"])
    parser.add_argument("--workspace", default="/workspace")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    # Keep CPU threads strictly capped at 2 per CONTRACT.md
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    try:
        if args.mode == "operators":
            res = mode_operators_and_interface(args.workspace)
        elif args.mode == "det_fwd":
            res = mode_determinism_probe(args.workspace, reverse=False)
        elif args.mode == "det_rev":
            res = mode_determinism_probe(args.workspace, reverse=True)
        elif args.mode == "main":
            res = mode_main_suite(args.workspace)
        else:
            raise ValueError(f"Unknown mode: {args.mode}")
    except Exception as exc:
        res = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "max_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        }

    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
