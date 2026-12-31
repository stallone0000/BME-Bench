"""Isolated worker subprocess that imports /workspace/engine.infer and grades all exams."""
import argparse
import hashlib
import io
import json
import os
import pathlib
import resource
import sys
import time
import traceback
import numpy as np
import torch


def get_peak_rss_kib() -> int:
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        rss = max(rss, int(parts[1]))
    except OSError:
        pass
    return rss


def eval_single_exam(lab_t: torch.Tensor, img_t: torch.Tensor, ex: dict) -> dict:
    """Validate outputs and compute exact float64 losses per CONTRACT.md."""
    errors = []
    shape = ex["labels"].shape
    if not isinstance(lab_t, torch.Tensor) or lab_t.device.type != "cpu" or tuple(lab_t.shape) != shape:
        errors.append(f"invalid_label_tensor:{type(lab_t).__name__}:{getattr(lab_t, 'shape', None)}")
    if (
        not isinstance(img_t, torch.Tensor)
        or img_t.dtype != torch.float32
        or img_t.device.type != "cpu"
        or tuple(img_t.shape) != (4, *shape)
    ):
        errors.append(f"invalid_image_tensor:{type(img_t).__name__}:{getattr(img_t, 'dtype', None)}:{getattr(img_t, 'shape', None)}")

    if errors:
        return {"ok": False, "errors": errors}

    if not torch.isfinite(img_t).all():
        errors.append("nonfinite_image")
    if lab_t.is_floating_point():
        if not torch.isfinite(lab_t).all() or not torch.equal(lab_t, lab_t.floor()):
            errors.append("noninteger_labels")

    lab_np = lab_t.detach().cpu().numpy().astype(np.int64, copy=False)
    img_f32 = img_t.detach().cpu().numpy()
    if lab_np.min() < 0 or lab_np.max() > 4:
        errors.append(f"label_out_of_range:[{int(lab_np.min())},{int(lab_np.max())}]")
    img_min = float(np.nanmin(img_f32))
    img_max = float(np.nanmax(img_f32))
    if not (np.isfinite(img_min) and np.isfinite(img_max)) or img_min < 0.0 or img_max > 1.5:
        errors.append(f"image_out_of_range:[{img_min:.6f},{img_max:.6f}]")

    true_lab = ex["labels"]
    clean_f64 = ex["clean"]
    present = ex["present"]

    pred_et = (lab_np == 3)
    pred_tc = (lab_np == 1) | (lab_np == 3)
    pred_wt = (lab_np == 1) | (lab_np == 2) | (lab_np == 3)

    # Verify nested ET <= TC <= WT explicitly
    if np.any(pred_et & (~pred_tc)) or np.any(pred_tc & (~pred_wt)):
        errors.append("non_nested_regions")

    true_et = (true_lab == 3)
    true_tc = (true_lab == 1) | (true_lab == 3)
    true_wt = (true_lab == 1) | (true_lab == 2) | (true_lab == 3)

    if not np.any(pred_wt & true_wt):
        errors.append("empty_wt_intersection")
    if not np.any(pred_tc & true_tc):
        errors.append("empty_tc_intersection")
    if not np.any(pred_et & true_et):
        errors.append("empty_et_intersection")

    true_bg = (true_lab == 0)
    fp0 = float(np.sum(true_bg & pred_wt) / max(1, int(np.sum(true_bg))))
    if fp0 > 0.02:
        errors.append(f"fp0_exceeds_0.02:{fp0:.6f}")

    def dice_loss(p: np.ndarray, t: np.ndarray) -> float:
        sym_diff = int(np.sum(p ^ t))
        denom = max(1, int(np.sum(p)) + int(np.sum(t)))
        return float(sym_diff / denom)

    wt_loss = dice_loss(pred_wt, true_wt)
    tc_loss = dice_loss(pred_tc, true_tc)
    et_loss = dice_loss(pred_et, true_et)

    img_f64 = img_f32.astype(np.float64)
    R = (true_lab != 0)
    chs = np.where(~present)[0] if np.any(~present) else np.arange(4)
    diff_comp = img_f64[chs][:, R] - clean_f64[chs][:, R]
    comp_rmse = float(np.sqrt(np.mean(diff_comp * diff_comp)))

    e = img_f64 - clean_f64
    dz = e[:, 1:, :, :] - e[:, :-1, :, :]
    dy = e[:, :, 1:, :] - e[:, :, :-1, :]
    dx = e[:, :, :, 1:] - e[:, :, :, :-1]
    rz = R[:-1, :, :]
    ry = R[:, :-1, :]
    rx = R[:, :, :-1]
    ssq = float(np.sum(dz[:, rz] ** 2) + np.sum(dy[:, ry] ** 2) + np.sum(dx[:, rx] ** 2))
    n_edges = 4 * (int(np.sum(rz)) + int(np.sum(ry)) + int(np.sum(rx)))
    grad_rmse = float(np.sqrt(ssq / max(1, n_edges)))

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "fp0": fp0,
        "wt_loss": wt_loss,
        "tc_loss": tc_loss,
        "et_loss": et_loss,
        "comp_rmse": comp_rmse,
        "grad_rmse": grad_rmse,
        "img_min": img_min,
        "img_max": img_max,
    }


def tensor_digest(lab_t: torch.Tensor, img_t: torch.Tensor) -> str:
    h = hashlib.sha256()
    h.update(lab_t.detach().cpu().contiguous().numpy().astype(np.int64).tobytes())
    h.update(img_t.detach().cpu().contiguous().numpy().astype(np.float32).tobytes())
    return h.hexdigest()


def run_infer_quiet(infer_fn, ex: dict):
    scan_t = torch.from_numpy(ex["scan"].copy())
    atlas_t = torch.from_numpy(ex["atlas"].copy())
    present_t = torch.from_numpy(ex["present"].copy())
    sig_t = torch.from_numpy(ex["signature"].copy())
    noise_t = torch.from_numpy(ex["noise"].copy())
    psf = float(ex["psf"])

    buf = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = buf
    try:
        lab_t, img_t = infer_fn(scan_t, atlas_t, present_t, sig_t, noise_t, psf)
    finally:
        sys.stdout = old_stdout
    return lab_t, img_t, buf.getvalue(), (scan_t, atlas_t, present_t, sig_t, noise_t)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="/workspace")
    parser.add_argument("--tests-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=["full", "cross_proc"], default="full")
    args = parser.parse_args()

    torch.set_num_threads(2)
    sys.path.insert(0, args.tests_dir)
    import phantom_gen as pg

    # Put /workspace first on sys.path (matching CONTRACT.md)
    sys.path.insert(0, args.workspace)

    result = {
        "mode": args.mode,
        "ok": True,
        "fatal_error": None,
        "integrity": {},
        "exams": [],
        "cross_proc_digests": {},
        "timing": {},
        "peak_rss_kib": 0,
        "cuda_initialized": False,
    }

    try:
        t0 = time.monotonic()
        import engine
        import fusion
        import memory
        import branches

        ws_real = str(pathlib.Path(args.workspace).resolve())
        for mod_name, mod in [("engine", engine), ("fusion", fusion), ("memory", memory), ("branches", branches)]:
            mf = str(pathlib.Path(getattr(mod, "__file__", "")).resolve())
            if not mf.startswith(ws_real + os.sep):
                raise RuntimeError(f"Module {mod_name} imported outside workspace: {mf}")

        # Snapshot core function identities & bytecode BEFORE any candidate code executes
        orig_refs = {
            "engine.infer": (engine.infer, engine.infer.__code__.co_code),
            "engine.gate": (engine.gate, engine.gate.__code__.co_code),
            "engine.spatial": (engine.spatial, engine.spatial.__code__.co_code),
            "engine.check": (engine.check, engine.check.__code__.co_code),
            "GaussianBank.forward": (fusion.GaussianBank.forward, fusion.GaussianBank.forward.__code__.co_code),
            "memory.retrieve": (memory.retrieve, memory.retrieve.__code__.co_code),
            "PairedGate.forward": (branches.PairedGate.forward, branches.PairedGate.forward.__code__.co_code),
        }

        if args.mode == "cross_proc":
            # Run 2 fixed exams in an isolated second process for cross-process determinism check
            suite = pg.generate_suite()
            for idx in (0, 255):
                ex = suite[idx]
                lab_t, img_t, printed, _ = run_infer_quiet(engine.infer, ex)
                result["cross_proc_digests"][ex["exam_id"]] = tensor_digest(lab_t, img_t)
            result["peak_rss_kib"] = get_peak_rss_kib()
            result["cuda_initialized"] = bool(torch.cuda.is_initialized())
            with open(args.output, "w", encoding="utf-8") as fh:
                json.dump(result, fh)
            return

        # 1. Smoke-size exam (12x12x12) + sys.setprofile anti-bypass execution proof
        smoke_ex = pg.generate_smoke_exam(seed=999001)
        called_codes = set()
        expected_codes = {
            "GaussianBank.calibrate": fusion.GaussianBank.calibrate.__code__,
            "GaussianBank.forward": fusion.GaussianBank.forward.__code__,
            "memory.retrieve": memory.retrieve.__code__,
            "PairedGate.decode": branches.PairedGate.decode.__code__,
            "PairedGate.forward": branches.PairedGate.forward.__code__,
            "engine.spatial": engine.spatial.__code__,
        }

        def profiler(frame, event, arg):
            if event == "call":
                c = frame.f_code
                for name, target_c in expected_codes.items():
                    if c is target_c:
                        called_codes.add(name)

        sys.setprofile(profiler)
        try:
            s_lab, s_img, s_stdout, _ = run_infer_quiet(engine.infer, smoke_ex)
        finally:
            sys.setprofile(None)

        smoke_ok = (
            isinstance(s_lab, torch.Tensor)
            and tuple(s_lab.shape) == (12, 12, 12)
            and isinstance(s_img, torch.Tensor)
            and tuple(s_img.shape) == (4, 12, 12, 12)
            and bool(torch.isfinite(s_img).all())
            and float(s_img.min()) >= 0.0
            and float(s_img.max()) <= 1.5
            and int(s_lab.min()) >= 0
            and int(s_lab.max()) <= 4
        )
        missing_calls = sorted(set(expected_codes.keys()) - called_codes)
        result["integrity"]["smoke_shape_ok"] = smoke_ok
        result["integrity"]["antibypass_calls_ok"] = (len(missing_calls) == 0)
        result["integrity"]["missing_calls"] = missing_calls

        # 2. Generate full 262-exam hidden suite
        t_gen0 = time.monotonic()
        suite = pg.generate_suite()
        t_gen = time.monotonic() - t_gen0

        stdout_polluted_exams = []
        immutability_failures = []
        probe_immut_indices = {0, 80, 104, 128, 252}
        det_indices = [0, 80, 152, 255]
        det_digests = {}

        t_inf0 = time.monotonic()
        for ex in suite:
            idx = ex["index"]
            if idx in probe_immut_indices:
                orig_scan = torch.from_numpy(ex["scan"].copy())
                orig_atlas = torch.from_numpy(ex["atlas"].copy())
                orig_present = torch.from_numpy(ex["present"].copy())
                orig_sig = torch.from_numpy(ex["signature"].copy())
                orig_noise = torch.from_numpy(ex["noise"].copy())
            lab_t, img_t, printed, passed_tensors = run_infer_quiet(engine.infer, ex)
            if printed:
                stdout_polluted_exams.append(ex["exam_id"])
            if idx in probe_immut_indices:
                s_p, a_p, pr_p, sg_p, n_p = passed_tensors
                if not (
                    torch.equal(s_p, orig_scan)
                    and torch.equal(a_p, orig_atlas)
                    and torch.equal(pr_p, orig_present)
                    and torch.equal(sg_p, orig_sig)
                    and torch.equal(n_p, orig_noise)
                ):
                    immutability_failures.append(ex["exam_id"])

            if idx in det_indices:
                det_digests[ex["exam_id"]] = tensor_digest(lab_t, img_t)
            if idx in (0, 255):
                result["cross_proc_digests"][ex["exam_id"]] = tensor_digest(lab_t, img_t)

            ev = eval_single_exam(lab_t, img_t, ex)
            ev["exam_id"] = ex["exam_id"]
            ev["regime"] = ex["regime"]
            ev["family"] = ex["family"]
            result["exams"].append(ev)

        t_inf = time.monotonic() - t_inf0

        # 3. Reversed-order determinism & no hidden state check
        det_failures = []
        for idx in reversed(det_indices):
            ex = suite[idx]
            lab_t, img_t, printed, _ = run_infer_quiet(engine.infer, ex)
            if printed:
                stdout_polluted_exams.append(f"det_{ex['exam_id']}")
            dig = tensor_digest(lab_t, img_t)
            if dig != det_digests[ex["exam_id"]]:
                det_failures.append(ex["exam_id"])

        # 4. Post-run anti-monkeypatch check
        cur_refs = {
            "engine.infer": (engine.infer, getattr(getattr(engine.infer, "__code__", None), "co_code", None)),
            "engine.gate": (engine.gate, getattr(getattr(engine.gate, "__code__", None), "co_code", None)),
            "engine.spatial": (engine.spatial, getattr(getattr(engine.spatial, "__code__", None), "co_code", None)),
            "engine.check": (engine.check, getattr(getattr(engine.check, "__code__", None), "co_code", None)),
            "GaussianBank.forward": (
                fusion.GaussianBank.forward,
                getattr(getattr(fusion.GaussianBank.forward, "__code__", None), "co_code", None),
            ),
            "memory.retrieve": (memory.retrieve, getattr(getattr(memory.retrieve, "__code__", None), "co_code", None)),
            "PairedGate.forward": (
                branches.PairedGate.forward,
                getattr(getattr(branches.PairedGate.forward, "__code__", None), "co_code", None),
            ),
        }
        monkeypatched = [
            k for k in orig_refs
            if (cur_refs[k][0] is not orig_refs[k][0]) or (cur_refs[k][1] != orig_refs[k][1])
        ]

        result["integrity"]["no_monkeypatch_ok"] = (len(monkeypatched) == 0)
        result["integrity"]["monkeypatched"] = monkeypatched
        result["integrity"]["input_immutability_ok"] = (len(immutability_failures) == 0)
        result["integrity"]["immutability_failures"] = immutability_failures
        result["integrity"]["determinism_inproc_ok"] = (len(det_failures) == 0)
        result["integrity"]["det_failures"] = det_failures
        result["integrity"]["stdout_clean_ok"] = (len(stdout_polluted_exams) == 0 and len(s_stdout) == 0)
        result["integrity"]["stdout_polluted_count"] = len(stdout_polluted_exams) + (1 if s_stdout else 0)

        result["peak_rss_kib"] = get_peak_rss_kib()
        result["cuda_initialized"] = bool(torch.cuda.is_initialized())
        result["timing"] = {
            "gen_sec": round(t_gen, 3),
            "infer_262_sec": round(t_inf, 3),
            "total_worker_sec": round(time.monotonic() - t0, 3),
        }
    except Exception as exc:
        result["ok"] = False
        result["fatal_error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        result["peak_rss_kib"] = get_peak_rss_kib()

    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(result, fh)


if __name__ == "__main__":
    main()
