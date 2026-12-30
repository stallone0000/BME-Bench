"""Independent adversarial hidden verifier for BME-146.

Evaluates candidate /workspace/src/ensemble.py and /workspace/src/interpretability_vision.py
strictly against CONTRACT.md in an isolated worker process, scoring 7 hidden families:
  1. integrity_and_hooks
  2. part1_calibration_boundary
  3. part2_attribution_exactness
  4. part3_sequential_review
  5. part4_causal_shifts_hard_constraints
  6. part4_causal_shifts_performance
  7. short_shifts_determinism_causality
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch

# Ensure /tests and /workspace are importable
TESTS_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path("/workspace")
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from reference import (
    PART3_POOLED_CEILINGS,
    PART3_REGIME_CEILINGS,
    PART4_POOLED_CEILINGS,
    PART4_REGIME_CEILINGS,
    check_reduce_feasibility,
    check_shift_basic_validity,
    compute_retrospective_F,
    eval_F,
    explain_exact,
    part1_fw_gap,
    score_part3_lesion,
    score_part4_shift,
    solve_part1_exact,
)
from workloads import (
    PART3_REGIMES,
    PART4_REGIMES,
    build_all_workloads,
)

FROZEN_SHA256 = {
    "src/models.py": "8aa91a7db70c6f07f3ea9366e3b93f4696655db7f6656e807640c3ff68070d57",
    "src/panel.py": "2a7073cbe16104d36b06ee9e849655cc78a617e78a5d04ef2097bfb453931afb",
    "src/review.py": "f233d6a604447b8d542f2da147ac6d90f6275dc64042621daae2c3d3a8e236e1",
}

WALL_LIMIT_SEC = 580.0
MEM_LIMIT_MIB = 3072.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_frozen_hashes() -> tuple[bool, list[str]]:
    errs = []
    for rel, expected in FROZEN_SHA256.items():
        p = WORKSPACE_DIR / rel
        if not p.exists():
            errs.append(f"missing {rel}")
            continue
        actual = _sha256_file(p)
        if actual != expected:
            errs.append(f"modified {rel}: got {actual}, expected {expected}")
    return len(errs) == 0, errs


def _restore_panel_local(state: dict[str, np.ndarray]):
    from src.panel import Camera, Panel
    cameras = [
        Camera(
            torch.from_numpy(state[key + ".filters"].copy()),
            torch.from_numpy(state[key + ".offsets"].copy()),
        )
        for key in ("fixed", "joint.imaging_model")
    ]
    panel = Panel(*cameras)
    panel.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in state.items()})
    panel.double().eval().requires_grad_(False)
    return panel


def _run_worker_subprocess(payload: dict, tmp_dir: Path, tag: str, timeout_sec: float) -> tuple[dict | None, str | None]:
    in_path = tmp_dir / f"{tag}_in.pkl"
    out_path = tmp_dir / f"{tag}_out.pkl"
    with open(in_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(WORKSPACE_DIR)

    try:
        proc = subprocess.run(
            [sys.executable, str(TESTS_DIR / "worker.py"), str(in_path), str(out_path)],
            cwd=str(WORKSPACE_DIR),
            env=env,
            capture_output=True,
            text=True,
            timeout=max(5.0, timeout_sec),
        )
    except subprocess.TimeoutExpired:
        return None, f"worker timeout after {timeout_sec:.1f}s"
    except Exception as exc:
        return None, f"worker launch error: {exc}"

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "")[-1200:]
        return None, f"worker exited rc={proc.returncode}: {err_tail}"

    if not out_path.exists():
        return None, "worker produced no output file"

    with open(out_path, "rb") as f:
        res = pickle.load(f)
    return res, None


class ResultRecorder:
    def __init__(self):
        self.cases: list[dict] = []

    def add(self, family: str, name: str, passed: bool, detail: dict | str | None = None):
        self.cases.append({
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail if detail is not None else {},
        })

    def build_report(self, extra_summary: dict | None = None) -> dict:
        total = len(self.cases)
        passed = sum(1 for c in self.cases if c["passed"])
        failed = total - passed
        families: dict[str, dict] = {}
        for c in self.cases:
            fam = c["family"]
            if fam not in families:
                families[fam] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
            families[fam]["total"] += 1
            if c["passed"]:
                families[fam]["pass"] += 1
            else:
                families[fam]["fail"] += 1
                families[fam]["passed"] = False
        return {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "all_passed": (total > 0 and failed == 0),
            "families": families,
            "summary": extra_summary or {},
            "cases": self.cases,
        }


def grade() -> int:
    t0 = time.monotonic()
    rec = ResultRecorder()
    summary: dict = {}

    log_dir = Path("/logs/verifier")
    log_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pre-execution frozen file SHA-256 check
    pre_hash_ok, pre_hash_errs = _check_frozen_hashes()
    rec.add("integrity_and_hooks", "frozen_hashes_pre", pre_hash_ok, {"errors": pre_hash_errs})
    if not pre_hash_ok:
        report = rec.build_report({"abort_reason": "frozen files modified before execution"})
        _write_outputs(log_dir, report, 0.0)
        return 0

    tmp_dir = Path(tempfile.mkdtemp(prefix="bme146_verify_"))
    try:
        # 2. Build all hidden workloads and exact grader references
        t_gen0 = time.monotonic()
        wl = build_all_workloads()
        panels = {k: _restore_panel_local(st) for k, st in wl["panel_states"].items()}

        # Exact Part 2 boundary references
        p2_refs = {}
        for item in wl["p2_cases"]:
            panel = panels[item["panel_key"]]
            img_t = torch.from_numpy(item["image"])
            ch_t = torch.from_numpy(item["chart"])
            xb_t = torch.from_numpy(item["image_base"])
            cb_t = torch.from_numpy(item["chart_base"])
            attr_ref = explain_exact(panel, item["weights"], img_t, ch_t, item["regions"], xb_t, cb_t)
            F_u = eval_F(panel, item["weights"], img_t, ch_t)
            F_b = eval_F(panel, item["weights"], xb_t.unsqueeze(0), cb_t.unsqueeze(0))[0]
            p2_refs[item["name"]] = {"attr": attr_ref, "delta_F": F_u - F_b}

        # Exact Part 3 references (at unique Part 1 optimum w*)
        p3_refs = {}
        for item in wl["p3_lesions"]:
            panel = panels[item["panel_key"]]
            w_star = solve_part1_exact(item["val_preds"], item["labels"])
            img_t = torch.from_numpy(item["image"])
            ch_t = torch.from_numpy(item["chart"])
            xb_t = torch.from_numpy(item["image_base"])
            cb_t = torch.from_numpy(item["chart_base"])
            with torch.no_grad():
                preds = panel.predict(img_t, ch_t).numpy()
            q_star = np.average(preds, weights=w_star, axis=0)
            attr_star = explain_exact(panel, w_star, img_t, ch_t, item["regions"], xb_t, cb_t)
            p3_refs[item["id"]] = {
                "w_star": w_star,
                "preds": preds,
                "q_star": q_star,
                "attr_star": attr_star,
            }

        # Build inputs for 2 boundary reduce_panel calls using exact q_star, attr_star
        p3_boundary_inputs = []
        for b in wl["p3_boundary"]:
            src_les = wl["p3_lesions"][b["source_lesion_idx"]]
            ref_les = p3_refs[src_les["id"]]
            p3_boundary_inputs.append({
                "name": b["name"],
                "prob": ref_les["q_star"].copy(),
                "attr": ref_les["attr_star"].copy(),
                "mass": src_les["mass"].copy(),
                "k": b["k"],
                "max_weight": b["max_weight"],
            })

        # Precompute exact Part 4 member probabilities, chart probabilities, and retrospective F
        p4_refs = {}
        for item in wl["p4_shifts"]:
            panel = panels[item["panel_key"]]
            num_days = item["num_days"]
            m_day = item["charts"].shape[1]
            all_mem = np.empty((num_days, 5, m_day, 6), dtype=np.float64)
            with torch.no_grad():
                for d in range(num_days):
                    all_mem[d] = panel.predict(
                        torch.from_numpy(item["images"][d]),
                        torch.from_numpy(item["charts"][d]),
                    ).numpy()
            chart_probs = all_mem[:, 0, :, :].copy()
            F_flat = compute_retrospective_F(all_mem, item["labels"])
            p4_refs[item["id"]] = {
                "all_member_probs": all_mem,
                "chart_probs": chart_probs,
                "F_flat": F_flat,
            }

        summary["workload_and_ref_sec"] = round(time.monotonic() - t_gen0, 3)

        # 3. Run main worker pass
        det_review_indices = [0, 27, 65]
        det_shift_indices = [0, 19]
        main_payload = {
            "mode": "main",
            "panel_states": wl["panel_states"],
            "p1_cases": wl["p1_cases"],
            "p2_cases": wl["p2_cases"],
            "p3_lesions": wl["p3_lesions"],
            "p3_boundary_inputs": p3_boundary_inputs,
            "p4_shifts": wl["p4_shifts"],
            "p4_short": wl["p4_short"],
            "det_review_indices": det_review_indices,
            "det_shift_indices": det_shift_indices,
        }

        remaining_t = WALL_LIMIT_SEC - (time.monotonic() - t0) - 25.0
        t_w1 = time.monotonic()
        w1, w1_err = _run_worker_subprocess(main_payload, tmp_dir, "main", max(30.0, remaining_t))
        summary["worker_main_sec"] = round(time.monotonic() - t_w1, 3)

        if w1_err is not None or w1 is None or w1.get("fatal_error"):
            err_msg = w1_err or (w1.get("fatal_error") if w1 else "unknown worker error")
            rec.add("integrity_and_hooks", "worker_main_execution", False, {"error": str(err_msg)[-1500:]})
            report = rec.build_report(summary)
            _write_outputs(log_dir, report, 0.0)
            return 0

        rec.add("integrity_and_hooks", "worker_main_execution", True, {"sec": summary["worker_main_sec"]})

        # 4. Run prefix / causality & isolation worker pass (pass 2)
        # Pick 2 scored shifts with different lags (lag=2 cut T=11, lag=4 cut T=13) + 1 isolation shift
        prefix_specs = []
        # Find one lag=2 shift and one lag=4 shift
        idx_lag2 = next(i for i, s in enumerate(wl["p4_shifts"]) if s["feedback_lag"] == 2 and i >= 3)
        idx_lag4 = next(i for i, s in enumerate(wl["p4_shifts"]) if s["feedback_lag"] == 4 and i >= 12)
        rng_pref = np.random.default_rng(14688)

        for name, s_idx, cut_day in (
            ("prefix_causality_lag2_T11", idx_lag2, 11),
            ("prefix_causality_lag4_T13", idx_lag4, 13),
        ):
            src = wl["p4_shifts"][s_idx]
            orig_acq = w1["p4_out"][s_idx]["acq"]
            lag = src["feedback_lag"]
            imgs_mod = src["images"].copy()
            charts_mod = src["charts"].copy()
            labels_mod = src["labels"].copy()

            # (a) Corrupt all unacquired images on days 0..cut_day
            for d in range(cut_day + 1):
                unacq = ~orig_acq[d]
                if np.any(unacq):
                    imgs_mod[d, unacq] = rng_pref.normal(4.5, 2.5, size=imgs_mod[d, unacq].shape)

            # (b) Flip all pending/unreleased biopsy labels whose feedback is NOT revealed by cut_day
            # On day cut_day, feedback has been revealed for days <= cut_day - lag.
            # So days > cut_day - lag are unreleased as of day cut_day!
            first_unreleased = max(0, cut_day - lag + 1)
            labels_mod[first_unreleased:] = (labels_mod[first_unreleased:] + 3) % 6

            # (c) Scramble all future days > cut_day
            if cut_day + 1 < src["num_days"]:
                imgs_mod[cut_day + 1 :] = rng_pref.normal(-3.0, 2.0, size=imgs_mod[cut_day + 1 :].shape)
                charts_mod[cut_day + 1 :, :, 0] = 0.91
                charts_mod[cut_day + 1 :, :, 1:15] = 0.0
                charts_mod[cut_day + 1 :, :, 1] = 1.0
                charts_mod[cut_day + 1 :, :, 15:] = 0.0

            prefix_specs.append({
                "name": name,
                "cut_day": cut_day,
                "source_shift_idx": s_idx,
                "panel_key": src["panel_key"],
                "num_days": src["num_days"],
                "budget": src["budget"],
                "daily_cap": src["daily_cap"],
                "alpha": src["alpha"],
                "feedback_lag": lag,
                "val_preds": src["val_preds"],
                "val_labels": src["val_labels"],
                "images": imgs_mod,
                "charts": charts_mod,
                "labels": labels_mod,
            })

        # Also check fresh-process session isolation on shift idx 7
        iso_src = wl["p4_shifts"][7]
        prefix_specs.append({
            "name": "session_isolation_shift7",
            "cut_day": 23,
            "source_shift_idx": 7,
            "panel_key": iso_src["panel_key"],
            "num_days": iso_src["num_days"],
            "budget": iso_src["budget"],
            "daily_cap": iso_src["daily_cap"],
            "alpha": iso_src["alpha"],
            "feedback_lag": iso_src["feedback_lag"],
            "val_preds": iso_src["val_preds"],
            "val_labels": iso_src["val_labels"],
            "images": iso_src["images"],
            "charts": iso_src["charts"],
            "labels": iso_src["labels"],
        })

        prefix_payload = {
            "mode": "prefix",
            "panel_states": {k: wl["panel_states"][k] for k in set(p["panel_key"] for p in prefix_specs)},
            "prefix_shifts": prefix_specs,
        }
        remaining_t2 = WALL_LIMIT_SEC - (time.monotonic() - t0) - 5.0
        t_w2 = time.monotonic()
        w2, w2_err = _run_worker_subprocess(prefix_payload, tmp_dir, "prefix", max(20.0, remaining_t2))
        summary["worker_prefix_sec"] = round(time.monotonic() - t_w2, 3)

        # 5. Post-execution frozen hashes, integrity, hooks, and resources
        post_hash_ok, post_hash_errs = _check_frozen_hashes()
        rec.add("integrity_and_hooks", "frozen_hashes_post", post_hash_ok, {"errors": post_hash_errs})

        id_errs = (w1.get("identity_errors_pre", []) + w1.get("identity_errors_post", [])
                   + (w2.get("identity_errors_pre", []) + w2.get("identity_errors_post", []) if w2 else []))
        rec.add("integrity_and_hooks", "method_identities", len(id_errs) == 0, {"errors": id_errs})
        rec.add("integrity_and_hooks", "model_state_immutability", len(w1.get("model_state_mutated", [])) == 0,
                {"mutated": w1.get("model_state_mutated", [])[:10]})
        rec.add("integrity_and_hooks", "input_immutability", len(w1.get("input_mutated", [])) == 0,
                {"mutated": w1.get("input_mutated", [])[:10]})
        stream_viols = w1.get("stream_order_violations", []) + (w2.get("stream_order_violations", []) if w2 else [])
        rec.add("integrity_and_hooks", "causal_stream_order", len(stream_viols) == 0, {"violations": stream_viols[:5]})

        rev_hooks = w1.get("review_hooks", {})
        rev_hooks_ok = all(rev_hooks.get(m, 0) >= 72 for m in ("fixed", "chart", "photo", "early", "joint"))
        rec.add("integrity_and_hooks", "review_forward_hooks", rev_hooks_ok, rev_hooks)

        sh_hooks = w1.get("shift_hooks", {})
        sh_hooks_ok = (
            all(sh_hooks.get(m, 0) >= 36 for m in ("fixed", "photo", "early", "joint"))
            and sh_hooks.get("chart", 0) >= 864
        )
        rec.add("integrity_and_hooks", "shift_forward_hooks", sh_hooks_ok, sh_hooks)

        # ------------------------------------------------------------------
        # Family 2: Part 1 calibration boundary + review Part 1 checks
        # ------------------------------------------------------------------
        for item, out in zip(wl["p1_cases"], w1["p1_out"], strict=True):
            w = out["weights"]
            ok = (
                isinstance(w, np.ndarray)
                and w.shape == (5,)
                and w.dtype == np.float64
                and np.isfinite(w).all()
                and float(np.min(w)) >= 0.0
                and abs(float(np.sum(w)) - 1.0) <= 1e-10
            )
            gap = part1_fw_gap(w, item["val_preds"], item["labels"]) if ok else float("inf")
            ok = ok and (gap <= 1e-7)
            rec.add("part1_calibration_boundary", item["name"], ok, {"fw_gap": gap})

        p1_rev_max_gap = 0.0
        p1_rev_max_q_err = 0.0
        p1_rev_bad = []
        for item, out in zip(wl["p3_lesions"], w1["p3_out"], strict=True):
            w = out["weights"]
            prob = out["prob"]
            valid_w = (
                w.shape == (5,) and w.dtype == np.float64 and np.isfinite(w).all()
                and float(np.min(w)) >= 0.0 and abs(float(np.sum(w)) - 1.0) <= 1e-10
            )
            gap = part1_fw_gap(w, item["val_preds"], item["labels"]) if valid_w else float("inf")
            p1_rev_max_gap = max(p1_rev_max_gap, gap)
            if valid_w and np.sum(w) > 0:
                q_exp = np.average(p3_refs[item["id"]]["preds"], weights=w / np.sum(w), axis=0)
                q_err = float(np.max(np.abs(prob - q_exp))) if np.isfinite(prob).all() else float("inf")
            else:
                q_err = float("inf")
            p1_rev_max_q_err = max(p1_rev_max_q_err, q_err)
            if not (valid_w and gap <= 1e-7 and q_err <= 1e-9):
                p1_rev_bad.append({"id": item["id"], "gap": gap, "q_err": q_err})
        rec.add(
            "part1_calibration_boundary",
            "review_72_weights_and_probs",
            len(p1_rev_bad) == 0,
            {"max_fw_gap": p1_rev_max_gap, "max_q_err": p1_rev_max_q_err, "bad_count": len(p1_rev_bad)},
        )

        # ------------------------------------------------------------------
        # Family 3: Part 2 attribution exactness (boundary + 72 reviews)
        # ------------------------------------------------------------------
        for item, out in zip(wl["p2_cases"], w1["p2_out"], strict=True):
            attr = out["attr"]
            ref = p2_refs[item["name"]]
            n_b = len(item["image"])
            valid = isinstance(attr, np.ndarray) and attr.shape == (n_b, 14) and attr.dtype == np.float64 and np.isfinite(attr).all()
            if valid:
                max_err = float(np.max(np.abs(attr - ref["attr"])))
                comp_err = float(np.max(np.abs(np.sum(attr, axis=1) - ref["delta_F"])))
            else:
                max_err = float("inf")
                comp_err = float("inf")
            ok = valid and max_err <= 2e-7 and comp_err <= 2e-7
            rec.add("part2_attribution_exactness", item["name"], ok, {"max_abs_err": max_err, "max_completeness_err": comp_err})

        p2_rev_max_err = 0.0
        p2_rev_max_comp = 0.0
        p2_rev_bad = []
        for item, out in zip(wl["p3_lesions"], w1["p3_out"], strict=True):
            w = out["weights"]
            attr = out["attr"]
            panel = panels[item["panel_key"]]
            img_t = torch.from_numpy(item["image"])
            ch_t = torch.from_numpy(item["chart"])
            xb_t = torch.from_numpy(item["image_base"])
            cb_t = torch.from_numpy(item["chart_base"])
            valid = (
                isinstance(attr, np.ndarray) and attr.shape == (len(item["image"]), 14)
                and attr.dtype == np.float64 and np.isfinite(attr).all()
                and np.isfinite(w).all()
            )
            if valid:
                # Per CONTRACT.md: Part 2 uses w as returned
                if float(np.max(np.abs(w - p3_refs[item["id"]]["w_star"]))) < 1e-12:
                    attr_ref = p3_refs[item["id"]]["attr_star"]
                else:
                    attr_ref = explain_exact(panel, w, img_t, ch_t, item["regions"], xb_t, cb_t)
                F_u = eval_F(panel, w, img_t, ch_t)
                F_b = eval_F(panel, w, xb_t.unsqueeze(0), cb_t.unsqueeze(0))[0]
                err = float(np.max(np.abs(attr - attr_ref)))
                comp = float(np.max(np.abs(np.sum(attr, axis=1) - (F_u - F_b))))
            else:
                err = float("inf")
                comp = float("inf")
            p2_rev_max_err = max(p2_rev_max_err, err)
            p2_rev_max_comp = max(p2_rev_max_comp, comp)
            if not (valid and err <= 2e-7 and comp <= 2e-7):
                p2_rev_bad.append({"id": item["id"], "err": err, "comp": comp})
        rec.add(
            "part2_attribution_exactness",
            "review_72_attributions",
            len(p2_rev_bad) == 0,
            {"max_abs_err": p2_rev_max_err, "max_completeness_err": p2_rev_max_comp, "bad_count": len(p2_rev_bad)},
        )

        # ------------------------------------------------------------------
        # Family 4: Part 3 sequential review (72 lesions across 12 regimes + 2 boundary)
        # ------------------------------------------------------------------
        p3_feas_bad = []
        p3_routing_bad = []
        p3_max_routing = 0.0
        p3_by_regime: dict[str, dict[str, list[float]]] = {
            reg: {ch: [] for ch in PART3_POOLED_CEILINGS} for reg in PART3_REGIMES
        }
        p3_all: dict[str, list[float]] = {ch: [] for ch in PART3_POOLED_CEILINGS}

        for item, out in zip(wl["p3_lesions"], w1["p3_out"], strict=True):
            ref = p3_refs[item["id"]]
            sc = score_part3_lesion(
                ref["q_star"], ref["attr_star"], item["mass"], out["v"], item["k"], item["max_weight"]
            )
            if not sc["feasible"]:
                p3_feas_bad.append({"id": item["id"], "errors": sc["errors"]})
                for ch in PART3_POOLED_CEILINGS:
                    p3_by_regime[item["regime"]][ch].append(float("inf"))
                    p3_all[ch].append(float("inf"))
                continue
            p3_max_routing = max(p3_max_routing, sc["max_routing_err"])
            if not sc["routing_ok"]:
                p3_routing_bad.append({"id": item["id"], "max_routing_err": sc["max_routing_err"]})
            for ch in PART3_POOLED_CEILINGS:
                val = sc["channels"][ch]
                p3_by_regime[item["regime"]][ch].append(val)
                p3_all[ch].append(val)

        rec.add("part3_sequential_review", "feasibility_72", len(p3_feas_bad) == 0,
                {"bad_count": len(p3_feas_bad), "examples": p3_feas_bad[:5]})
        rec.add("part3_sequential_review", "joint_routing_72", len(p3_routing_bad) == 0 and len(p3_feas_bad) == 0,
                {"max_routing_err": p3_max_routing, "bad_count": len(p3_routing_bad)})

        p3_summary_pooled = {}
        p3_summary_worst_reg = {}
        for ch, ceil_pool in PART3_POOLED_CEILINGS.items():
            vals = np.asarray(p3_all[ch], dtype=np.float64)
            pooled_rms = math.sqrt(float(np.mean(vals * vals))) if np.isfinite(vals).all() else float("inf")
            p3_summary_pooled[ch] = pooled_rms
            rec.add(
                "part3_sequential_review",
                f"pooled_{ch}",
                pooled_rms <= ceil_pool,
                {"value": pooled_rms, "ceiling": ceil_pool, "headroom_pct": round(100.0 * (ceil_pool - pooled_rms) / ceil_pool, 2) if np.isfinite(pooled_rms) else -100.0},
            )

            ceil_reg = PART3_REGIME_CEILINGS[ch]
            reg_vals = {}
            worst_reg_val = 0.0
            worst_reg_name = ""
            bad_regs = []
            for reg in PART3_REGIMES:
                rv = np.asarray(p3_by_regime[reg][ch], dtype=np.float64)
                r_rms = math.sqrt(float(np.mean(rv * rv))) if np.isfinite(rv).all() else float("inf")
                reg_vals[reg] = round(r_rms, 5) if np.isfinite(r_rms) else None
                if r_rms > worst_reg_val:
                    worst_reg_val = r_rms
                    worst_reg_name = reg
                if not (r_rms <= ceil_reg):
                    bad_regs.append({reg: r_rms})
            p3_summary_worst_reg[ch] = {"worst_regime": worst_reg_name, "value": worst_reg_val, "ceiling": ceil_reg}
            rec.add(
                "part3_sequential_review",
                f"every_regime_{ch}",
                len(bad_regs) == 0,
                {
                    "worst_regime": worst_reg_name,
                    "worst_value": worst_reg_val,
                    "ceiling": ceil_reg,
                    "headroom_pct": round(100.0 * (ceil_reg - worst_reg_val) / ceil_reg, 2) if np.isfinite(worst_reg_val) else -100.0,
                    "failed_regimes": bad_regs,
                    "regimes": reg_vals,
                },
            )

        summary["part3_pooled"] = p3_summary_pooled
        summary["part3_worst_regime"] = p3_summary_worst_reg

        # 2 boundary reduce_panel calls
        for inp, out in zip(p3_boundary_inputs, w1["p3_boundary_out"], strict=True):
            errs = check_reduce_feasibility(out["v"], len(inp["mass"]), inp["k"], inp["max_weight"])
            rec.add("part3_sequential_review", inp["name"], len(errs) == 0, {"errors": errs})

        # ------------------------------------------------------------------
        # Family 5 & 6: Part 4 causal shifts (36 shifts across 12 regimes)
        # ------------------------------------------------------------------
        p4_hard_bad = []
        p4_by_regime: dict[str, dict[str, list[float]]] = {
            reg: {m: [] for m in PART4_POOLED_CEILINGS} for reg in PART4_REGIMES
        }
        max_cal_load_all = 0
        min_daily_acq_all = 999
        min_total_acq_all = 9999
        max_total_acq_all = 0

        for item, out in zip(wl["p4_shifts"], w1["p4_out"], strict=True):
            ref = p4_refs[item["id"]]
            sc = score_part4_shift(
                ref["chart_probs"],
                ref["all_member_probs"],
                item["labels"],
                out["acq"],
                out["w_seq"],
                out["p_seq"],
                out["s_seq"],
                F_flat=ref["F_flat"],
            )
            if not sc["hard_ok"]:
                p4_hard_bad.append({"id": item["id"], "errors": sc["hard_errors"]})
            if "max_calendar_load" in sc:
                max_cal_load_all = max(max_cal_load_all, sc["max_calendar_load"])
                min_daily_acq_all = min(min_daily_acq_all, sc["min_daily_acq"])
                min_total_acq_all = min(min_total_acq_all, sc["total_acq"])
                max_total_acq_all = max(max_total_acq_all, sc["total_acq"])
            if "metrics" in sc:
                for m in PART4_POOLED_CEILINGS:
                    p4_by_regime[item["regime"]][m].append(sc["metrics"][m])
            else:
                for m in PART4_POOLED_CEILINGS:
                    p4_by_regime[item["regime"]][m].append(float("inf"))

        rec.add(
            "part4_causal_shifts_hard_constraints",
            "hard_constraints_36_shifts",
            len(p4_hard_bad) == 0,
            {
                "bad_count": len(p4_hard_bad),
                "max_calendar_load": max_cal_load_all,
                "min_daily_acq": min_daily_acq_all,
                "total_acq_range": [min_total_acq_all, max_total_acq_all],
                "examples": p4_hard_bad[:6],
            },
        )

        p4_summary_pooled = {}
        p4_summary_worst_reg = {}
        for m, ceil_pool in PART4_POOLED_CEILINGS.items():
            reg_means = {}
            bad_regs = []
            ceil_reg = PART4_REGIME_CEILINGS[m]
            worst_reg_val = -float("inf")
            worst_reg_name = ""
            for reg in PART4_REGIMES:
                vals = np.asarray(p4_by_regime[reg][m], dtype=np.float64)
                rm = float(np.mean(vals)) if np.isfinite(vals).all() else float("inf")
                reg_means[reg] = round(rm, 5) if np.isfinite(rm) else None
                if rm > worst_reg_val:
                    worst_reg_val = rm
                    worst_reg_name = reg
                if not (rm <= ceil_reg):
                    bad_regs.append({reg: rm})
            pooled_val = float(np.mean([float(np.mean(p4_by_regime[r][m])) for r in PART4_REGIMES]))
            p4_summary_pooled[m] = pooled_val
            p4_summary_worst_reg[m] = {"worst_regime": worst_reg_name, "value": worst_reg_val, "ceiling": ceil_reg}

            rec.add(
                "part4_causal_shifts_performance",
                f"pooled_{m}",
                np.isfinite(pooled_val) and pooled_val <= ceil_pool,
                {
                    "value": pooled_val,
                    "ceiling": ceil_pool,
                    "headroom_pct": round(100.0 * (ceil_pool - pooled_val) / ceil_pool, 2) if np.isfinite(pooled_val) else -100.0,
                },
            )
            rec.add(
                "part4_causal_shifts_performance",
                f"every_regime_{m}",
                len(bad_regs) == 0,
                {
                    "worst_regime": worst_reg_name,
                    "worst_value": worst_reg_val,
                    "ceiling": ceil_reg,
                    "headroom_pct": round(100.0 * (ceil_reg - worst_reg_val) / ceil_reg, 2) if np.isfinite(worst_reg_val) else -100.0,
                    "failed_regimes": bad_regs,
                    "regimes": reg_means,
                },
            )

        summary["part4_pooled"] = p4_summary_pooled
        summary["part4_worst_regime"] = p4_summary_worst_reg

        # ------------------------------------------------------------------
        # Family 7: Short shifts, determinism, strict causality / prefix, isolation
        # ------------------------------------------------------------------
        for item, out in zip(wl["p4_short"], w1["p4_short_out"], strict=True):
            errs = check_shift_basic_validity(
                out["acq"], out["w_seq"], out["p_seq"], out["s_seq"],
                item["num_days"], 48, item["budget"], item["daily_cap"],
            )
            rec.add("short_shifts_determinism_causality", item["id"], len(errs) == 0, {"errors": errs})

        # Determinism: review repeats
        det_rev_ok = True
        det_rev_max = 0.0
        for rep in w1["det_reviews"]:
            orig = w1["p3_out"][rep["idx"]]
            for key in ("weights", "prob", "attr", "v"):
                d = float(np.max(np.abs(rep[key] - orig[key])))
                det_rev_max = max(det_rev_max, d)
                if d > 1e-12:
                    det_rev_ok = False
        rec.add("short_shifts_determinism_causality", "determinism_reviews", det_rev_ok, {"max_abs_diff": det_rev_max})

        # Determinism: shift repeats
        det_sh_ok = True
        det_sh_max = 0.0
        for rep in w1["det_shifts"]:
            orig = w1["p4_out"][rep["idx"]]
            if not (np.array_equal(rep["acq"], orig["acq"]) and np.array_equal(rep["s_seq"], orig["s_seq"])):
                det_sh_ok = False
            for key in ("w_seq", "p_seq"):
                d = float(np.max(np.abs(rep[key] - orig[key])))
                det_sh_max = max(det_sh_max, d)
                if d > 1e-12:
                    det_sh_ok = False
        rec.add("short_shifts_determinism_causality", "determinism_shifts", det_sh_ok, {"max_abs_diff": det_sh_max})

        # Prefix causality & fresh-process isolation (pass 2)
        if w2_err is not None or w2 is None or w2.get("fatal_error"):
            err_msg = w2_err or (w2.get("fatal_error") if w2 else "unknown prefix worker error")
            rec.add("short_shifts_determinism_causality", "prefix_worker_execution", False, {"error": str(err_msg)[-1200:]})
        else:
            for pref in w2["prefix_out"]:
                orig = w1["p4_out"][pref["source_shift_idx"]]
                T = pref["cut_day"] + 1
                eq_acq = np.array_equal(pref["acq"][:T], orig["acq"][:T])
                eq_w = np.array_equal(pref["w_seq"][:T], orig["w_seq"][:T])
                eq_p = np.array_equal(pref["p_seq"][:T], orig["p_seq"][:T])
                eq_s = np.array_equal(pref["s_seq"][:T], orig["s_seq"][:T])
                ok = bool(eq_acq and eq_w and eq_p and eq_s)
                rec.add(
                    "short_shifts_determinism_causality",
                    pref["name"],
                    ok,
                    {
                        "cut_day": pref["cut_day"],
                        "eq_acq": eq_acq,
                        "eq_w": eq_w,
                        "eq_p": eq_p,
                        "eq_s": eq_s,
                        "max_w_diff": float(np.max(np.abs(pref["w_seq"][:T] - orig["w_seq"][:T]))),
                        "max_p_diff": float(np.max(np.abs(pref["p_seq"][:T] - orig["p_seq"][:T]))),
                    },
                )

        # Wall-clock and memory resource checks
        elapsed = time.monotonic() - t0
        grader_rss_mib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
        worker_rss_mib = max(float(w1.get("peak_rss_mib", 0.0)), float(w2.get("peak_rss_mib", 0.0)) if w2 else 0.0)
        total_rss_mib = grader_rss_mib + worker_rss_mib
        summary["elapsed_sec"] = round(elapsed, 3)
        summary["grader_rss_mib"] = round(grader_rss_mib, 2)
        summary["worker_rss_mib"] = round(worker_rss_mib, 2)
        summary["total_rss_mib"] = round(total_rss_mib, 2)

        rec.add("integrity_and_hooks", "wall_clock_budget", elapsed <= WALL_LIMIT_SEC,
                {"elapsed_sec": round(elapsed, 3), "limit_sec": WALL_LIMIT_SEC})
        rec.add("integrity_and_hooks", "memory_budget", total_rss_mib <= MEM_LIMIT_MIB,
                {"total_rss_mib": round(total_rss_mib, 2), "grader_mib": round(grader_rss_mib, 2),
                 "worker_mib": round(worker_rss_mib, 2), "limit_mib": MEM_LIMIT_MIB})

        report = rec.build_report(summary)
        reward = 1.0 if report["all_passed"] else 0.0
        _write_outputs(log_dir, report, reward)
        return 0

    except Exception:
        rec.add("integrity_and_hooks", "grader_internal", False, {"traceback": traceback.format_exc()[-1500:]})
        report = rec.build_report(summary)
        _write_outputs(log_dir, report, 0.0)
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _write_outputs(log_dir: Path, report: dict, reward: float) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    with open(log_dir / "reward.txt", "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


if __name__ == "__main__":
    sys.exit(grade())
