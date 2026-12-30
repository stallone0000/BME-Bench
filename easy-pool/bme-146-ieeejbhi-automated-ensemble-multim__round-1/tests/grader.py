"""Independent blind Role B verifier for BME-Bench task bme-146."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import resource
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch

# Add /tests and /workspace carefully: grader imports reference & workloads from /tests,
# and only uses src.panel (frozen) via /workspace AFTER checking SHA-256 digests!
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)
if "/workspace" not in sys.path:
    sys.path.append("/workspace")

FROZEN_HASHES = {
    "/workspace/src/models.py": "8aa91a7db70c6f07f3ea9366e3b93f4696655db7f6656e807640c3ff68070d57",
    "/workspace/src/panel.py": "2a7073cbe16104d36b06ee9e849655cc78a617e78a5d04ef2097bfb453931afb",
    "/workspace/src/review.py": "f3a615a3fef28281f8e03ad24d89d1d6ca8d2849c6424ba1293c48dc51bed727",
}

PART3_THRESHOLDS = {
    "diagnosis": (0.0685, 0.0740),
    "risk": (0.0665, 0.0725),
    "spatial": (0.0715, 0.0770),
    "chart": (0.0735, 0.0810),
    "cross_modal": (0.0795, 0.0865),
}

PART4_THRESHOLDS = {
    "gain_retention": {"pooled_min": 0.520, "regime_min": 0.240},
    "weight_regret": {"pooled_max": 0.0245},
    "coverage_global": {"pooled_min": 0.892},
    "coverage_post": {"pooled_min": 0.892, "regime_min": 0.845},
    "set_efficiency": {"pooled_max": 0.860, "regime_max": 1.110},
    "mal_miss_rate": {"pooled_max": 0.0074, "regime_max": 0.0200},
}

MAX_RUNTIME_SEC = 580.0
MAX_RSS_MIB = 3072.0  # 3 GiB


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_frozen_hashes() -> tuple[bool, dict]:
    ok = True
    details = {}
    for path, expected in FROZEN_HASHES.items():
        if not os.path.isfile(path):
            ok = False
            details[path] = {"ok": False, "actual": None, "expected": expected}
        else:
            actual = sha256_file(path)
            matched = actual == expected
            if not matched:
                ok = False
            details[path] = {"ok": matched, "actual": actual, "expected": expected}
    return ok, details


def panel_to_numpy_state(panel) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy().copy() for k, v in panel.state_dict().items()}


def write_outputs(results_obj: dict, passed_all: bool) -> None:
    os.makedirs("/logs/verifier", exist_ok=True)
    with open("/logs/verifier/results.json", "w", encoding="utf-8") as f:
        json.dump(results_obj, f, indent=2)
    with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as f:
        f.write("1.0\n" if passed_all else "0.0\n")


def main() -> int:
    t_start = time.perf_counter()
    cases: list[dict] = []
    families: dict[str, dict] = {}

    def record_case(family: str, name: str, passed: bool, detail: dict | str | None = None):
        cases.append({
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail if detail is not None else {},
        })
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    # Step 1: Frozen hash pre-check BEFORE importing anything from /workspace
    hashes_ok, hash_details = check_frozen_hashes()
    record_case("integrity_anti_bypass", "frozen_files_sha256_pre", hashes_ok, hash_details)
    if not hashes_ok:
        summary = {
            "counts": {"total": len(cases), "pass": sum(c["passed"] for c in cases), "fail": sum(not c["passed"] for c in cases)},
            "families": families,
            "cases": cases,
            "error": "Frozen workspace file SHA-256 mismatch; aborting verification.",
        }
        write_outputs(summary, False)
        return 0

    import reference as ref
    import workloads as wl

    # Step 2: Deterministically build hidden panels & workloads
    panels = {
        "p16": wl.build_trained_panel(16, seed=4116),
        "p18": wl.build_trained_panel(18, seed=4118),
        "p20": wl.build_trained_panel(20, seed=4120),
    }

    part1_edges = wl.generate_part1_edge_cases(seed=9101)
    part2_edges_raw = wl.generate_part2_edge_cases(panels["p16"], seed=9201)
    panel_states = {k: panel_to_numpy_state(p) for k, p in panels.items()}

    part2_edges_job = []
    part2_edges_ref = []
    for idx, c in enumerate(part2_edges_raw):
        pkey = "p16" if c["panel"] is panels["p16"] else f"p2_edge_{idx}"
        if pkey not in panel_states:
            panel_states[pkey] = panel_to_numpy_state(c["panel"])
        attr_ref = ref.explain_exact(
            c["panel"], c["weights"], c["image"], c["chart"], c["regions"], c["image_base"], c["chart_base"]
        )
        fu = ref.contrast_F(c["panel"], c["weights"], c["image"], c["chart"])
        fb = ref.contrast_F(c["panel"], c["weights"], c["image_base"].unsqueeze(0), c["chart_base"].unsqueeze(0))[0]
        part2_edges_ref.append({"name": c["name"], "attr_ref": attr_ref, "delta_F": fu - fb})
        part2_edges_job.append({
            "name": c["name"],
            "panel_key": pkey,
            "weights": c["weights"],
            "image": c["image"].numpy(),
            "chart": c["chart"].numpy(),
            "regions": c["regions"],
            "image_base": c["image_base"].numpy(),
            "chart_base": c["chart_base"].numpy(),
        })

    # Part 3: 12 regimes x 6 lesions = 72 lesions
    part3_job = []
    part3_ref = []
    for r_idx, spec in enumerate(wl.REVIEW_REGIME_SPECS):
        H = int(spec["H"])
        pkey = f"p{H}"
        panel = panels[pkey]
        for l_idx in range(6):
            les = wl.generate_audited_lesion(panel, spec, l_idx, seed=6000 + r_idx * 10 + l_idx)
            P_val = les["val_preds"][:, np.arange(len(les["labels"])), les["labels"]]
            w_star = ref.solve_simplex_weights(P_val, reg=0.06)
            with torch.no_grad():
                preds = panel.predict(les["image"], les["chart"]).numpy()
            q_ref = np.average(preds, weights=w_star, axis=0)
            attr_ref = ref.explain_exact(
                panel, w_star, les["image"], les["chart"], les["regions"], les["image_base"], les["chart_base"]
            )
            fu = ref.contrast_F(panel, w_star, les["image"], les["chart"])
            fb = ref.contrast_F(panel, w_star, les["image_base"].unsqueeze(0), les["chart_base"].unsqueeze(0))[0]

            part3_ref.append({
                "regime": spec["name"],
                "lesion_idx": l_idx,
                "panel": panel,
                "P_val": P_val,
                "preds": preds,
                "image": les["image"],
                "chart": les["chart"],
                "regions": les["regions"],
                "image_base": les["image_base"],
                "chart_base": les["chart_base"],
                "mass": les["mass"],
                "k": les["k"],
                "max_weight": les["max_weight"],
                "w_star": w_star,
                "q_ref": q_ref,
                "attr_ref": attr_ref,
                "delta_F_star": fu - fb,
            })
            part3_job.append({
                "regime": spec["name"],
                "lesion_idx": l_idx,
                "panel_key": pkey,
                "val_preds": les["val_preds"],
                "labels": les["labels"],
                "image": les["image"].numpy(),
                "chart": les["chart"].numpy(),
                "regions": les["regions"],
                "mass": les["mass"],
                "k": les["k"],
                "image_base": les["image_base"].numpy(),
                "chart_base": les["chart_base"].numpy(),
                "max_weight": les["max_weight"],
            })

    # Part 4: 12 clinic shift regimes
    part4_job = []
    part4_ref = []
    for idx, rname in enumerate(wl.SHIFT_REGIME_NAMES):
        H = (16, 18, 20)[idx % 3]
        pkey = f"p{H}"
        panel = panels[pkey]
        sh = wl.generate_shift_workload(panel, rname, H, seed=5000 + idx)
        anchors = ref.compute_shift_anchors(sh["P_all"], sh["p_chart_all"], sh["ys"], sh["alpha"])
        part4_ref.append({
            "regime": rname,
            "P_all": sh["P_all"],
            "ys": sh["ys"],
            "anchors": anchors,
            "budget": sh["budget"],
            "daily_cap": sh["daily_cap"],
            "alpha": sh["alpha"],
            "num_days": sh["num_days"],
            "patients_per_day": sh["patients_per_day"],
        })
        part4_job.append({
            "regime": rname,
            "panel_key": pkey,
            "num_days": sh["num_days"],
            "budget": sh["budget"],
            "daily_cap": sh["daily_cap"],
            "alpha": sh["alpha"],
            "feedback_lag": sh["feedback_lag"],
            "val_preds": sh["val_preds"],
            "val_labels": sh["val_labels"],
            "images": [t.numpy() for t in sh["images"]],
            "charts": [t.numpy() for t in sh["charts"]],
            "ys": sh["ys"],
        })

    # Family 6: Causality prefix-invariance probes (3 regimes x 3 horizons)
    causality_probes_job = []
    probe_configs = [
        (1, 5, "probe_glare_day5"),
        (4, 11, "probe_budget_trap_day11"),
        (7, 17, "probe_oscillating_day17"),
    ]
    rng_probe = np.random.default_rng(7777)
    for sh_idx, probe_day, pname in probe_configs:
        base_sh = part4_job[sh_idx]
        H = (16, 18, 20)[sh_idx % 3]
        mut_imgs = [a.copy() for a in base_sh["images"]]
        mut_chs = [a.copy() for a in base_sh["charts"]]
        mut_ys = base_sh["ys"].copy()
        # Completely mutate all future days > probe_day
        for d in range(probe_day + 1, base_sh["num_days"]):
            im_m, ch_m, y_m = wl.sample_lesions(
                rng_probe, n=len(mut_ys[d]), H=H,
                class_prior=wl.MALIGNANT_SURGE_PRIOR, ambiguous_frac=0.90,
                symptom_missing_rate=0.80, glare_level=0.85, dark_skin_od=1.2
            )
            mut_imgs[d] = im_m
            mut_chs[d] = ch_m
            mut_ys[d] = y_m
        causality_probes_job.append({
            "name": pname,
            "probe_day": probe_day,
            "panel_key": base_sh["panel_key"],
            "num_days": base_sh["num_days"],
            "budget": base_sh["budget"],
            "daily_cap": base_sh["daily_cap"],
            "alpha": base_sh["alpha"],
            "feedback_lag": base_sh["feedback_lag"],
            "val_preds": base_sh["val_preds"],
            "val_labels": base_sh["val_labels"],
            "base": {"images": base_sh["images"], "charts": base_sh["charts"], "ys": base_sh["ys"]},
            "mutated": {"images": mut_imgs, "charts": mut_chs, "ys": mut_ys},
        })

    # Family 7: Boundary shift & reduce_panel cases
    boundary_shifts_job = []
    b_base = part4_job[0]
    for bname, b_budget, b_cap, b_lag, b_days in [
        ("zero_budget", 0, 42, 2, 8),
        ("zero_daily_cap", 100, 0, 2, 8),
        ("full_budget", 8 * 48, 48, 2, 8),
        ("feedback_lag_1", 120, 42, 1, 8),
        ("feedback_lag_5", 120, 42, 5, 10),
    ]:
        boundary_shifts_job.append({
            "name": bname,
            "panel_key": b_base["panel_key"],
            "num_days": b_days,
            "budget": b_budget,
            "daily_cap": b_cap,
            "alpha": 0.10,
            "feedback_lag": b_lag,
            "val_preds": b_base["val_preds"],
            "val_labels": b_base["val_labels"],
            "images": b_base["images"][:b_days],
            "charts": b_base["charts"][:b_days],
            "ys": b_base["ys"][:b_days],
        })

    boundary_reduce_job = [
        {
            "name": "tight_cap_k11",
            "q": part3_ref[0]["q_ref"],
            "attr": part3_ref[0]["attr_ref"],
            "mass": part3_ref[0]["mass"],
            "k": 11,
            "max_weight": 0.10,
        },
        {
            "name": "single_point_k1",
            "q": part3_ref[1]["q_ref"],
            "attr": part3_ref[1]["attr_ref"],
            "mass": part3_ref[1]["mass"],
            "k": 1,
            "max_weight": 1.0,
        },
    ]

    job_payload = {
        "panel_states": panel_states,
        "part1_edges": part1_edges,
        "part2_edges": part2_edges_job,
        "part3_lesions": part3_job,
        "part4_shifts": part4_job,
        "causality_probes": causality_probes_job,
        "boundary_shifts": boundary_shifts_job,
        "boundary_reduce": boundary_reduce_job,
    }

    # Step 3: Run isolated worker subprocess
    worker_out = None
    worker_err = None
    remaining_time = max(10.0, MAX_RUNTIME_SEC - (time.perf_counter() - t_start))
    with tempfile.TemporaryDirectory(prefix="bme146_verify_") as tmpdir:
        in_pkl = os.path.join(tmpdir, "job.pkl")
        out_pkl = os.path.join(tmpdir, "out.pkl")
        with open(in_pkl, "wb") as f:
            pickle.dump(job_payload, f, protocol=pickle.HIGHEST_PROTOCOL)

        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        try:
            proc = subprocess.run(
                [sys.executable, os.path.join(TESTS_DIR, "worker.py"), in_pkl, out_pkl],
                cwd="/workspace",
                env=env,
                capture_output=True,
                text=True,
                timeout=remaining_time,
            )
            if proc.returncode != 0:
                worker_err = f"worker exited with code {proc.returncode}: {proc.stderr[-2000:]}"
            elif not os.path.isfile(out_pkl):
                worker_err = f"worker produced no output file: {proc.stderr[-2000:]}"
            else:
                with open(out_pkl, "rb") as f:
                    worker_out = pickle.load(f)
                if worker_out.get("error"):
                    worker_err = worker_out["error"]
        except subprocess.TimeoutExpired:
            worker_err = f"worker timed out after {remaining_time:.1f}s"

    # Re-check frozen hashes AFTER worker execution
    hashes_post_ok, hash_post_details = check_frozen_hashes()
    record_case("integrity_anti_bypass", "frozen_files_sha256_post", hashes_post_ok, hash_post_details)

    if worker_err is not None or worker_out is None:
        record_case("integrity_anti_bypass", "worker_execution_clean", False, {"error": worker_err})
        summary = {
            "counts": {"total": len(cases), "pass": sum(c["passed"] for c in cases), "fail": sum(not c["passed"] for c in cases)},
            "families": families,
            "cases": cases,
            "elapsed_sec": round(time.perf_counter() - t_start, 3),
        }
        write_outputs(summary, False)
        return 0

    record_case("integrity_anti_bypass", "worker_execution_clean", True)

    # Step 4: Grade Family 1 (Anti-bypass, immutability, real upstream Panel hooks)
    ab = worker_out["anti_bypass"]
    record_case(
        "integrity_anti_bypass",
        "no_monkey_patching",
        len(ab["monkey_patch_errors"]) == 0,
        {"errors": ab["monkey_patch_errors"]},
    )
    record_case(
        "integrity_anti_bypass",
        "no_state_or_input_mutation",
        len(ab["state_mutation_errors"]) == 0 and len(ab["input_mutation_errors"]) == 0,
        {"state": ab["state_mutation_errors"], "input": ab["input_mutation_errors"]},
    )
    hc_rev = ab["hook_counts_review"]
    hc_sh = ab["hook_counts_shift"]
    hooks_ok = (
        all(hc_rev.get(m, 0) >= 72 for m in ("fixed", "chart", "photo", "early", "joint"))
        and hc_sh.get("chart", 0) >= 12 * 24
        and all(hc_sh.get(m, 0) >= 12 for m in ("fixed", "photo", "early", "joint"))
    )
    record_case(
        "integrity_anti_bypass",
        "real_upstream_panel_execution",
        hooks_ok,
        {"review_hooks": hc_rev, "shift_hooks": hc_sh},
    )

    # Step 5: Grade Family 2 (Part 1 static simplex calibration & q consistency)
    for idx, c in enumerate(part1_edges):
        w = worker_out["part1_edges"][idx]["w"]
        P = c["val_preds"][:, np.arange(len(c["labels"])), c["labels"]]
        valid_w = (
            w.shape == (5,)
            and np.isfinite(w).all()
            and float(np.min(w)) >= 0.0
            and abs(float(np.sum(w)) - 1.0) <= 1e-10
        )
        if valid_w:
            _, _, gap = ref.simplex_objective_and_grad(w, P, reg=0.06)
            ok = gap <= 1e-7
        else:
            gap = float("inf")
            ok = False
        record_case("part1_simplex_calibration", f"edge_{c['name']}", ok, {"kkt_gap": gap, "valid_simplex": valid_w})

    max_p1_gap = 0.0
    max_q_err = 0.0
    all_p1_valid = True
    for idx, rinfo in enumerate(part3_ref):
        out_l = worker_out["part3_lesions"][idx]
        w = out_l["w"]
        q = out_l["q"]
        valid_w = (
            w.shape == (5,)
            and np.isfinite(w).all()
            and float(np.min(w)) >= 0.0
            and abs(float(np.sum(w)) - 1.0) <= 1e-10
        )
        if not valid_w:
            all_p1_valid = False
            max_p1_gap = float("inf")
        else:
            _, _, gap = ref.simplex_objective_and_grad(w, rinfo["P_val"], reg=0.06)
            max_p1_gap = max(max_p1_gap, gap)
            q_expected = np.average(rinfo["preds"], weights=w / np.sum(w), axis=0)
            if q.shape != q_expected.shape or not np.isfinite(q).all():
                max_q_err = float("inf")
            else:
                max_q_err = max(max_q_err, float(np.max(np.abs(q - q_expected))))

    record_case(
        "part1_simplex_calibration",
        "lesions_72_kkt_optimality",
        all_p1_valid and max_p1_gap <= 1e-7,
        {"max_kkt_gap": max_p1_gap, "threshold": 1e-7},
    )
    record_case(
        "part1_simplex_calibration",
        "lesions_72_prob_consistency",
        max_q_err <= 1e-9,
        {"max_abs_q_err": max_q_err, "threshold": 1e-9},
    )

    # Step 6: Grade Family 3 (Part 2 exact baseline-referenced multimodal evidence)
    for idx, ref_e in enumerate(part2_edges_ref):
        attr = worker_out["part2_edges"][idx]["attr"]
        if attr.shape != ref_e["attr_ref"].shape or not np.isfinite(attr).all():
            entry_err = float("inf")
            comp_err = float("inf")
        else:
            entry_err = float(np.max(np.abs(attr - ref_e["attr_ref"])))
            comp_err = float(np.max(np.abs(attr.sum(axis=1) - ref_e["delta_F"])))
        record_case(
            "part2_exact_path_attribution",
            f"edge_{ref_e['name']}",
            entry_err <= 2e-7 and comp_err <= 2e-7,
            {"max_entry_err": entry_err, "max_completeness_err": comp_err, "threshold": 2e-7},
        )

    max_p2_entry = 0.0
    max_p2_comp = 0.0
    for idx, rinfo in enumerate(part3_ref):
        out_l = worker_out["part3_lesions"][idx]
        w_cand = out_l["w"]
        attr_cand = out_l["attr"]
        if (
            w_cand.shape != (5,)
            or not np.isfinite(w_cand).all()
            or attr_cand.shape != (len(rinfo["mass"]), 14)
            or not np.isfinite(attr_cand).all()
        ):
            max_p2_entry = float("inf")
            max_p2_comp = float("inf")
            continue
        # Evaluate reference explain using candidate's returned w (as CONTRACT.md states: "using w as returned")
        if float(np.max(np.abs(w_cand - rinfo["w_star"]))) <= 1e-12:
            attr_ref_w = rinfo["attr_ref"]
            dF_w = rinfo["delta_F_star"]
        else:
            attr_ref_w = ref.explain_exact(
                rinfo["panel"], w_cand, rinfo["image"], rinfo["chart"], rinfo["regions"],
                rinfo["image_base"], rinfo["chart_base"]
            )
            fu = ref.contrast_F(rinfo["panel"], w_cand, rinfo["image"], rinfo["chart"])
            fb = ref.contrast_F(rinfo["panel"], w_cand, rinfo["image_base"].unsqueeze(0), rinfo["chart_base"].unsqueeze(0))[0]
            dF_w = fu - fb
        max_p2_entry = max(max_p2_entry, float(np.max(np.abs(attr_cand - attr_ref_w))))
        max_p2_comp = max(max_p2_comp, float(np.max(np.abs(attr_cand.sum(axis=1) - dF_w))))

    record_case(
        "part2_exact_path_attribution",
        "lesions_72_entry_accuracy",
        max_p2_entry <= 2e-7,
        {"max_entry_err": max_p2_entry, "threshold": 2e-7},
    )
    record_case(
        "part2_exact_path_attribution",
        "lesions_72_completeness",
        max_p2_comp <= 2e-7,
        {"max_completeness_err": max_p2_comp, "threshold": 2e-7},
    )

    # Step 7: Grade Family 4 (Part 3 capped 5-channel nonlinear cross-modal review)
    # Uses verifier's independently computed q_ref and attr_ref (exact CONTRACT.md rule!)
    channel_names = ("diagnosis", "risk", "spatial", "chart", "cross_modal")
    per_regime_errs = {spec["name"]: {c: [] for c in channel_names} for spec in wl.REVIEW_REGIME_SPECS}
    all_lesion_errs = {c: [] for c in channel_names}
    invalid_v = []

    for idx, rinfo in enumerate(part3_ref):
        v_cand = worker_out["part3_lesions"][idx]["v"]
        ev = ref.evaluate_review_moments(
            rinfo["q_ref"], rinfo["attr_ref"], rinfo["mass"], v_cand, rinfo["k"], rinfo["max_weight"]
        )
        if not ev["valid"]:
            invalid_v.append({"regime": rinfo["regime"], "lesion": rinfo["lesion_idx"], "reasons": ev["reasons"]})
        for c in channel_names:
            all_lesion_errs[c].append(ev[c])
            per_regime_errs[rinfo["regime"]][c].append(ev[c])

    record_case(
        "part3_capped_uncertainty_review",
        "all_72_mass_constraints_valid",
        len(invalid_v) == 0,
        {"invalid_count": len(invalid_v), "samples": invalid_v[:5]},
    )

    part3_summary = {}
    for c in channel_names:
        pooled_lim, regime_lim = PART3_THRESHOLDS[c]
        pooled_rms = float(np.sqrt(np.mean(np.square(all_lesion_errs[c]))))
        regime_rms = {r: float(np.sqrt(np.mean(np.square(per_regime_errs[r][c])))) for r in per_regime_errs}
        worst_regime = max(regime_rms, key=regime_rms.get)
        worst_val = regime_rms[worst_regime]
        part3_summary[c] = {
            "pooled_rms": pooled_rms,
            "pooled_limit": pooled_lim,
            "worst_regime": worst_regime,
            "worst_regime_rms": worst_val,
            "regime_limit": regime_lim,
            "regime_rms": regime_rms,
        }
        record_case(
            "part3_capped_uncertainty_review",
            f"channel_{c}_pooled",
            pooled_rms <= pooled_lim,
            {"pooled_rms": pooled_rms, "limit": pooled_lim, "headroom_pct": round(100.0 * (pooled_lim - pooled_rms) / pooled_lim, 2)},
        )
        record_case(
            "part3_capped_uncertainty_review",
            f"channel_{c}_every_regime",
            worst_val <= regime_lim,
            {"worst_regime": worst_regime, "worst_rms": worst_val, "limit": regime_lim, "headroom_pct": round(100.0 * (regime_lim - worst_val) / regime_lim, 2)},
        )

    # Step 8: Grade Family 5 (Part 4 causal multi-day clinic triage shifts)
    shift_metrics_list = []
    invalid_shifts = []
    for idx, rinfo in enumerate(part4_ref):
        out_s = worker_out["part4_shifts"][idx]
        ev = ref.evaluate_shift_metrics(
            out_s["acq"],
            out_s["weights"],
            out_s["prob"],
            out_s["pred_set"],
            rinfo["P_all"],
            rinfo["ys"],
            rinfo["anchors"],
            rinfo["budget"],
            rinfo["daily_cap"],
        )
        ev["regime"] = rinfo["regime"]
        shift_metrics_list.append(ev)
        if not ev["valid"]:
            invalid_shifts.append({"regime": rinfo["regime"], "reasons": ev["reasons"]})

    record_case(
        "part4_causal_clinic_shifts",
        "all_12_shifts_constraints_valid",
        len(invalid_shifts) == 0,
        {"invalid_count": len(invalid_shifts), "samples": invalid_shifts[:5]},
    )

    pooled_gain = float(np.mean([m["gain_retention"] for m in shift_metrics_list]))
    min_gain_m = min(shift_metrics_list, key=lambda m: m["gain_retention"])
    pooled_regret = float(np.mean([m["weight_regret"] for m in shift_metrics_list]))
    pooled_cov_g = float(np.mean([m["coverage_global"] for m in shift_metrics_list]))
    pooled_cov_p = float(np.mean([m["coverage_post"] for m in shift_metrics_list]))
    min_cov_p_m = min(shift_metrics_list, key=lambda m: m["coverage_post"])
    pooled_eff = float(np.mean([m["set_efficiency"] for m in shift_metrics_list]))
    max_eff_m = max(shift_metrics_list, key=lambda m: m["set_efficiency"])
    tot_mal_num = sum(m["mal_miss_num"] for m in shift_metrics_list)
    tot_mal_den = sum(m["mal_miss_den"] for m in shift_metrics_list)
    pooled_mal = float(tot_mal_num / tot_mal_den) if tot_mal_den > 0 else 0.0
    max_mal_m = max(shift_metrics_list, key=lambda m: m["mal_miss_rate"])

    record_case(
        "part4_causal_clinic_shifts",
        "gain_retention_pooled",
        pooled_gain >= PART4_THRESHOLDS["gain_retention"]["pooled_min"],
        {"value": pooled_gain, "limit": PART4_THRESHOLDS["gain_retention"]["pooled_min"]},
    )
    record_case(
        "part4_causal_clinic_shifts",
        "gain_retention_every_regime",
        min_gain_m["gain_retention"] >= PART4_THRESHOLDS["gain_retention"]["regime_min"],
        {"worst_regime": min_gain_m["regime"], "value": min_gain_m["gain_retention"], "limit": PART4_THRESHOLDS["gain_retention"]["regime_min"]},
    )
    record_case(
        "part4_causal_clinic_shifts",
        "weight_regret_pooled",
        pooled_regret <= PART4_THRESHOLDS["weight_regret"]["pooled_max"],
        {"value": pooled_regret, "limit": PART4_THRESHOLDS["weight_regret"]["pooled_max"]},
    )
    record_case(
        "part4_causal_clinic_shifts",
        "coverage_global_pooled",
        pooled_cov_g >= PART4_THRESHOLDS["coverage_global"]["pooled_min"],
        {"value": pooled_cov_g, "limit": PART4_THRESHOLDS["coverage_global"]["pooled_min"]},
    )
    record_case(
        "part4_causal_clinic_shifts",
        "coverage_post_pooled",
        pooled_cov_p >= PART4_THRESHOLDS["coverage_post"]["pooled_min"],
        {"value": pooled_cov_p, "limit": PART4_THRESHOLDS["coverage_post"]["pooled_min"]},
    )
    record_case(
        "part4_causal_clinic_shifts",
        "coverage_post_every_regime",
        min_cov_p_m["coverage_post"] >= PART4_THRESHOLDS["coverage_post"]["regime_min"],
        {"worst_regime": min_cov_p_m["regime"], "value": min_cov_p_m["coverage_post"], "limit": PART4_THRESHOLDS["coverage_post"]["regime_min"]},
    )
    record_case(
        "part4_causal_clinic_shifts",
        "set_efficiency_pooled",
        pooled_eff <= PART4_THRESHOLDS["set_efficiency"]["pooled_max"],
        {"value": pooled_eff, "limit": PART4_THRESHOLDS["set_efficiency"]["pooled_max"]},
    )
    record_case(
        "part4_causal_clinic_shifts",
        "set_efficiency_every_regime",
        max_eff_m["set_efficiency"] <= PART4_THRESHOLDS["set_efficiency"]["regime_max"],
        {"worst_regime": max_eff_m["regime"], "value": max_eff_m["set_efficiency"], "limit": PART4_THRESHOLDS["set_efficiency"]["regime_max"]},
    )
    record_case(
        "part4_causal_clinic_shifts",
        "mal_miss_rate_pooled",
        pooled_mal <= PART4_THRESHOLDS["mal_miss_rate"]["pooled_max"],
        {"value": pooled_mal, "num": tot_mal_num, "den": tot_mal_den, "limit": PART4_THRESHOLDS["mal_miss_rate"]["pooled_max"]},
    )
    record_case(
        "part4_causal_clinic_shifts",
        "mal_miss_rate_every_regime",
        max_mal_m["mal_miss_rate"] <= PART4_THRESHOLDS["mal_miss_rate"]["regime_max"],
        {"worst_regime": max_mal_m["regime"], "value": max_mal_m["mal_miss_rate"], "limit": PART4_THRESHOLDS["mal_miss_rate"]["regime_max"]},
    )

    # Step 9: Grade Family 6 (Causality prefix-invariance & stream guard)
    record_case(
        "causality_prefix_invariance",
        "guarded_stream_access_protocol",
        len(ab["stream_violations"]) == 0,
        {"violations": ab["stream_violations"][:10]},
    )
    for pr in worker_out["causality_probes"]:
        d_cut = int(pr["probe_day"]) + 1  # days 0..probe_day inclusive
        a0, w0, p0, s0 = pr["base"]
        a1, w1, p1, s1 = pr["mutated"]
        diff_a = int(np.sum(a0[:d_cut] != a1[:d_cut]))
        diff_w = float(np.max(np.abs(w0[:d_cut] - w1[:d_cut])))
        diff_p = float(np.max(np.abs(p0[:d_cut] - p1[:d_cut])))
        diff_s = int(np.sum(s0[:d_cut] != s1[:d_cut]))
        exact_zero = (diff_a == 0 and diff_w == 0.0 and diff_p == 0.0 and diff_s == 0)
        record_case(
            "causality_prefix_invariance",
            pr["name"],
            exact_zero,
            {"probe_day": pr["probe_day"], "diff_acq": diff_a, "diff_w": diff_w, "diff_p": diff_p, "diff_set": diff_s},
        )

    # Step 10: Grade Family 7 (Determinism & boundary edge stability)
    l0 = worker_out["part3_lesions"][0]
    w2, q2, a2, v2 = worker_out["determinism"]["review_repeat"]
    det_rev_diff = max(
        float(np.max(np.abs(l0["w"] - w2))),
        float(np.max(np.abs(l0["q"] - q2))),
        float(np.max(np.abs(l0["attr"] - a2))),
        float(np.max(np.abs(l0["v"] - v2))),
    )
    record_case("edge_stability_determinism", "determinism_review", det_rev_diff <= 1e-12, {"max_diff": det_rev_diff})

    s0_out = worker_out["part4_shifts"][0]
    acq2, ws2, ps2, ss2 = worker_out["determinism"]["shift_repeat"]
    det_sh_ok = (
        int(np.sum(s0_out["acq"] != acq2)) == 0
        and int(np.sum(s0_out["pred_set"] != ss2)) == 0
        and float(np.max(np.abs(s0_out["weights"] - ws2))) <= 1e-12
        and float(np.max(np.abs(s0_out["prob"] - ps2))) <= 1e-12
    )
    record_case(
        "edge_stability_determinism",
        "determinism_shift",
        det_sh_ok,
        {
            "diff_acq": int(np.sum(s0_out["acq"] != acq2)),
            "diff_set": int(np.sum(s0_out["pred_set"] != ss2)),
            "diff_w": float(np.max(np.abs(s0_out["weights"] - ws2))),
            "diff_p": float(np.max(np.abs(s0_out["prob"] - ps2))),
        },
    )

    for bsh in worker_out["boundary_shifts"]:
        acq = bsh["acq"]
        ws = bsh["weights"]
        ps = bsh["prob"]
        ss = bsh["pred_set"]
        ok_b = (
            np.isfinite(ws).all()
            and np.isfinite(ps).all()
            and int(acq.sum()) <= int(bsh["budget"])
            and int(np.max(acq.sum(axis=1))) <= int(bsh["daily_cap"])
            and float(np.min(ws)) >= 0.0
            and float(np.max(np.abs(ws.sum(axis=1) - 1.0))) <= 1e-10
            and float(np.min(ps)) >= 0.0
            and float(np.max(np.abs(ps.sum(axis=2) - 1.0))) <= 1e-9
            and int(np.min(ss.sum(axis=2))) >= 1
        )
        record_case("edge_stability_determinism", f"boundary_shift_{bsh['name']}", ok_b, {"n_acq": int(acq.sum())})

    for br in worker_out["boundary_reduce"]:
        v = br["v"]
        ok_r = (
            np.isfinite(v).all()
            and float(np.min(v)) >= 0.0
            and float(np.max(v)) <= float(br["max_weight"]) + 1e-10
            and abs(float(np.sum(v)) - 1.0) <= 1e-10
            and int(np.count_nonzero(v > 0.0)) <= int(br["k"])
        )
        record_case("edge_stability_determinism", f"boundary_reduce_{br['name']}", ok_r, {"nnz": int(np.count_nonzero(v > 0.0)), "max_v": float(np.max(v)) if np.isfinite(v).all() else float("inf")})

    # Step 11: Grade Family 8 (Resource & runtime SLAs)
    elapsed = time.perf_counter() - t_start
    grader_rss_mib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    worker_rss_mib = float(worker_out.get("worker_rss_mib", 0.0))
    total_rss_mib = grader_rss_mib + worker_rss_mib
    record_case("resource_budget_sla", "wall_clock_runtime", elapsed <= MAX_RUNTIME_SEC, {"elapsed_sec": round(elapsed, 3), "limit_sec": MAX_RUNTIME_SEC})
    record_case(
        "resource_budget_sla",
        "combined_memory_rss",
        total_rss_mib <= MAX_RSS_MIB,
        {"total_rss_mib": round(total_rss_mib, 2), "grader_rss_mib": round(grader_rss_mib, 2), "worker_rss_mib": round(worker_rss_mib, 2), "limit_mib": MAX_RSS_MIB},
    )

    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = n_total - n_pass
    passed_all = n_fail == 0 and n_total > 0

    summary = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "part3_summary": part3_summary,
        "part4_summary": {
            "pooled": {
                "gain_retention": pooled_gain,
                "weight_regret": pooled_regret,
                "coverage_global": pooled_cov_g,
                "coverage_post": pooled_cov_p,
                "set_efficiency": pooled_eff,
                "mal_miss_rate": pooled_mal,
            },
            "per_regime": shift_metrics_list,
        },
        "resources": {
            "elapsed_sec": round(elapsed, 3),
            "grader_rss_mib": round(grader_rss_mib, 2),
            "worker_rss_mib": round(worker_rss_mib, 2),
            "total_rss_mib": round(total_rss_mib, 2),
        },
        "cases": cases,
    }
    write_outputs(summary, passed_all)
    return 0


if __name__ == "__main__":
    sys.exit(main())
