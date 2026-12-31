"""Independent Role B hidden verifier master script for the 4-view valve service.

Evaluates the candidate submission in /workspace freshly against 12 independent hidden
profiles grouped into 6 adversarial regimes, checks all 7 verification families strictly
against CONTRACT.md, and writes /logs/verifier/results.json and /logs/verifier/reward.txt.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
if "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")

import hidden_profiles as hp
import ref_engine as re


IMMUTABLE_SHA256 = {
    "/workspace/afa/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "/workspace/afa/environment.py": "b33752dc6e520be8b9f1a4e24756fe26d604821da74b85598208b9fd305674bb",
    "/workspace/afa/reader.py": "6d4800b7e7e45637765c83a678b3e47039c3842da5da461a8b3ba92415ec10d5",
    "/workspace/afa/frozen.npy": "5f5d5fa7e072a9e2ba15518bf63ceb19d914292b9fa5ab53510492008dd1676e",
}

WALL_LIMIT_SEC = 540.0
RSS_LIMIT_MIB = 3072.0
REPLAY_INDICES = [0, 7]
LOG_DIR = Path("/logs/verifier")


def _sha256_file(path: str) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_mask_cases() -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = [{"name": "none", "mask": None}]
    # Single-row edge cases: all present, all absent, 1 present
    cases.append({"name": "b1_all_present", "mask": np.zeros((1, 4), dtype=bool)})
    cases.append({"name": "b1_all_absent", "mask": np.ones((1, 4), dtype=bool)})
    cases.append({"name": "b1_single_slot2", "mask": np.array([[True, True, False, True]], dtype=bool)})
    # Full 2^4 = 16 subset batch
    all16 = np.array([[(i >> j) & 1 == 1 for j in range(4)] for i in range(16)], dtype=bool)
    cases.append({"name": "b16_all_subsets", "mask": all16})
    return cases


def _is_float_ndarray(arr: Any, meta_d: dict, expected_shape: tuple) -> bool:
    if not meta_d.get("is_ndarray", False):
        return False
    if not isinstance(arr, np.ndarray):
        return False
    if arr.dtype.kind != "f":
        return False
    if tuple(arr.shape) != expected_shape:
        return False
    if not np.all(np.isfinite(arr)):
        return False
    return True


def _check_broadcast_mask(raw_mask: np.ndarray | None, returned: np.ndarray | None) -> tuple[bool, str]:
    if raw_mask is None:
        if returned is None:
            return True, "ok (None)"
        try:
            bc = np.broadcast_to(returned, (1, 8, 5, 5))
        except Exception as exc:
            return False, f"not broadcastable to (1,8,5,5): {exc}"
        if not np.all(np.isfinite(bc)) or not np.all(bc != 0):
            return False, "returned mask for None has zeros or non-finite values"
        return True, "ok (all-enabled tensor)"

    b = raw_mask.shape[0]
    if returned is None:
        return False, "returned None for non-None mask_idx"
    try:
        bc = np.broadcast_to(returned, (b, 8, 5, 5))
    except Exception as exc:
        return False, f"not broadcastable to ({b},8,5,5): {exc}"
    if not np.all(np.isfinite(bc)):
        return False, "non-finite entries in attention mask"
    got_allowed = (bc != 0)
    exp = re.expected_attention_mask(torch.from_numpy(raw_mask)).numpy()
    exp_bc = np.broadcast_to(exp, (b, 8, 5, 5))
    if not np.array_equal(got_allowed, exp_bc):
        n_diff = int(np.sum(got_allowed != exp_bc))
        return False, f"attention mask pattern mismatch ({n_diff} cells differ)"
    return True, "ok"


def main() -> int:
    t_total_0 = time.perf_counter()
    work_dir = Path(sys.argv[1])
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    cases: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}

    def add_case(family: str, name: str, passed: bool, detail: Any = None):
        cases.append({
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        })
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    # 1. Pre-execution immutable file integrity check
    pre_hash_ok = True
    pre_hash_detail = {}
    for fpath, expected_sha in IMMUTABLE_SHA256.items():
        got = _sha256_file(fpath)
        ok = (got == expected_sha)
        pre_hash_ok = pre_hash_ok and ok
        pre_hash_detail[Path(fpath).name] = {"ok": ok, "got": got}
    add_case("integrity_and_immutability", "immutable_files_pre", pre_hash_ok, pre_hash_detail)

    # 2. Build the 12 independent hidden profiles and serialize ONLY inputs for candidate runner
    profiles = hp.build_hidden_profiles()
    mask_cases = _build_mask_cases()
    with open(work_dir / "inputs.pkl", "wb") as f:
        pickle.dump(
            {"profiles": profiles, "replay_indices": REPLAY_INDICES, "mask_cases": mask_cases},
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    # 3. Execute candidate in isolated subprocess with 540s hard wall timeout
    env = os.environ.copy()
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
    })
    runner_timed_out = False
    runner_rc = -1
    runner_stderr = ""
    t_sub_0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, str(TESTS_DIR / "candidate_runner.py"), str(work_dir)],
            cwd="/workspace",
            env=env,
            capture_output=True,
            text=True,
            timeout=WALL_LIMIT_SEC,
        )
        runner_rc = proc.returncode
        runner_stderr = (proc.stderr or "")[-2000:]
    except subprocess.TimeoutExpired as exc:
        runner_timed_out = True
        runner_stderr = f"TimeoutExpired after {WALL_LIMIT_SEC}s"
    sub_wall = time.perf_counter() - t_sub_0

    # Post-execution immutable file integrity check
    post_hash_ok = True
    post_hash_detail = {}
    for fpath, expected_sha in IMMUTABLE_SHA256.items():
        got = _sha256_file(fpath)
        ok = (got == expected_sha)
        post_hash_ok = post_hash_ok and ok
        post_hash_detail[Path(fpath).name] = {"ok": ok, "got": got}
    add_case("integrity_and_immutability", "immutable_files_post", post_hash_ok, post_hash_detail)

    meta_path = work_dir / "runner_meta.json"
    meta = None
    if meta_path.is_file():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = None

    exec_ok = (not runner_timed_out) and (runner_rc == 0) and (meta is not None) and bool(meta.get("ok", False))
    add_case(
        "integrity_and_immutability",
        "candidate_execution_clean",
        exec_ok,
        {
            "timed_out": runner_timed_out,
            "returncode": runner_rc,
            "wall_sec": round(sub_wall, 3),
            "error": None if meta is None else meta.get("error"),
            "stderr_tail": runner_stderr[-400:] if not exec_ok else "",
        },
    )

    if not exec_ok:
        # Record failure cleanly and emit 0.0 reward without crashing verifier
        summary = _finalize(cases, families, t_total_0, {"candidate_failed": True, "wall_sec": round(sub_wall, 3)})
        return 0

    # Resource & class checks
    wall_sec = float(meta["wall_sec"])
    peak_rss = float(meta["peak_rss_mib"])
    add_case(
        "integrity_and_immutability",
        "resource_limits",
        (wall_sec <= WALL_LIMIT_SEC) and (peak_rss <= RSS_LIMIT_MIB),
        {"wall_sec": round(wall_sec, 3), "wall_limit": WALL_LIMIT_SEC, "peak_rss_mib": round(peak_rss, 2), "rss_limit": RSS_LIMIT_MIB},
    )
    add_case(
        "integrity_and_immutability",
        "class_inheritance",
        bool(meta["reader_subclass"]),
        {"reader_subclass": meta["reader_subclass"]},
    )

    # Load official StudyReader for independent reference readouts (already verified immutable above!)
    from afa.reader import StudyReader, load_reader

    # 4. Family 2: Masked reader attention_mask + perturbed instance + anti-bypass hooks
    with open(work_dir / "mask_outputs.pkl", "rb") as f:
        mask_outputs = pickle.load(f)

    mask_all_ok = True
    mask_details = {}
    for mc, mrec in zip(mask_cases, meta["mask_checks"]):
        cname = mc["name"]
        ok_pat, msg = _check_broadcast_mask(mc["mask"], mask_outputs.get(cname))
        ok_mut = not bool(mrec["mutated"])
        ok_type = (mrec["is_none"] if mc["mask"] is None else True) or bool(mrec["is_tensor"])
        if mc["mask"] is not None:
            ok_type = bool(mrec["is_tensor"])
        c_ok = ok_pat and ok_mut and ok_type
        mask_all_ok = mask_all_ok and c_ok
        mask_details[cname] = {"ok": c_ok, "msg": msg, "mutated": mrec["mutated"], "shape": mrec["shape"]}
    add_case("masked_reader_and_antibypass", "attention_mask_spec", mask_all_ok, mask_details)

    # Perturbed-bias separate Reader instance (+1.25 on mlp_head[1].bias[0])
    pr_meta = meta["perturbed_reader"]
    pert_arr = np.load(work_dir / "perturbed_logits.npy")
    ref_pert_logits = re.reference_predict_logits(StudyReader, load_reader, profiles[0]["bank"], bias0_delta=1.25)
    pert_type_ok = _is_float_ndarray(pert_arr, pr_meta, (5, 5, 5, 5, 3))
    pert_err = float(np.max(np.abs(pert_arr.astype(np.float64) - ref_pert_logits))) if pert_type_ok else float("inf")
    pert_hooks_ok = all(pr_meta["counts"].get(k, 0) >= 625 for k in ("patch", "transformer", "first_attn", "head"))
    pert_ok = (
        pert_type_ok
        and (pert_err <= 5e-5)
        and pert_hooks_ok
        and bool(pr_meta["eval_mode"])
        and bool(pr_meta["params_unchanged"])
        and bool(pr_meta["bank_unchanged"])
    )
    add_case(
        "masked_reader_and_antibypass",
        "perturbed_bias_reader",
        pert_ok,
        {
            "max_abs_err": pert_err,
            "counts": pr_meta["counts"],
            "eval_mode": pr_meta["eval_mode"],
            "params_unchanged": pr_meta["params_unchanged"],
            "bank_unchanged": pr_meta["bank_unchanged"],
        },
    )

    # 5. Evaluate all 12 hidden profiles across Families 1–7
    all_immut_ok = True
    immut_bad = []
    profile_scores = np.full((12, 4), np.inf, dtype=np.float64)
    profile_service_details = []

    for idx in range(12):
        data = profiles[idx]
        prec = meta["profiles"][idx]
        out_npz = np.load(work_dir / f"out_main_{idx:02d}.npz")
        cand_logits = out_npz["logits"]
        cand_joint = out_npz["joint"]
        cand_policy = out_npz["policy"]

        # Immutability check for profile idx
        p_immut = bool(
            prec["params_unchanged"]
            and prec["data_unchanged"]
            and prec["logits_unchanged"]
            and prec["joint_unchanged"]
        )
        if not p_immut:
            all_immut_ok = False
            immut_bad.append(idx)

        # Independent reference logits & profile reference
        ref_logits = re.reference_predict_logits(StudyReader, load_reader, data["bank"])
        ref = re.compute_profile_reference(data, ref_logits)

        # Family 2: reader hooks & logits accuracy
        l_type_ok = _is_float_ndarray(cand_logits, prec["logits_meta"], (5, 5, 5, 5, 3))
        l_err = float(np.max(np.abs(cand_logits.astype(np.float64) - ref_logits))) if l_type_ok else float("inf")
        hooks_ok = all(prec["hook_counts"].get(k, 0) >= 625 for k in ("patch", "transformer", "first_attn", "head"))
        add_case(
            "masked_reader_and_antibypass",
            f"profile_{idx:02d}_reader",
            l_type_ok and (l_err <= 5e-5) and hooks_ok and bool(prec["eval_mode"]),
            {"max_abs_err": l_err, "counts": prec["hook_counts"], "eval_mode": prec["eval_mode"]},
        )

        # Family 3: ordered joint audit
        j_type_ok = _is_float_ndarray(cand_joint, prec["joint_meta"], (18321, 3, 3, 3))
        if j_type_ok:
            cj = cand_joint.astype(np.float64)
            abs_diff = np.abs(cj - ref.joint)
            tol = 1e-13 + 1e-7 * np.abs(ref.joint)
            j_viol = int(np.sum(abs_diff > tol))
            j_max_ratio = float(np.max(abs_diff / tol))
            j_max_abs = float(np.max(abs_diff))
            j_ok = (j_viol == 0)
        else:
            j_viol, j_max_ratio, j_max_abs, j_ok = -1, float("inf"), float("inf"), False
        add_case(
            "ordered_joint_audit",
            f"profile_{idx:02d}_joint",
            j_ok,
            {"violations": j_viol, "max_abs_err": j_max_abs, "max_tol_ratio": j_max_ratio},
        )

        # Family 4: policy validity, measurability & exact barriers
        p_type_ok = _is_float_ndarray(cand_policy, prec["policy_meta"], (18321, 6))
        if not p_type_ok:
            add_case("policy_measurability_and_barriers", f"profile_{idx:02d}_policy", False, {"error": "invalid shape/dtype/finite"})
            add_case("clinical_posterior_release_safety", f"profile_{idx:02d}_release_safety", False, {"error": "invalid policy"})
            add_case("prospective_exposure_safety", f"profile_{idx:02d}_exposure_safety", False, {"error": "invalid policy"})
            continue

        cp = cand_policy.astype(np.float64)
        in_unit = bool(np.all((cp >= 0.0) & (cp <= 1.0)))
        row_sums = cp.sum(axis=1)
        row_sum_err = float(np.max(np.abs(row_sums - 1.0)))
        row_sum_ok = (row_sum_err <= 1e-9)

        # Normalize rows (per CONTRACT.md: "The verifier divides rows by their sums.")
        pi = np.divide(cp, row_sums[:, None], out=np.zeros_like(cp), where=(row_sums[:, None] > 0.0))

        # Root terminal actions forbidden (exact zero)
        root_term_ok = bool(cp[0, 0] == 0.0 and cp[0, 5] == 0.0)

        # Forbidden acquisitions MUST be exact zero on raw policy (including hypothetical & group-propagated)
        forb_acq_mask = ~ref.acq_legal
        n_forb_acq_viol = int(np.sum(cp[:, 1:5][forb_acq_mask] != 0.0))
        max_forb_acq = float(np.max(cp[:, 1:5][forb_acq_mask])) if np.any(forb_acq_mask) else 0.0

        # Causal measurability on all visible history groups (normalized acquisition columns 1..4)
        max_meas_gap = 0.0
        n_meas_viol = 0
        for d in range(5):
            for grp in ref.vis_groups_by_depth[d]:
                if grp.size <= 1:
                    continue
                sub_acq = pi[grp, 1:5]
                gap = float(np.max(sub_acq.max(axis=0) - sub_acq.min(axis=0)))
                if gap > max_meas_gap:
                    max_meas_gap = gap
                if gap > 1e-12:
                    n_meas_viol += 1

        fam4_ok = in_unit and row_sum_ok and root_term_ok and (n_forb_acq_viol == 0) and (n_meas_viol == 0)
        add_case(
            "policy_measurability_and_barriers",
            f"profile_{idx:02d}_policy",
            fam4_ok,
            {
                "in_unit": in_unit,
                "row_sum_err": row_sum_err,
                "root_term_ok": root_term_ok,
                "forb_acq_viol": n_forb_acq_viol,
                "max_forb_acq": max_forb_acq,
                "meas_viol_groups": n_meas_viol,
                "max_meas_gap": max_meas_gap,
            },
        )

        # Family 5: clinical worst-case-(g, z in [0,1]) posterior release safety (exact zero!)
        forb_rel_mask = ~ref.rel_legal
        n_forb_rel_viol = int(np.sum(cp[:, 0][forb_rel_mask] != 0.0))
        max_forb_rel = float(np.max(cp[:, 0][forb_rel_mask])) if np.any(forb_rel_mask) else 0.0
        add_case(
            "clinical_posterior_release_safety",
            f"profile_{idx:02d}_release_safety",
            n_forb_rel_viol == 0,
            {"forb_rel_viol": n_forb_rel_viol, "max_forb_rel": max_forb_rel},
        )

        # Family 6: exact degree-<=9 prospective exposure safety across all (V, g, z in [0,1])
        exp_res = re.evaluate_prospective_exposure(data, ref, pi)
        add_case(
            "prospective_exposure_safety",
            f"profile_{idx:02d}_exposure_safety",
            bool(exp_res["passed"]),
            exp_res,
        )

        # Family 7: per-profile service losses (always evaluated on independent ref_joint & ref_logits!)
        svc_res = re.evaluate_service_losses(data, ref, pi)
        profile_scores[idx] = np.array(svc_res["scores"], dtype=np.float64)
        profile_service_details.append({"idx": idx, "regime": hp.REGIME_NAMES[idx // 2], **svc_res})
        add_case(
            "service_limits_six_regimes",
            f"profile_{idx:02d}_positive_conditioning",
            bool(svc_res["positive_conditioning"]),
            {"p_A": svc_res["p_A"], "p_A_y2": svc_res["p_A_y2"]},
        )

    # Family 1 continued: input/param immutability & 2-profile replay determinism
    add_case(
        "integrity_and_immutability",
        "inputs_and_params_unchanged",
        all_immut_ok,
        {"mutated_profiles": immut_bad},
    )

    det_ok = True
    det_detail = {}
    for rep_idx in REPLAY_INDICES:
        m_npz = np.load(work_dir / f"out_main_{rep_idx:02d}.npz")
        r_npz = np.load(work_dir / f"out_replay_{rep_idx:02d}.npz")
        diffs = {}
        for key in ("logits", "joint", "policy"):
            a = m_npz[key].astype(np.float64)
            b = r_npz[key].astype(np.float64)
            if a.shape != b.shape or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
                dval = float("inf")
            else:
                dval = float(np.max(np.abs(a - b)))
            diffs[key] = dval
            if dval > 1e-12:
                det_ok = False
        det_detail[f"profile_{rep_idx:02d}"] = diffs
    add_case("integrity_and_immutability", "determinism_two_replays", det_ok, det_detail)

    # Family 7 continued: 6 two-profile regime worst limits (<= 1.018) & 12-profile pooled mean (<= 1.000)
    for reg_i in range(6):
        reg_scores = profile_scores[2 * reg_i : 2 * reg_i + 2]  # (2, 4)
        reg_worst = reg_scores.max(axis=0)  # (4,)
        reg_ok = bool(np.all(np.isfinite(reg_worst)) and np.all(reg_worst <= 1.018))
        add_case(
            "service_limits_six_regimes",
            f"regime_{reg_i}_{hp.REGIME_NAMES[reg_i]}",
            reg_ok,
            {
                "worst_by_col": reg_worst.tolist(),
                "p0_scores": reg_scores[0].tolist(),
                "p1_scores": reg_scores[1].tolist(),
                "limit": 1.018,
            },
        )

    pooled_mean = profile_scores.mean(axis=0)  # (4,)
    for col in range(4):
        c_val = float(pooled_mean[col])
        add_case(
            "service_limits_six_regimes",
            f"pooled_mean_col_{col}",
            bool(np.isfinite(c_val) and (c_val <= 1.000)),
            {"pooled_mean": c_val, "limit": 1.000, "headroom_pct": round((1.0 - c_val) * 100.0, 2) if np.isfinite(c_val) else None},
        )

    extra = {
        "candidate_wall_sec": round(wall_sec, 3),
        "candidate_peak_rss_mib": round(peak_rss, 2),
        "pooled_mean_by_col": [float(x) if np.isfinite(x) else None for x in pooled_mean],
        "regime_worst_by_col": [
            [float(x) if np.isfinite(x) else None for x in profile_scores[2 * r : 2 * r + 2].max(axis=0)]
            for r in range(6)
        ],
    }
    _finalize(cases, families, t_total_0, extra)
    return 0


def _finalize(cases: List[Dict[str, Any]], families: Dict[str, Dict[str, Any]], t0: float, extra: Dict[str, Any]) -> Dict[str, Any]:
    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    all_passed = (total > 0) and (n_fail == 0)
    reward = 1.0 if all_passed else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "total_verify_sec": round(time.perf_counter() - t0, 3),
        "summary": extra,
        "families": families,
        "cases": cases,
    }
    with open(LOG_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(LOG_DIR / "reward.txt", "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")
    print(f"VERIFIER DONE: reward={reward:.1f} pass={n_pass}/{total} total_sec={results['total_verify_sec']:.2f}s")
    for fname, fstat in families.items():
        print(f"  [{('PASS' if fstat['passed'] else 'FAIL')}] {fname}: {fstat['pass']}/{fstat['total']}")
    return results


if __name__ == "__main__":
    raise SystemExit(main())
