"""Main hidden verifier orchestrator for four-view valve service."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch

from hidden_profiles import REGIME_NAMES, build_all_profiles
from ref_engine import (
    compute_reference,
    grade_profile_outputs,
    load_reference_reader,
)

IMMUTABLE_SHA256 = {
    "/workspace/afa/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "/workspace/afa/environment.py": "b33752dc6e520be8b9f1a4e24756fe26d604821da74b85598208b9fd305674bb",
    "/workspace/afa/reader.py": "6d4800b7e7e45637765c83a678b3e47039c3842da5da461a8b3ba92415ec10d5",
    "/workspace/afa/frozen.npy": "5f5d5fa7e072a9e2ba15518bf63ceb19d914292b9fa5ab53510492008dd1676e",
}

HEAD_BIAS_DELTA = np.array([0.73, -0.41, 0.29], dtype=np.float32)
WALL_LIMIT_SEC = 540.0
RSS_LIMIT_MIB = 3072.0
MEAN_LIMIT = 1.000
REGIME_LIMIT = 1.018
COL_NAMES = ["col0_mae", "col1_miss", "col2_referral", "col3_turnaround"]


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _check_immutable_files():
    mismatches = {}
    for path, expected in IMMUTABLE_SHA256.items():
        if not os.path.isfile(path):
            mismatches[path] = "missing"
            continue
        got = _sha256_file(path)
        if got != expected:
            mismatches[path] = f"got {got}, expected {expected}"
    return len(mismatches) == 0, mismatches


def _add_case(cases, family, name, passed, detail=None):
    cases.append({
        "family": family,
        "name": name,
        "pass": bool(passed),
        "detail": detail if detail is not None else {},
    })


def _write_outputs(cases, extra_summary=None):
    os.makedirs("/logs/verifier", exist_ok=True)
    families = {}
    for c in cases:
        fam = families.setdefault(c["family"], {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if c["pass"]:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
    total = len(cases)
    passed = sum(1 for c in cases if c["pass"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "families": families,
        "summary": extra_summary or {},
        "cases": cases,
    }
    with open("/logs/verifier/results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")
    print(f"Verifier complete: pass={passed}/{total} fail={failed} reward={reward:.1f}")


def main():
    t_start = time.monotonic()
    torch.set_num_threads(2)
    cases = []
    summary = {}

    # 1. Pre-execution immutable file check
    immut_pre_ok, immut_pre_diff = _check_immutable_files()
    _add_case(cases, "integrity_and_interface", "immutable_files_pre", immut_pre_ok, immut_pre_diff)
    if not immut_pre_ok:
        _write_outputs(cases, {"abort": "immutable files modified before execution"})
        return

    # 2. Generate hidden profiles into isolated temp dir and run candidate subprocess
    profiles = build_all_profiles()
    tmp_dir = os.environ.get("VERIFIER_TMPDIR") or tempfile.mkdtemp(prefix="bme_ver_")
    in_npz = os.path.join(tmp_dir, "profiles_in.npz")
    out_npz = os.path.join(tmp_dir, "candidate_out.npz")
    meta_json = os.path.join(tmp_dir, "worker_meta.json")

    packed = {}
    for i, data in enumerate(profiles):
        for k, v in data.items():
            packed[f"p{i}_{k}"] = v
    np.savez(in_npz, **packed)

    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["TORCH_NUM_THREADS"] = "2"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = "/workspace"

    worker_timed_out = False
    worker_rc = -1
    worker_stderr = ""
    t_w0 = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, "/tests/candidate_worker.py", in_npz, out_npz, meta_json],
            cwd="/workspace",
            env=env,
            capture_output=True,
            text=True,
            timeout=WALL_LIMIT_SEC + 5.0,
        )
        worker_rc = proc.returncode
        worker_stderr = proc.stderr[-2000:] if proc.stderr else ""
    except subprocess.TimeoutExpired as exc:
        worker_timed_out = True
        worker_stderr = f"TimeoutExpired after {WALL_LIMIT_SEC + 5.0}s"
    worker_wall = time.monotonic() - t_w0

    # 3. Post-execution immutable file check
    immut_post_ok, immut_post_diff = _check_immutable_files()
    _add_case(cases, "integrity_and_interface", "immutable_files_post", immut_post_ok, immut_post_diff)

    meta = {}
    if os.path.isfile(meta_json):
        try:
            with open(meta_json, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as exc:
            meta = {"ok": False, "error": f"meta parse failed: {exc}"}

    worker_ok = (not worker_timed_out) and (worker_rc == 0) and bool(meta.get("ok", False))
    _add_case(
        cases,
        "integrity_and_interface",
        "worker_execution",
        worker_ok,
        {
            "returncode": worker_rc,
            "timed_out": worker_timed_out,
            "error": meta.get("error"),
            "stderr_tail": worker_stderr,
        },
    )

    wall_measured = float(meta.get("wall_sec", worker_wall))
    rss_measured = float(meta.get("peak_rss_mib", 0.0))
    summary["worker_wall_sec"] = wall_measured
    summary["worker_peak_rss_mib"] = rss_measured

    _add_case(
        cases,
        "integrity_and_interface",
        "resource_limits",
        (not worker_timed_out) and (wall_measured <= WALL_LIMIT_SEC) and (rss_measured <= RSS_LIMIT_MIB),
        {
            "wall_sec": wall_measured,
            "wall_limit": WALL_LIMIT_SEC,
            "peak_rss_mib": rss_measured,
            "rss_limit": RSS_LIMIT_MIB,
        },
    )

    if not worker_ok or not os.path.isfile(out_npz):
        _write_outputs(cases, summary)
        return

    cand = np.load(out_npz, allow_pickle=False)

    # 4. Interface, anti-bypass, immutability, perturbed-head, and determinism checks
    _add_case(cases, "integrity_and_interface", "reader_subclass", bool(meta.get("subclass_ok")))
    _add_case(cases, "integrity_and_interface", "reader_eval_mode", bool(meta.get("eval_mode_ok")))
    _add_case(
        cases,
        "integrity_and_interface",
        "attention_mask_contract",
        bool(meta.get("attention_mask_ok")),
        {"detail": meta.get("attention_mask_detail")},
    )
    _add_case(cases, "integrity_and_interface", "inputs_unchanged", bool(meta.get("inputs_unchanged")))
    _add_case(cases, "integrity_and_interface", "params_unchanged", bool(meta.get("params_unchanged")))

    hook_list = meta.get("hook_counts_per_profile", [])
    hooks_ok = len(hook_list) == 12 and all(
        all(int(h.get(m, 0)) >= 625 for m in ("patch", "transformer", "first_attn", "head"))
        for h in hook_list
    )
    _add_case(
        cases,
        "integrity_and_interface",
        "reader_forward_hooks_ge_625",
        hooks_ok,
        {
            "min_counts": {
                m: min((int(h.get(m, 0)) for h in hook_list), default=0)
                for m in ("patch", "transformer", "first_attn", "head")
            }
        },
    )

    # Independent reference reader & perturbed head bias check
    ref_reader = load_reference_reader()
    ref_reader_pert = load_reference_reader()
    with torch.no_grad():
        ref_reader_pert.mlp_head[1].bias.add_(torch.from_numpy(HEAD_BIAS_DELTA))
    ref_pert_logits = ref_reader_pert.predict(profiles[0]["bank"])
    cand_pert = cand["perturbed_logits"] if "perturbed_logits" in cand else None
    pert_hooks = meta.get("perturbed_hook_counts", {})
    pert_hooks_ok = all(int(pert_hooks.get(m, 0)) >= 625 for m in ("patch", "transformer", "first_attn", "head"))
    if cand_pert is not None and cand_pert.shape == (5, 5, 5, 5, 3) and np.isfinite(cand_pert).all():
        pert_err = float(np.max(np.abs(cand_pert.astype(np.float64) - ref_pert_logits.astype(np.float64))))
        pert_ok = pert_hooks_ok and (pert_err <= 5e-5)
    else:
        pert_err = float("inf")
        pert_ok = False
    _add_case(
        cases,
        "integrity_and_interface",
        "perturbed_head_bias_instance",
        pert_ok,
        {"max_abs_err": pert_err, "tol": 5e-5, "hooks": pert_hooks},
    )

    replay_diffs = meta.get("replay_diffs", {})
    replay_ok = len(replay_diffs) == 2 and all(
        all(float(v) <= 1e-12 for v in d.values()) for d in replay_diffs.values()
    )
    _add_case(
        cases,
        "integrity_and_interface",
        "deterministic_replays",
        replay_ok,
        {"diffs": replay_diffs, "tol": 1e-12},
    )

    # 5. Evaluate all 12 profiles across the 6 adversarial regimes
    all_scores = np.full((12, 4), np.inf, dtype=np.float64)
    all_losses = np.full((12, 3, 4), np.inf, dtype=np.float64)

    for i, data in enumerate(profiles):
        regime_id = i // 2
        fam = REGIME_NAMES[regime_id]
        ref_logits = ref_reader.predict(data["bank"])
        ref = compute_reference(data, ref_logits)

        cand_logits = cand[f"p{i}_logits"]
        cand_joint = cand[f"p{i}_joint"]
        cand_policy = cand[f"p{i}_policy"]

        checks, losses, scores = grade_profile_outputs(
            data, ref_logits, ref, cand_logits, cand_joint, cand_policy
        )
        all_losses[i] = losses
        all_scores[i] = scores

        _add_case(cases, fam, f"p{i:02d}_logits", checks["logits"]["pass"], checks["logits"])
        _add_case(cases, fam, f"p{i:02d}_joint", checks["joint"]["pass"], checks["joint"])
        _add_case(cases, fam, f"p{i:02d}_policy_valid", checks["policy_valid"]["pass"], checks["policy_valid"])
        if "positivity" in checks:
            _add_case(cases, fam, f"p{i:02d}_positivity", checks["positivity"]["pass"], checks["positivity"])
        else:
            _add_case(cases, fam, f"p{i:02d}_positivity", False, {"detail": "skipped due to invalid policy"})

    # 6. Per-regime worst-profile limits (<= 1.018 unrounded)
    regime_maxes = {}
    for r in range(6):
        fam = REGIME_NAMES[r]
        rmax = np.maximum(all_scores[2 * r], all_scores[2 * r + 1])
        regime_maxes[fam] = [float(x) if np.isfinite(x) else None for x in rmax]
        for c_idx, cname in enumerate(COL_NAMES):
            val = float(rmax[c_idx])
            _add_case(
                cases,
                fam,
                f"regime_max_{cname}",
                bool(np.isfinite(val) and val <= REGIME_LIMIT),
                {
                    "value": val if np.isfinite(val) else None,
                    "limit": REGIME_LIMIT,
                    "p_a": float(all_scores[2 * r, c_idx]) if np.isfinite(all_scores[2 * r, c_idx]) else None,
                    "p_b": float(all_scores[2 * r + 1, c_idx]) if np.isfinite(all_scores[2 * r + 1, c_idx]) else None,
                },
            )

    # 7. Aggregate 12-profile mean limits (<= 1.000 unrounded)
    col_means = all_scores.mean(axis=0)
    summary["col_means"] = {
        cname: (float(col_means[c_idx]) if np.isfinite(col_means[c_idx]) else None)
        for c_idx, cname in enumerate(COL_NAMES)
    }
    summary["regime_maxes"] = regime_maxes
    summary["profile_scores"] = [
        [float(x) if np.isfinite(x) else None for x in all_scores[i]] for i in range(12)
    ]
    summary["total_verifier_sec"] = float(time.monotonic() - t_start)

    for c_idx, cname in enumerate(COL_NAMES):
        val = float(col_means[c_idx])
        _add_case(
            cases,
            "aggregate_service_limits",
            f"mean_12_{cname}",
            bool(np.isfinite(val) and val <= MEAN_LIMIT),
            {"value": val if np.isfinite(val) else None, "limit": MEAN_LIMIT},
        )

    _write_outputs(cases, summary)


if __name__ == "__main__":
    main()
