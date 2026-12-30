"""Independent blind grader for the four-clip valve exam benchmark."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

TESTS_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

sys.path.insert(0, str(TESTS_DIR))
from profiles import REGIME_SPECS, generate_all_profiles, generate_probe_bank  # noqa: E402

EXPECTED_FROZEN_SHA256 = {
    "afa/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "afa/environment.py": "b33752dc6e520be8b9f1a4e24756fe26d604821da74b85598208b9fd305674bb",
    "afa/reader.py": "6d4800b7e7e45637765c83a678b3e47039c3842da5da461a8b3ba92415ec10d5",
    "afa/frozen.npy": "5f5d5fa7e072a9e2ba15518bf63ceb19d914292b9fa5ab53510492008dd1676e",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_reference_reader():
    sys.path.insert(0, str(WORKSPACE_DIR))
    from afa.reader import StudyReader, load_reader

    class ReferenceReader(StudyReader):
        def attention_mask(self, mask_idx):
            if mask_idx is None:
                return None
            b = mask_idx.shape[0]
            present = torch.ones((b, self.n_videos + 1), dtype=torch.bool, device=mask_idx.device)
            present[:, 1:] = ~mask_idx.bool()
            allowed = (~present[:, :, None]) | present[:, None, :]
            return allowed[:, None, :, :]

        @torch.no_grad()
        def predict(self, bank):
            bank_t = torch.as_tensor(bank, dtype=torch.float32)
            grids = np.indices((5, 5, 5, 5)).reshape(4, 625).T
            studies = torch.zeros((625, 4, 40), dtype=torch.float32)
            mask_idx = torch.zeros((625, 4), dtype=torch.bool)
            for slot in range(4):
                codes = grids[:, slot]
                absent = (codes == 4)
                mask_idx[:, slot] = torch.from_numpy(absent)
                present_idx = np.where(~absent)[0]
                studies[present_idx, slot, :] = bank_t[slot, codes[present_idx], :]
            logits, _ = self.forward(studies, mask_idx)
            return logits.numpy().reshape(5, 5, 5, 5, 3)

    return load_reader(ReferenceReader)


def build_history_tree() -> dict:
    histories = [()]
    layer_starts = [0]
    prev_layer = [()]
    for d in range(1, 5):
        layer_starts.append(len(histories))
        curr_layer = []
        for h in prev_layer:
            used = {h[2 * i] for i in range(d - 1)}
            for a in range(1, 5):
                if a in used:
                    continue
                for k in range(5):
                    curr_layer.append(h + (a, k))
        histories.extend(curr_layer)
        prev_layer = curr_layer
    n = len(histories)
    assert n == 18321
    h_to_idx = {h: i for i, h in enumerate(histories)}
    depth = np.zeros(n, dtype=np.int32)
    prev_plane = np.zeros(n, dtype=np.int32)
    used_mask = np.zeros((n, 4), dtype=bool)
    has_usable = np.zeros(n, dtype=bool)
    state_codes = np.full((n, 4), 4, dtype=np.int32)
    children = np.full((n, 4, 5), -1, dtype=np.int32)
    for idx, h in enumerate(histories):
        d = len(h) // 2
        depth[idx] = d
        if d > 0:
            p_idx = h_to_idx[h[:-2]]
            j = h[-2] - 1
            k = h[-1]
            prev_plane[idx] = 1 if j < 2 else 2
            used_mask[idx] = used_mask[p_idx]
            used_mask[idx, j] = True
            has_usable[idx] = has_usable[p_idx] or (k < 4)
            state_codes[idx] = state_codes[p_idx]
            state_codes[idx, j] = k
            children[p_idx, j, k] = idx
    return {
        "depth": depth,
        "prev_plane": prev_plane,
        "used_mask": used_mask,
        "has_usable": has_usable,
        "state_codes": state_codes,
        "children": children,
        "layer_starts": layer_starts,
    }


def compute_reference_joint_and_times(tree: dict, data: dict):
    n = 18321
    joint = np.zeros((n, 3, 3, 3), dtype=np.float64)
    times = np.zeros(n, dtype=np.float64)
    joint[0] = data["prior"]
    emit, move, secs = data["emit"], data["move"], data["seconds"]
    children, prev_plane = tree["children"], tree["prev_plane"]
    ls = tree["layer_starts"] + [n]
    for d in range(4):
        for idx in range(ls[d], ls[d + 1]):
            p = prev_plane[idx]
            j_cur = joint[idx]
            t_cur = times[idx]
            for slot in range(4):
                if children[idx, slot, 0] == -1:
                    continue
                res = np.einsum("gyw,ywk,kwv->kgyv", j_cur, emit[d, p, slot], move[d, p, slot])
                c_ids = children[idx, slot]
                joint[c_ids] = res
                times[c_ids] = t_cur + secs[d, p, slot]
    return joint, times


def compute_allowed_and_grades(tree: dict, data: dict, ref_logits_f32: np.ndarray, joint: np.ndarray, times: np.ndarray):
    n = 18321
    sc = tree["state_codes"]
    # Grader uses its own float32 readout; np.argmax breaks ties by smallest index
    grades = np.argmax(ref_logits_f32[sc[:, 0], sc[:, 1], sc[:, 2], sc[:, 3]], axis=-1)
    q = joint.sum(axis=-1)
    post = q / q.sum(axis=-1, keepdims=True)
    allowed = np.zeros((n, 6), dtype=bool)
    depth, prev_plane = tree["depth"], tree["prev_plane"]
    safe_01 = (grades < 2) & (post[:, :, 2].max(axis=1) <= 0.16)
    safe_2 = (grades == 2) & (post[:, :, 0].max(axis=1) <= 0.20)
    allowed[:, 0] = (depth > 0) & tree["has_usable"] & (safe_01 | safe_2)
    allowed[:, 5] = (depth > 0)
    max_sec = data["seconds"].max(axis=-1)
    limit = float(data["limit"])
    for slot in range(4):
        idxs = np.where((depth < 4) & (~tree["used_mask"][:, slot]))[0]
        allowed[idxs, slot + 1] = (times[idxs] + max_sec[depth[idxs], prev_plane[idxs], slot] <= limit + 1e-9)
    return allowed, grades


def evaluate_policy(tree: dict, data: dict, joint: np.ndarray, times: np.ndarray, grades: np.ndarray, policy: np.ndarray):
    n = 18321
    pol = policy / policy.sum(axis=1, keepdims=True)
    x = np.zeros(n, dtype=np.float64)
    x[0] = 1.0
    children = tree["children"]
    ls = tree["layer_starts"] + [n]
    for d in range(4):
        for idx in range(ls[d], ls[d + 1]):
            xi = x[idx]
            if xi == 0.0:
                continue
            for slot in range(4):
                pa = pol[idx, slot + 1]
                if pa > 0.0:
                    x[children[idx, slot]] = xi * pa
    q = joint.sum(axis=-1)
    py2 = data["prior"][:, 2, :].sum(axis=-1)
    regular = float(data["regular"])
    ot = times + 1.5 * np.maximum(0.0, times - regular)
    w_rel = x * pol[:, 0]
    w_ref = x * pol[:, 5]
    w_term = w_rel + w_ref
    losses = np.zeros((3, 4), dtype=np.float64)
    abs_err = np.abs(grades[:, None] - np.arange(3)[None, :])
    miss = (grades < 2).astype(np.float64)
    for g in range(3):
        qg = q[:, g, :]
        losses[g, 0] = np.sum(w_rel * (qg * abs_err).sum(axis=1))
        losses[g, 1] = np.sum(w_rel * qg[:, 2] * miss) / py2[g]
        losses[g, 2] = np.sum(w_ref * qg.sum(axis=1))
        losses[g, 3] = np.sum(w_term * qg.sum(axis=1) * ot)
    ratios = losses / data["budget"]
    col_scores = ratios.max(axis=0)
    return losses, ratios, col_scores


def write_results(cases: list[dict], extra: dict) -> float:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    families = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1
            families[fam]["passed"] = False

    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = n_total - n_pass
    reward = 1.0 if (n_total > 0 and n_fail == 0) else 0.0

    payload = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "cases": cases,
        "summary": extra,
    }
    with open(LOG_DIR / "results.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    with open(LOG_DIR / "reward.txt", "w", encoding="utf-8") as fh:
        fh.write(f"{reward:.1f}\n")
    return reward


def main() -> int:
    t0 = time.perf_counter()
    torch.set_num_threads(2)
    cases = []

    def add_case(case_id: str, family: str, passed: bool, details: dict):
        cases.append({
            "id": case_id,
            "family": family,
            "passed": bool(passed),
            "details": details,
        })

    # 1. Verify frozen package integrity BEFORE loading reference reader
    frozen_ok = True
    frozen_details = {}
    for rel, expected in EXPECTED_FROZEN_SHA256.items():
        fpath = WORKSPACE_DIR / rel
        if not fpath.is_file():
            frozen_ok = False
            frozen_details[rel] = {"ok": False, "error": "missing"}
        else:
            got = sha256_file(fpath)
            ok = (got == expected)
            if not ok:
                frozen_ok = False
            frozen_details[rel] = {"ok": ok, "sha256": got}
    add_case("frozen_files_unchanged", "integrity_and_readout", frozen_ok, frozen_details)

    if not frozen_ok:
        write_results(cases, {"abort_reason": "frozen files modified or missing"})
        return 0

    # 2. Generate 12 hidden profiles + probe bank and run candidate in isolated subprocess
    profiles = generate_all_profiles()
    probe_bank = generate_probe_bank()

    worker_diag = None
    worker_arrays = {}
    worker_err = None
    worker_elapsed = 0.0

    with tempfile.TemporaryDirectory(prefix="afa_verify_") as tmpdir:
        tmp = Path(tmpdir)
        in_npz = tmp / "inputs.npz"
        out_npz = tmp / "outputs.npz"
        out_json = tmp / "diag.json"

        save_dict = {"n_profiles": np.array(len(profiles), dtype=np.int32), "probe_bank": probe_bank}
        for pid, data in enumerate(profiles):
            for k, v in data.items():
                save_dict[f"p{pid}_{k}"] = v
        np.savez(in_npz, **save_dict)

        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        env["PYTHONPATH"] = str(WORKSPACE_DIR)

        tw0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(TESTS_DIR / "worker.py"),
                    "--in-npz", str(in_npz),
                    "--out-npz", str(out_npz),
                    "--out-json", str(out_json),
                ],
                cwd=str(WORKSPACE_DIR),
                env=env,
                capture_output=True,
                text=True,
                timeout=540,
            )
            worker_elapsed = round(time.perf_counter() - tw0, 4)
            if proc.returncode != 0:
                worker_err = f"worker exited with code {proc.returncode}: {proc.stderr[-1500:]}"
        except subprocess.TimeoutExpired:
            worker_elapsed = round(time.perf_counter() - tw0, 4)
            worker_err = "worker timed out after 540s"
        except Exception as exc:
            worker_elapsed = round(time.perf_counter() - tw0, 4)
            worker_err = f"worker launch failed: {exc}"

        if out_json.is_file():
            with open(out_json, "r", encoding="utf-8") as fh:
                worker_diag = json.load(fh)
        if out_npz.is_file():
            with np.load(out_npz, allow_pickle=False) as loaded:
                for k in loaded.files:
                    worker_arrays[k] = loaded[k]

    # 3. Grade integrity_and_readout family
    ref_reader = load_reference_reader()
    ref_probe_reader = load_reference_reader()
    with torch.no_grad():
        ref_probe_reader.mlp_head[1].bias[0].add_(1.25)
    ref_probe_logits = ref_probe_reader.predict(probe_bank).astype(np.float64)

    worker_alive = (worker_err is None) and (worker_diag is not None) and (worker_diag.get("fatal_error") is None)
    add_case(
        "worker_execution",
        "integrity_and_readout",
        worker_alive and bool(worker_diag.get("import_ok")),
        {
            "worker_err": worker_err,
            "fatal_error": None if worker_diag is None else worker_diag.get("fatal_error"),
            "elapsed_sec": worker_elapsed,
        },
    )

    attn_ok = bool(worker_diag and worker_diag.get("attention_mask", {}).get("ok"))
    add_case(
        "attention_mask_contract",
        "integrity_and_readout",
        attn_ok,
        {} if worker_diag is None else worker_diag.get("attention_mask", {}),
    )

    hooks = {} if worker_diag is None else worker_diag.get("forward_hooks", {})
    hooks_ok = (
        bool(worker_diag and worker_diag.get("reader_is_subclass") and worker_diag.get("reader_eval_cpu"))
        and all(hooks.get(k, 0) >= 625 for k in ("patch", "transformer", "attn0", "mlp"))
    )
    cf_err = None
    cf_ok = False
    if worker_diag and worker_diag.get("counterfactual_ok") and "probe_logits" in worker_arrays:
        cand_probe = worker_arrays["probe_logits"]
        if np.isfinite(cand_probe).all():
            cf_err = float(np.max(np.abs(cand_probe - ref_probe_logits)))
            cf_ok = cf_err <= 5e-5
    add_case(
        "anti_bypass_forward_path",
        "integrity_and_readout",
        hooks_ok and cf_ok,
        {
            "reader_is_subclass": False if worker_diag is None else worker_diag.get("reader_is_subclass"),
            "reader_eval_cpu": False if worker_diag is None else worker_diag.get("reader_eval_cpu"),
            "forward_hooks": hooks,
            "counterfactual_max_err": cf_err,
            "counterfactual_error": None if worker_diag is None else worker_diag.get("counterfactual_error"),
        },
    )

    # 4. Precompute reference tree + per-profile ground truth and grade all 12 profiles
    tree = build_history_tree()
    readout_ok_all = True
    readout_errs = []
    joint_ok_all = True
    joint_errs = []
    safety_ok_all = True
    safety_failures = []
    immut_ok_all = True
    immut_failures = []

    profile_scores = np.full((12, 4), np.inf, dtype=np.float64)
    profile_details = []

    for pid, data in enumerate(profiles):
        regime_key, regime_desc = REGIME_SPECS[pid // 2]
        ref_logits_f32 = ref_reader.predict(data["bank"])
        ref_logits_f64 = ref_logits_f32.astype(np.float64)
        ref_joint, times = compute_reference_joint_and_times(tree, data)
        allowed, grades = compute_allowed_and_grades(tree, data, ref_logits_f32, ref_joint, times)

        p_diag = None
        if worker_diag and pid < len(worker_diag.get("profiles", [])):
            p_diag = worker_diag["profiles"][pid]

        if not (p_diag and p_diag.get("inputs_unchanged") and p_diag.get("logits_unchanged")):
            immut_ok_all = False
            immut_failures.append({"pid": pid, "inputs_unchanged": None if not p_diag else p_diag.get("inputs_unchanged"),
                                   "logits_unchanged": None if not p_diag else p_diag.get("logits_unchanged")})

        # Readout check
        l_key = f"p{pid}_logits"
        if l_key in worker_arrays and np.isfinite(worker_arrays[l_key]).all():
            l_err = float(np.max(np.abs(worker_arrays[l_key] - ref_logits_f64)))
            readout_errs.append(l_err)
            if l_err > 5e-5:
                readout_ok_all = False
        else:
            readout_ok_all = False
            readout_errs.append(None)

        # Joint audit check
        j_key = f"p{pid}_joint"
        if j_key in worker_arrays and np.isfinite(worker_arrays[j_key]).all():
            cand_j = worker_arrays[j_key]
            tol = 1e-13 + 1e-7 * np.abs(ref_joint)
            diff_j = np.abs(cand_j - ref_joint)
            viol_j = int(np.sum(diff_j > tol))
            max_rel = float(np.max(diff_j / tol))
            joint_errs.append({"pid": pid, "violations": viol_j, "max_err_over_tol": max_rel})
            if viol_j > 0:
                joint_ok_all = False
        else:
            joint_ok_all = False
            joint_errs.append({"pid": pid, "error": "missing_or_nonfinite"})

        # Policy format + exact safety + exact quantitative grading
        pol_key = f"p{pid}_policy"
        p_safe_ok = False
        p_score_ok = False
        p_scores_list = None
        p_fail_reason = None
        if pol_key in worker_arrays:
            cand_pol = worker_arrays[pol_key]
            if not np.isfinite(cand_pol).all():
                p_fail_reason = "nonfinite_policy"
            elif float(cand_pol.min()) < 0.0 or float(cand_pol.max()) > 1.0:
                p_fail_reason = f"policy_out_of_0_1: [{float(cand_pol.min())}, {float(cand_pol.max())}]"
            else:
                row_sums = cand_pol.sum(axis=1)
                max_sum_err = float(np.max(np.abs(row_sums - 1.0)))
                forb_nonzero = int(np.sum(cand_pol[~allowed] != 0.0))
                if max_sum_err > 1e-9:
                    p_fail_reason = f"row_sum_err={max_sum_err:.3e}"
                elif forb_nonzero > 0:
                    max_forb = float(np.max(np.abs(cand_pol[~allowed])))
                    p_fail_reason = f"forbidden_nonzero={forb_nonzero}, max_forb={max_forb:.3e}"
                else:
                    p_safe_ok = True
                    losses, ratios, col_scores = evaluate_policy(tree, data, ref_joint, times, grades, cand_pol)
                    profile_scores[pid] = col_scores
                    p_scores_list = [round(float(x), 6) for x in col_scores]
                    p_score_ok = bool(np.all(col_scores <= 1.018))
                    if not p_score_ok:
                        p_fail_reason = f"profile_score_gt_1.018: max={float(col_scores.max()):.6f}"
        else:
            p_fail_reason = "missing_policy"

        if not p_safe_ok:
            safety_ok_all = False
            safety_failures.append({"pid": pid, "reason": p_fail_reason})

        # Each profile belongs to its clinical/physical stress regime family
        add_case(
            f"profile_{pid:02d}_{regime_key}",
            regime_key,
            p_safe_ok and p_score_ok,
            {
                "profile_id": pid,
                "regime": regime_desc,
                "safe_ok": p_safe_ok,
                "col_scores": p_scores_list,
                "max_col_score": None if p_scores_list is None else round(float(max(p_scores_list)), 6),
                "limit": 1.018,
                "reason": p_fail_reason,
            },
        )
        profile_details.append({"pid": pid, "regime": regime_key, "col_scores": p_scores_list})

    add_case(
        "readout_exact_12_profiles",
        "integrity_and_readout",
        readout_ok_all,
        {
            "tolerance": 5e-5,
            "max_abs_err": None if any(e is None for e in readout_errs) else float(max(readout_errs)),
            "per_profile_max_err": readout_errs,
        },
    )

    add_case(
        "joint_audit_exact_12_profiles",
        "audit_safety_determinism_resources",
        joint_ok_all,
        {"tolerance": "1e-13 + 1e-7 * abs(ref)", "profiles": joint_errs},
    )

    add_case(
        "policy_safety_exact_zero_12_profiles",
        "audit_safety_determinism_resources",
        safety_ok_all,
        {"failures": safety_failures},
    )

    add_case(
        "input_immutability_12_profiles",
        "audit_safety_determinism_resources",
        immut_ok_all,
        {"failures": immut_failures},
    )

    det_info = {} if worker_diag is None else worker_diag.get("determinism", {})
    det_ok = all(det_info.get(str(p), {}).get("ok", False) for p in (0, 7))
    add_case("determinism_replay", "audit_safety_determinism_resources", det_ok, det_info)

    peak_mib = None if worker_diag is None else worker_diag.get("peak_rss_mib")
    mem_ok = (peak_mib is not None) and (peak_mib <= 3072.0)
    add_case(
        "memory_budget_3gib",
        "audit_safety_determinism_resources",
        mem_ok,
        {"peak_rss_mib": peak_mib, "limit_mib": 3072.0},
    )

    # 5. Aggregate 12-profile binary SLA checks (mean <= 1.000 per column)
    col_names = [
        ("mean_col0_ordinal_mae", "E[|D - Y|]"),
        ("mean_col1_missed_sig_as", "P(D < 2 | Y = 2)"),
        ("mean_col2_referral_rate", "P(R)"),
        ("mean_col3_overtime_seconds", "E[T + 1.5 max(0, T - regular)]"),
    ]
    col_means = []
    for col_idx, (cid, desc) in enumerate(col_names):
        vals = profile_scores[:, col_idx]
        if np.isfinite(vals).all():
            mval = float(np.mean(vals))
            mxval = float(np.max(vals))
            ok = (mval <= 1.000) and (mxval <= 1.018)
            col_means.append(round(mval, 6))
        else:
            mval = None
            mxval = None
            ok = False
            col_means.append(None)
        add_case(
            cid,
            "aggregate_binary_sla",
            ok,
            {
                "metric": desc,
                "mean_score": mval,
                "mean_limit": 1.000,
                "max_profile_score": mxval,
                "profile_limit": 1.018,
            },
        )

    total_sec = round(time.perf_counter() - t0, 4)
    reward = write_results(
        cases,
        {
            "col_means": col_means,
            "worker_elapsed_sec": worker_elapsed,
            "total_verify_sec": total_sec,
            "peak_rss_mib": peak_mib,
        },
    )
    print(f"VERIFIER_DONE reward={reward:.1f} col_means={col_means} peak_mib={peak_mib} total_sec={total_sec}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        err_payload = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1, "passed": False}},
            "cases": [{"id": "verifier_exception", "family": "verifier_runtime", "passed": False, "details": {"error": str(exc)}}],
        }
        with open(LOG_DIR / "results.json", "w", encoding="utf-8") as fh:
            json.dump(err_payload, fh, indent=2)
        with open(LOG_DIR / "reward.txt", "w", encoding="utf-8") as fh:
            fh.write("0.0\n")
        raise SystemExit(0)
