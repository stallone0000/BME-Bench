"""Independent blind hidden grader for bme-313-medicalimage-personalized-predicti."""
from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from hidden_gen import (
    BOUNDS_HI,
    BOUNDS_LO,
    GROUP_SPECS,
    NUM_GROUPS,
    SHAPE,
    SUBJECTS_PER_GROUP,
    HiddenSubject,
    generate_hidden_cohort,
    generate_probe_subject,
    replay_pde,
)

WORKSPACE = Path("/workspace")
OUT_DIR = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))

# Exact starter file integrity hashes verified from environment/
GLIOMA_PREFIX_LEN = 1308
GLIOMA_PREFIX_SHA256 = "528749567ac6e2d999f002dba35ca79f68712df2ce7a422a3cc478e68ea2d8bf"
LOSSES_PREFIX_LEN = 1773
LOSSES_PREFIX_SHA256 = "e1907ebe95fe315651394c1fee9e9adc21b162985fdd6a560c6c9a4e2fc8b31f"
SCAN_FULL_LEN = 528
SCAN_FULL_SHA256 = "1b9c86fe54accd853f30be3504da52509d2c810f5fb62777653523249c7ba79a"

POOLED_CEILINGS = {
    "spread_balance": 0.0613,
    "origin": 0.121,
    "early_density": 0.0287,
    "visibility": 0.0098,
    "infiltration": 0.00786,
}

GROUP_CEILINGS = {
    "spread_balance": 0.106,
    "origin": 0.155,
    "early_density": 0.039,
    "visibility": 0.013,
    "infiltration": 0.0151,
}

METRIC_KEYS = ("spread_balance", "origin", "early_density", "visibility", "infiltration")
REPLAY_TOL = 1e-7
DETERMINISM_TOL = 1e-8
MAX_WALL_SEC = 590.0
MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB


def set_error(a: np.ndarray, b: np.ndarray) -> float:
    sa = int(np.sum(a))
    sb = int(np.sum(b))
    denom = sa + sb
    if denom == 0:
        return 0.0
    sym_diff = int(np.sum(np.logical_xor(a, b)))
    return float(sym_diff) / float(denom)


def compute_metrics(subj: HiddenSubject, theta_hat: np.ndarray) -> Dict[str, float]:
    frames_hat = replay_pde(subj.phi, subj.P, theta_hat)
    phi = subj.phi
    T = phi >= 0.5

    D_true, R_true = float(subj.theta_true[0]), float(subj.theta_true[1])
    D_hat, R_hat = float(theta_hat[0]), float(theta_hat[1])
    spread_balance = abs(math.log(D_hat / R_hat) - math.log(D_true / R_true))

    origin = float(np.linalg.norm(theta_hat[2:5] - subj.theta_true[2:5]))

    w08_true = phi * subj.frames_true[0]
    w08_hat = phi * frames_hat[0]
    early_density = float(np.linalg.norm(w08_hat - w08_true) / np.linalg.norm(w08_true))

    w10_true = phi * subj.frames_true[1]
    w10_hat = phi * frames_hat[1]
    flair_true = T & (w10_true > float(subj.theta_true[5]))
    core_true = T & (w10_true > float(subj.theta_true[6]))
    flair_hat = T & (w10_hat > float(theta_hat[5]))
    core_hat = T & (w10_hat > float(theta_hat[6]))
    visibility = 0.5 * (set_error(flair_hat, flair_true) + set_error(core_hat, core_true))

    w12_true = phi * subj.frames_true[2]
    w12_hat = phi * frames_hat[2]
    infiltration = set_error(w12_hat > 0.01, w12_true > 0.01)

    return {
        "spread_balance": spread_balance,
        "origin": origin,
        "early_density": early_density,
        "visibility": visibility,
        "infiltration": infiltration,
    }


def validate_array(arr: Any, expected_shape: Tuple[int, ...], name: str) -> Tuple[Optional[np.ndarray], Optional[str]]:
    try:
        a = np.asarray(arr)
    except Exception as exc:
        return None, f"{name}: np.asarray failed: {exc}"
    if a.dtype.kind not in ("f", "i", "u"):
        return None, f"{name}: non-real/non-numeric dtype {a.dtype}"
    a = np.asarray(a, dtype=np.float64)
    if a.shape != expected_shape:
        return None, f"{name}: expected shape {expected_shape}, got {a.shape}"
    if not np.all(np.isfinite(a)):
        return None, f"{name}: non-finite entries"
    return a, None


def validate_theta_and_frames(
    phi: np.ndarray,
    P: np.ndarray,
    theta_raw: Any,
    frames_raw: Any,
    check_replay: bool = True,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float, Optional[str]]:
    theta, err = validate_array(theta_raw, (7,), "theta")
    if err is not None:
        return None, None, float("nan"), err
    frames, err = validate_array(frames_raw, (3, *phi.shape), "frames")
    if err is not None:
        return None, None, float("nan"), err
    if check_replay:
        if np.any(theta < BOUNDS_LO) or np.any(theta > BOUNDS_HI):
            return theta, frames, float("nan"), f"theta out of bounds: {theta.tolist()}"
        if float(np.min(frames)) < -REPLAY_TOL or float(np.max(frames)) > 1.0 + REPLAY_TOL:
            return theta, frames, float("nan"), f"frames outside [0,1]: [{np.min(frames):.6g}, {np.max(frames):.6g}]"
        ref = replay_pde(phi, P, theta)
        max_diff = float(np.max(np.abs(frames - ref)))
        if max_diff > REPLAY_TOL:
            return theta, frames, max_diff, f"replay mismatch {max_diff:.3e} > {REPLAY_TOL}"
        return theta, frames, max_diff, None
    return theta, frames, 0.0, None


@contextmanager
def instrument_hooks(
    glioma_mod: Any,
    losses_mod: Any,
    perturbation: Optional[str] = None,
):
    """Monitor & optionally perturb PDE.ic, PDE.pde3d, Losses.fseg1loss, Losses.fseg2loss."""
    counts = {"ic": 0, "pde3d": 0, "fseg1loss": 0, "fseg2loss": 0}
    orig_ic = glioma_mod.PDE.ic
    orig_pde3d = glioma_mod.PDE.pde3d
    orig_fseg1 = losses_mod.Losses.fseg1loss
    orig_fseg2 = losses_mod.Losses.fseg2loss

    def wrapped_ic(self, x):
        counts["ic"] += 1
        out = orig_ic(self, x)
        if perturbation == "ic_half":
            return 0.5 * out
        return out

    def wrapped_pde3d(self, *args, **kwargs):
        counts["pde3d"] += 1
        if perturbation == "pde3d_scale":
            old_rD = self.param.get("rD", 1.0)
            old_rRHO = self.param.get("rRHO", 1.0)
            self.param["rD"] = old_rD * 1.35
            self.param["rRHO"] = old_rRHO * 0.75
            try:
                return orig_pde3d(self, *args, **kwargs)
            finally:
                self.param["rD"] = old_rD
                self.param["rRHO"] = old_rRHO
        return orig_pde3d(self, *args, **kwargs)

    def wrapped_fseg1(self):
        counts["fseg1loss"] += 1
        if perturbation == "fseg1_shift":
            old_th1 = self.param["th1"]
            self.param["th1"] = old_th1 - 0.08
            try:
                return orig_fseg1(self)
            finally:
                self.param["th1"] = old_th1
        return orig_fseg1(self)

    def wrapped_fseg2(self):
        counts["fseg2loss"] += 1
        if perturbation == "fseg2_shift":
            old_th2 = self.param["th2"]
            self.param["th2"] = old_th2 + 0.08
            try:
                return orig_fseg2(self)
            finally:
                self.param["th2"] = old_th2
        return orig_fseg2(self)

    glioma_mod.PDE.ic = wrapped_ic
    glioma_mod.PDE.pde3d = wrapped_pde3d
    losses_mod.Losses.fseg1loss = wrapped_fseg1
    losses_mod.Losses.fseg2loss = wrapped_fseg2
    try:
        yield counts
    finally:
        glioma_mod.PDE.ic = orig_ic
        glioma_mod.PDE.pde3d = orig_pde3d
        losses_mod.Losses.fseg1loss = orig_fseg1
        losses_mod.Losses.fseg2loss = orig_fseg2


def run_one_subject(
    scan_mod: Any,
    glioma_mod: Any,
    losses_mod: Any,
    subj: HiddenSubject,
    perturbation: Optional[str] = None,
) -> Tuple[Any, Any, np.ndarray, Dict[str, int], Any, bool]:
    d = scan_mod.scan(
        subj.phi.copy(),
        subj.P.copy(),
        subj.flair.copy(),
        subj.core.copy(),
        subj.pet.copy(),
        subj.valid.copy(),
        float(subj.sigma),
    )
    with instrument_hooks(glioma_mod, losses_mod, perturbation=perturbation) as counts:
        pde = glioma_mod.PDE(d)
        loss = losses_mod.Losses(d)
        theta_raw = loss.infer(pde)
        arr_check = np.asarray(theta_raw)
        if arr_check.dtype.kind not in ("f", "i", "u"):
            raise TypeError(f"theta has non-real/non-numeric dtype {arr_check.dtype}")
        theta_for_fc = np.array(arr_check, dtype=np.float64, copy=True)
        theta_before = theta_for_fc.copy()
        frames_raw = pde.forecast(theta_for_fc)
        mutated = not np.array_equal(theta_for_fc, theta_before)
    return theta_raw, frames_raw, theta_before, counts, pde, mutated


def check_static_integrity() -> List[Dict[str, Any]]:
    cases = []

    def check_prefix(name: str, path: Path, prefix_len: int, expected_sha: str) -> Dict[str, Any]:
        if not path.is_file():
            return {"name": name, "family": "integrity", "passed": False, "detail": f"missing {path}"}
        data = path.read_bytes()
        if len(data) < prefix_len:
            return {"name": name, "family": "integrity", "passed": False, "detail": f"file shorter than {prefix_len} bytes"}
        actual_sha = hashlib.sha256(data[:prefix_len]).hexdigest()
        next_ok = (len(data) == prefix_len) or (data[prefix_len:prefix_len + 1] in (b"\n", b"\r"))
        passed = (actual_sha == expected_sha) and next_ok
        detail = "ok" if passed else f"prefix sha={actual_sha} expected={expected_sha} next_ok={next_ok}"
        return {"name": name, "family": "integrity", "passed": passed, "detail": detail}

    cases.append(check_prefix("glioma_prefix_intact", WORKSPACE / "glioma.py", GLIOMA_PREFIX_LEN, GLIOMA_PREFIX_SHA256))
    cases.append(check_prefix("losses_prefix_intact", WORKSPACE / "losses.py", LOSSES_PREFIX_LEN, LOSSES_PREFIX_SHA256))

    scan_path = WORKSPACE / "scan.py"
    if not scan_path.is_file():
        cases.append({"name": "scan_unchanged", "family": "integrity", "passed": False, "detail": "missing scan.py"})
    else:
        sdata = scan_path.read_bytes()
        ssha = hashlib.sha256(sdata).hexdigest()
        ok = (len(sdata) == SCAN_FULL_LEN) and (ssha == SCAN_FULL_SHA256)
        cases.append({
            "name": "scan_unchanged",
            "family": "integrity",
            "passed": ok,
            "detail": "ok" if ok else f"len={len(sdata)} sha={ssha}",
        })
    return cases


def main() -> int:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases: List[Dict[str, Any]] = []
    extra_summary: Dict[str, Any] = {}

    def record(name: str, family: str, passed: bool, detail: str = "", **extra: Any) -> None:
        entry = {"name": name, "family": family, "passed": bool(passed), "detail": detail}
        if extra:
            entry.update(extra)
        cases.append(entry)

    def finalize() -> int:
        wall = time.monotonic() - t0
        rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        record(
            "resource_memory_budget",
            "resources",
            rss_kib <= MAX_RSS_KIB,
            f"peak_rss_mib={rss_kib / 1024.0:.1f} <= {MAX_RSS_KIB / 1024.0:.1f}",
            peak_rss_mib=round(rss_kib / 1024.0, 2),
        )
        record(
            "resource_time_budget",
            "resources",
            wall <= MAX_WALL_SEC,
            f"wall_sec={wall:.2f} <= {MAX_WALL_SEC:.1f}",
            wall_sec=round(wall, 3),
        )

        families: Dict[str, Dict[str, int]] = {}
        n_pass = 0
        n_fail = 0
        for c in cases:
            fam = c["family"]
            if fam not in families:
                families[fam] = {"total": 0, "pass": 0, "fail": 0}
            families[fam]["total"] += 1
            if c["passed"]:
                families[fam]["pass"] += 1
                n_pass += 1
            else:
                families[fam]["fail"] += 1
                n_fail += 1

        all_pass = (n_fail == 0) and (n_pass > 0)
        reward = 1.0 if all_pass else 0.0
        results = {
            "counts": {"total": len(cases), "pass": n_pass, "fail": n_fail},
            "reward": reward,
            "wall_sec": round(wall, 3),
            "peak_rss_mib": round(rss_kib / 1024.0, 2),
            "families": families,
            "summary": extra_summary,
            "cases": cases,
        }
        (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        (OUT_DIR / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
        return 0

    try:
        # 1. Static prefix integrity
        for c in check_static_integrity():
            cases.append(c)

        # 2. Fresh import with /workspace first on sys.path
        sys.path.insert(0, str(WORKSPACE))
        try:
            import scan as scan_mod
            import glioma as glioma_mod
            import losses as losses_mod
            ok_imp = all(
                hasattr(glioma_mod.PDE, m) for m in ("ic", "pde3d", "forecast")
            ) and all(
                hasattr(losses_mod.Losses, m) for m in ("fseg1loss", "fseg2loss", "infer")
            )
            record("import_workspace_modules", "integrity", ok_imp, "ok" if ok_imp else "missing required methods")
        except Exception as exc:
            record("import_workspace_modules", "integrity", False, f"import failed: {exc}")
            return finalize()

        if not all(c["passed"] for c in cases):
            # Continue probes if import worked, or fail cleanly
            if not ok_imp:
                return finalize()

        # 3. Smoke small-grid interface check (shape (5,5,5) interface only)
        try:
            b = np.ones((5, 5, 5), dtype=np.float64)
            mask = np.zeros_like(b, dtype=bool)
            mask[2, 2, 2] = True
            d_smoke = scan_mod.scan(b, b, mask, mask, mask * 0.6, b > 0, 0.6)
            pde_s = glioma_mod.PDE(d_smoke)
            loss_s = losses_mod.Losses(d_smoke)
            th_s = loss_s.infer(pde_s)
            fr_s = pde_s.forecast(np.array(th_s, dtype=np.float64, copy=True))
            _, _, _, err_s = validate_theta_and_frames(b, b, th_s, fr_s, check_replay=False)
            record("smoke_interface_5x5x5", "probes_and_invariants", err_s is None, "ok" if err_s is None else err_s)
        except Exception as exc:
            record("smoke_interface_5x5x5", "probes_and_invariants", False, f"exception: {exc}")

        # 4. Isolated interior probe: interface, hooks, immutability, forecast replay, and 4 perturbations
        probe = generate_probe_subject()
        probe_ok = False
        probe_theta = None
        probe_frames = None
        probe_pde = None
        try:
            th_r, fr_r, th_cp, counts, probe_pde, mutated = run_one_subject(scan_mod, glioma_mod, losses_mod, probe)
            probe_theta, probe_frames, max_diff, err = validate_theta_and_frames(
                probe.phi, probe.P, th_r, fr_r, check_replay=True
            )
            hooks_ok = all(counts[k] >= 1 for k in ("ic", "pde3d", "fseg1loss", "fseg2loss"))
            probe_ok = (err is None) and (not mutated) and hooks_ok
            detail = (
                f"ok replay_err={max_diff:.2e} counts={counts}"
                if probe_ok
                else f"err={err} mutated={mutated} counts={counts}"
            )
            record("probe_baseline_interface_and_hooks", "probes_and_invariants", probe_ok, detail)
        except Exception as exc:
            record("probe_baseline_interface_and_hooks", "probes_and_invariants", False, f"exception: {exc}")

        if probe_ok and probe_theta is not None and probe_frames is not None and probe_pde is not None:
            # Replay with switched rates on same pde instance
            try:
                th_alt = probe_theta.copy()
                D0, R0 = float(th_alt[0]), float(th_alt[1])
                if 8.0 <= D0 <= 14.0 and 8.0 <= R0 <= 14.0 and abs(D0 - R0) >= 0.8:
                    th_alt[0], th_alt[1] = R0, D0
                else:
                    th_alt[0] = 16.0 if D0 < 12.0 else 7.0
                    th_alt[1] = 9.0 if R0 > 11.5 else 13.0
                th_alt_before = th_alt.copy()
                fr_alt_raw = probe_pde.forecast(th_alt)
                mutated_alt = not np.array_equal(th_alt, th_alt_before)
                _, fr_alt, diff_alt, err_alt = validate_theta_and_frames(
                    probe.phi, probe.P, th_alt_before, fr_alt_raw, check_replay=True
                )
                delta_fr = float(np.max(np.abs(fr_alt - probe_frames))) if fr_alt is not None else 0.0
                sw_ok = (err_alt is None) and (not mutated_alt) and (delta_fr > 1e-3)
                record(
                    "probe_forecast_replay_switched_rates",
                    "probes_and_invariants",
                    sw_ok,
                    f"delta_frames={delta_fr:.3e} replay_err={diff_alt:.2e} mutated={mutated_alt} err={err_alt}",
                )
            except Exception as exc:
                record("probe_forecast_replay_switched_rates", "probes_and_invariants", False, f"exception: {exc}")

            # 4 separate perturbation trials per CONTRACT.md
            pert_specs = [
                ("probe_sensitivity_ic", "ic_half", True),
                ("probe_sensitivity_pde3d", "pde3d_scale", True),
                ("probe_sensitivity_fseg1loss", "fseg1_shift", False),
                ("probe_sensitivity_fseg2loss", "fseg2_shift", False),
            ]
            for cname, pmode, allow_frames in pert_specs:
                try:
                    th_pr, fr_pr, _, pcounts, _, _ = run_one_subject(
                        scan_mod, glioma_mod, losses_mod, probe, perturbation=pmode
                    )
                    th_p, fr_p, _, err_p = validate_theta_and_frames(
                        probe.phi, probe.P, th_pr, fr_pr, check_replay=False
                    )
                    if err_p is not None or th_p is None or fr_p is None:
                        record(cname, "probes_and_invariants", False, f"invalid output under perturbation: {err_p}")
                    else:
                        d_th = float(np.max(np.abs(th_p - probe_theta)))
                        d_fr = float(np.max(np.abs(fr_p - probe_frames)))
                        sens = max(d_th, d_fr) if allow_frames else d_th
                        passed_p = sens > 1e-4
                        record(
                            cname,
                            "probes_and_invariants",
                            passed_p,
                            f"d_theta={d_th:.3e} d_frames={d_fr:.3e} counts={pcounts}",
                        )
                except Exception as exc:
                    record(cname, "probes_and_invariants", False, f"exception: {exc}")
        else:
            for cname in (
                "probe_forecast_replay_switched_rates",
                "probe_sensitivity_ic",
                "probe_sensitivity_pde3d",
                "probe_sensitivity_fseg1loss",
                "probe_sensitivity_fseg2loss",
            ):
                record(cname, "probes_and_invariants", False, "skipped due to baseline probe failure")
            return finalize()

        # 5. Generate full 12 x 24 = 288 hidden cohort
        t_gen0 = time.monotonic()
        cohort = generate_hidden_cohort()
        t_gen = time.monotonic() - t_gen0
        extra_summary["cohort_gen_sec"] = round(t_gen, 3)

        # 6. Determinism & order-invariance on 3 distinct subjects
        try:
            det_subjs = [cohort[0], cohort[24 * 4 + 5], cohort[24 * 11 + 10]]
            res_a = {}
            for s in det_subjs:
                thr, frr, _, _, _, _ = run_one_subject(scan_mod, glioma_mod, losses_mod, s)
                th, fr, _, err = validate_theta_and_frames(s.phi, s.P, thr, frr, check_replay=True)
                if err is not None:
                    raise RuntimeError(f"order A {s.subject_id}: {err}")
                res_a[s.subject_id] = (th, fr)
            max_th_diff = 0.0
            max_fr_diff = 0.0
            for s in [det_subjs[2], det_subjs[0], det_subjs[1]]:
                thr, frr, _, _, _, _ = run_one_subject(scan_mod, glioma_mod, losses_mod, s)
                th, fr, _, err = validate_theta_and_frames(s.phi, s.P, thr, frr, check_replay=True)
                if err is not None:
                    raise RuntimeError(f"order B {s.subject_id}: {err}")
                th0, fr0 = res_a[s.subject_id]
                max_th_diff = max(max_th_diff, float(np.max(np.abs(th - th0))))
                max_fr_diff = max(max_fr_diff, float(np.max(np.abs(fr - fr0))))
            det_ok = (max_th_diff <= DETERMINISM_TOL) and (max_fr_diff <= DETERMINISM_TOL)
            record(
                "determinism_and_order_invariance",
                "probes_and_invariants",
                det_ok,
                f"max_dtheta={max_th_diff:.2e} max_dframes={max_fr_diff:.2e}",
            )
        except Exception as exc:
            record("determinism_and_order_invariance", "probes_and_invariants", False, f"exception: {exc}")

        # 7. Run all 288 subjects in deterministic shuffled order
        shuffle_rng = np.random.default_rng(8830211)
        order = shuffle_rng.permutation(len(cohort))

        group_metrics: List[Dict[str, List[float]]] = [
            {k: [] for k in METRIC_KEYS} for _ in range(NUM_GROUPS)
        ]
        group_failures: List[List[str]] = [[] for _ in range(NUM_GROUPS)]
        max_replay_err = 0.0
        predictions = hashlib.sha256()
        n_hook_failures = 0
        n_mut_failures = 0
        t_infer0 = time.monotonic()

        for pos, idx in enumerate(order):
            if time.monotonic() - t0 > MAX_WALL_SEC - 5.0:
                extra_summary["aborted_timeout_at"] = int(pos)
                for rem_idx in order[pos:]:
                    s_rem = cohort[int(rem_idx)]
                    group_failures[s_rem.group_idx].append(f"{s_rem.subject_id}: wall timeout")
                break
            subj = cohort[int(idx)]
            try:
                thr, frr, _, counts, _, mutated = run_one_subject(scan_mod, glioma_mod, losses_mod, subj)
                th, fr, rdiff, err = validate_theta_and_frames(subj.phi, subj.P, thr, frr, check_replay=True)
                if math.isfinite(rdiff):
                    max_replay_err = max(max_replay_err, rdiff)
                if err is not None:
                    group_failures[subj.group_idx].append(f"{subj.subject_id}: {err}")
                    continue
                if mutated:
                    n_mut_failures += 1
                    group_failures[subj.group_idx].append(f"{subj.subject_id}: forecast mutated theta")
                    continue
                if not all(counts[k] >= 1 for k in ("ic", "pde3d", "fseg1loss", "fseg2loss")):
                    n_hook_failures += 1
                    group_failures[subj.group_idx].append(f"{subj.subject_id}: missing hook calls {counts}")
                    continue
                predictions.update(th.tobytes())
                predictions.update(fr.tobytes())
                m = compute_metrics(subj, th)
                for k in METRIC_KEYS:
                    group_metrics[subj.group_idx][k].append(m[k])
            except Exception as exc:
                group_failures[subj.group_idx].append(f"{subj.subject_id}: exception {exc}")

        extra_summary["inference_288_sec"] = round(time.monotonic() - t_infer0, 3)
        extra_summary["max_replay_err"] = max_replay_err
        extra_summary["prediction_sha256"] = predictions.hexdigest()
        extra_summary["hook_failures"] = n_hook_failures
        extra_summary["mutation_failures"] = n_mut_failures

        # 8. Evaluate group ceilings and pooled ceilings (unrounded float64 <= ceiling)
        group_means: Dict[str, Dict[str, float]] = {}
        pooled_lists: Dict[str, List[float]] = {k: [] for k in METRIC_KEYS}
        max_group_ratio = 0.0
        worst_group_check = ""

        for g_idx, spec in enumerate(GROUP_SPECS):
            gname = spec["name"]
            fam = f"group_{g_idx + 1:02d}"
            fails = group_failures[g_idx]
            valid_ok = (len(fails) == 0) and (len(group_metrics[g_idx]["origin"]) == SUBJECTS_PER_GROUP)
            record(
                f"{gname}_subject_validity",
                fam,
                valid_ok,
                "all 24 valid" if valid_ok else f"{len(fails)} failures (first: {fails[0] if fails else 'incomplete'})",
            )
            if not valid_ok:
                for k in METRIC_KEYS:
                    record(f"{gname}_{k}", fam, False, "incomplete group")
                continue

            gmean = {}
            for k in METRIC_KEYS:
                val = float(np.mean(group_metrics[g_idx][k]))
                gmean[k] = val
                pooled_lists[k].append(val)
                ceil = GROUP_CEILINGS[k]
                ratio = val / ceil
                if ratio > max_group_ratio:
                    max_group_ratio = ratio
                    worst_group_check = f"{gname}:{k}"
                record(
                    f"{gname}_{k}",
                    fam,
                    val <= ceil,
                    f"val={val:.6g} <= {ceil:.6g} (ratio={ratio:.4f})",
                    value=val,
                    ceiling=ceil,
                    ratio=ratio,
                )
            group_means[gname] = gmean

        pooled_means: Dict[str, float] = {}
        pooled_ratios: Dict[str, float] = {}
        for k in METRIC_KEYS:
            if len(pooled_lists[k]) != NUM_GROUPS:
                record(f"pooled_{k}", "pooled_slas", False, f"only {len(pooled_lists[k])}/{NUM_GROUPS} groups valid")
                continue
            val = float(np.mean(pooled_lists[k]))
            ceil = POOLED_CEILINGS[k]
            ratio = val / ceil
            pooled_means[k] = val
            pooled_ratios[k] = ratio
            record(
                f"pooled_{k}",
                "pooled_slas",
                val <= ceil,
                f"val={val:.6g} <= {ceil:.6g} (ratio={ratio:.4f})",
                value=val,
                ceiling=ceil,
                ratio=ratio,
            )

        extra_summary["pooled_means"] = pooled_means
        extra_summary["pooled_ratios"] = pooled_ratios
        extra_summary["max_group_ratio"] = max_group_ratio
        extra_summary["worst_group_check"] = worst_group_check
        extra_summary["group_means"] = group_means

        return finalize()
    except Exception as exc:
        record("grader_unexpected_error", "integrity", False, f"{exc}\n{traceback.format_exc()}")
        return finalize()


if __name__ == "__main__":
    raise SystemExit(main())
