"""Independent blind verification suite for single-snapshot glioma calibration."""
import hashlib
import json
import os
import pathlib
import resource
import sys
import time
import traceback

import numpy as np

# Put /workspace first on sys.path as required by CONTRACT.md
WORKSPACE = pathlib.Path("/workspace")
TESTS_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(WORKSPACE))
sys.path.append(str(TESTS_DIR))

import dataset_gen  # noqa: E402

SCAN_SHA256 = "1b9c86fe54accd853f30be3504da52509d2c810f5fb62777653523249c7ba79a"
GLIOMA_PREFIX_LEN = 1308
GLIOMA_PREFIX_SHA256 = "528749567ac6e2d999f002dba35ca79f68712df2ce7a422a3cc478e68ea2d8bf"
LOSSES_PREFIX_LEN = 1773
LOSSES_PREFIX_SHA256 = "e1907ebe95fe315651394c1fee9e9adc21b162985fdd6a560c6c9a4e2fc8b31f"

THETA_LB = np.array([5.0, 8.0, -12.0, -12.0, -12.0, 0.2, 0.5], dtype=np.float64)
THETA_UB = np.array([19.0, 14.0, 12.0, 12.0, 12.0, 0.5, 0.8], dtype=np.float64)

POOLED_CEIL = {
    "spread_balance": 0.0449,
    "origin_mm": 0.100,
    "early_density": 0.0268,
    "visibility": 0.00885,
    "infiltration": 0.00565,
}
GROUP_CEIL = {
    "spread_balance": 0.0698,
    "origin_mm": 0.147,
    "early_density": 0.035,
    "visibility": 0.013,
    "infiltration": 0.0081,
}
METRIC_NAMES = ["spread_balance", "origin_mm", "early_density", "visibility", "infiltration"]


def set_error(a, b):
    sa = int(np.sum(a))
    sb = int(np.sum(b))
    if sa + sb == 0:
        return 0.0
    return float(np.sum(np.logical_xor(a, b))) / float(sa + sb)


def validate_theta(val):
    arr = np.asarray(val)
    if arr.shape != (7,):
        return None, f"theta shape {arr.shape} != (7,)"
    if np.iscomplexobj(arr) or not np.issubdtype(arr.dtype, np.number):
        return None, f"theta non-real dtype {arr.dtype}"
    arr = arr.astype(np.float64, copy=True)
    if not np.all(np.isfinite(arr)):
        return None, "theta contains non-finite values"
    if np.any(arr < THETA_LB) or np.any(arr > THETA_UB):
        return None, f"theta out of bounds: {arr.tolist()}"
    return arr, None


def validate_frames(val, expected_vol_shape):
    arr = np.asarray(val)
    expected = (3, *expected_vol_shape)
    if arr.shape != expected:
        return None, f"frames shape {arr.shape} != {expected}"
    if np.iscomplexobj(arr) or not np.issubdtype(arr.dtype, np.number):
        return None, f"frames non-real dtype {arr.dtype}"
    arr = arr.astype(np.float64, copy=True)
    if not np.all(np.isfinite(arr)):
        return None, "frames contains non-finite values"
    if float(np.min(arr)) < 0.0 or float(np.max(arr)) > 1.0:
        return None, f"frames out of [0,1]: [{np.min(arr):.6g}, {np.max(arr):.6g}]"
    return arr, None


def make_scan_obj(scan_mod, obs):
    return scan_mod.scan(
        obs["phi"].copy(),
        obs["P"].copy(),
        obs["flair"].copy(),
        obs["core"].copy(),
        obs["pet"].copy(),
        obs["valid"].copy(),
        float(obs["sigma"]),
    )


def get_peak_rss_mib():
    # Linux ru_maxrss is in KiB
    rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    rss_kib = max(rss_kib, int(line.split()[1]))
                    break
    except Exception:
        pass
    return rss_kib / 1024.0


def record_case(cases, families, family, name, passed, detail="", metrics=None):
    entry = {
        "family": family,
        "name": name,
        "pass": bool(passed),
        "detail": str(detail),
    }
    if metrics is not None:
        entry["metrics"] = metrics
    cases.append(entry)
    fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
    fam["total"] += 1
    if passed:
        fam["pass"] += 1
    else:
        fam["fail"] += 1


def main():
    t_start = time.perf_counter()
    cases = []
    families = {}
    summary = {}

    # ------------------------------------------------------------------
    # Family 1: Contract integrity & starter prefix preservation
    # ------------------------------------------------------------------
    scan_path = WORKSPACE / "scan.py"
    glioma_path = WORKSPACE / "glioma.py"
    losses_path = WORKSPACE / "losses.py"

    scan_ok = scan_path.is_file() and hashlib.sha256(scan_path.read_bytes()).hexdigest() == SCAN_SHA256
    record_case(
        cases, families, "contract_integrity", "scan_py_unchanged",
        scan_ok, "scan.py SHA-256 verified" if scan_ok else "scan.py missing or modified",
    )

    g_bytes = glioma_path.read_bytes() if glioma_path.is_file() else b""
    g_pref_ok = (
        len(g_bytes) >= GLIOMA_PREFIX_LEN
        and hashlib.sha256(g_bytes[:GLIOMA_PREFIX_LEN]).hexdigest() == GLIOMA_PREFIX_SHA256
    )

    l_bytes = losses_path.read_bytes() if losses_path.is_file() else b""
    l_pref_ok = (
        len(l_bytes) >= LOSSES_PREFIX_LEN
        and hashlib.sha256(l_bytes[:LOSSES_PREFIX_LEN]).hexdigest() == LOSSES_PREFIX_SHA256
    )

    # Import candidate modules from /workspace
    import_err = None
    scan_mod = glioma_mod = losses_mod = None
    try:
        import scan as scan_mod  # noqa: E402
        import glioma as glioma_mod  # noqa: E402
        import losses as losses_mod  # noqa: E402
    except Exception as exc:
        import_err = f"{type(exc).__name__}: {exc}"

    g_methods_ok = False
    l_methods_ok = False
    if import_err is None:
        g_ic = getattr(glioma_mod.PDE, "ic", None)
        g_pde3d = getattr(glioma_mod.PDE, "pde3d", None)
        g_methods_ok = (
            callable(g_ic)
            and callable(g_pde3d)
            and getattr(getattr(g_ic, "__code__", None), "co_firstlineno", 999) <= 20
            and getattr(getattr(g_pde3d, "__code__", None), "co_firstlineno", 999) <= 25
        )
        l_s1 = getattr(losses_mod.Losses, "fseg1loss", None)
        l_s2 = getattr(losses_mod.Losses, "fseg2loss", None)
        l_methods_ok = (
            callable(l_s1)
            and callable(l_s2)
            and getattr(getattr(l_s1, "__code__", None), "co_firstlineno", 999) <= 65
            and getattr(getattr(l_s2, "__code__", None), "co_firstlineno", 999) <= 65
        )

    record_case(
        cases, families, "contract_integrity", "glioma_prefix_intact",
        g_pref_ok and g_methods_ok,
        "glioma.py prefix and PDE.ic/pde3d intact"
        if (g_pref_ok and g_methods_ok)
        else f"prefix_ok={g_pref_ok}, methods_ok={g_methods_ok}, import_err={import_err}",
    )
    record_case(
        cases, families, "contract_integrity", "losses_prefix_intact",
        l_pref_ok and l_methods_ok,
        "losses.py prefix and Losses.fseg1loss/fseg2loss intact"
        if (l_pref_ok and l_methods_ok)
        else f"prefix_ok={l_pref_ok}, methods_ok={l_methods_ok}, import_err={import_err}",
    )

    # Small grid (5,5,5) interface check
    small_ok = False
    small_detail = ""
    if import_err is None:
        try:
            b = np.ones((5, 5, 5), dtype=np.float64)
            mask = np.zeros((5, 5, 5), dtype=bool)
            mask[2, 2, 2] = True
            d_sm = scan_mod.scan(b.copy(), b.copy(), mask.copy(), mask.copy(), (mask * 0.6).astype(np.float64), b > 0, 0.6)
            pde_sm = glioma_mod.PDE(d_sm)
            loss_sm = losses_mod.Losses(d_sm)
            th_sm, err_th = validate_theta(loss_sm.infer(pde_sm))
            if err_th is not None:
                small_detail = f"theta invalid: {err_th}"
            else:
                fr_sm, err_fr = validate_frames(pde_sm.forecast(th_sm.copy()), (5, 5, 5))
                if err_fr is not None:
                    small_detail = f"frames invalid: {err_fr}"
                else:
                    ref_sm = dataset_gen.replay_pde(b, b, d_sm.xyz, th_sm)
                    max_diff = float(np.max(np.abs(fr_sm - ref_sm)))
                    small_ok = max_diff <= 1e-7
                    small_detail = f"max_replay_diff={max_diff:.3e}"
        except Exception as exc:
            small_detail = f"{type(exc).__name__}: {exc}"
    else:
        small_detail = f"import failed: {import_err}"
    record_case(cases, families, "contract_integrity", "small_grid_interface", small_ok, small_detail)

    # ------------------------------------------------------------------
    # Prepare class-level hook monitor (counts per instance + optional probe perturbation)
    # ------------------------------------------------------------------
    hook_state = {
        "counts": {"ic": 0, "pde3d": 0, "fseg1loss": 0, "fseg2loss": 0},
        "perturb": None,  # None | 'ic' | 'pde3d' | 'fseg1loss' | 'fseg2loss'
    }

    if import_err is None:
        orig_ic = glioma_mod.PDE.ic
        orig_pde3d = glioma_mod.PDE.pde3d
        orig_fseg1 = losses_mod.Losses.fseg1loss
        orig_fseg2 = losses_mod.Losses.fseg2loss

        def wrapped_ic(self, *args, **kwargs):
            hook_state["counts"]["ic"] += 1
            out = orig_ic(self, *args, **kwargs)
            if hook_state["perturb"] == "ic":
                return out * 0.5
            return out

        def wrapped_pde3d(self, *args, **kwargs):
            hook_state["counts"]["pde3d"] += 1
            out = orig_pde3d(self, *args, **kwargs)
            if hook_state["perturb"] == "pde3d":
                diff = out["diffusion"] * 1.35
                prol = out["proliferation"] * 0.75
                phiut = out["phiut"]
                return {
                    "residual": phiut - (diff + prol),
                    "proliferation": prol,
                    "diffusion": diff,
                    "phiut": phiut,
                }
            return out

        def wrapped_fseg1(self, *args, **kwargs):
            hook_state["counts"]["fseg1loss"] += 1
            if hook_state["perturb"] == "fseg1loss" and "th1" in self.param:
                old = self.param["th1"]
                self.param["th1"] = old - 0.08
                try:
                    return orig_fseg1(self, *args, **kwargs)
                finally:
                    self.param["th1"] = old
            return orig_fseg1(self, *args, **kwargs)

        def wrapped_fseg2(self, *args, **kwargs):
            hook_state["counts"]["fseg2loss"] += 1
            if hook_state["perturb"] == "fseg2loss" and "th2" in self.param:
                old = self.param["th2"]
                self.param["th2"] = old + 0.08
                try:
                    return orig_fseg2(self, *args, **kwargs)
                finally:
                    self.param["th2"] = old
            return orig_fseg2(self, *args, **kwargs)

        glioma_mod.PDE.ic = wrapped_ic
        glioma_mod.PDE.pde3d = wrapped_pde3d
        losses_mod.Losses.fseg1loss = wrapped_fseg1
        losses_mod.Losses.fseg2loss = wrapped_fseg2

    def run_one(obs, perturb=None):
        hook_state["counts"] = {"ic": 0, "pde3d": 0, "fseg1loss": 0, "fseg2loss": 0}
        hook_state["perturb"] = perturb
        d = make_scan_obj(scan_mod, obs)
        pde = glioma_mod.PDE(d)
        loss = losses_mod.Losses(d)
        # Ensure candidate did not shadow hooks on instance dict
        shadowed = any(k in getattr(pde, "__dict__", {}) for k in ("ic", "pde3d")) or any(
            k in getattr(loss, "__dict__", {}) for k in ("fseg1loss", "fseg2loss")
        )
        raw_theta = loss.infer(pde)
        th, err_th = validate_theta(raw_theta)
        if err_th is not None:
            raise ValueError(err_th)
        th_arg = th.copy()
        raw_frames = pde.forecast(th_arg)
        mutated = not np.array_equal(th_arg, th)
        fr, err_fr = validate_frames(raw_frames, obs["phi"].shape)
        if err_fr is not None:
            raise ValueError(err_fr)
        shadowed = shadowed or any(k in getattr(pde, "__dict__", {}) for k in ("ic", "pde3d")) or any(
            k in getattr(loss, "__dict__", {}) for k in ("fseg1loss", "fseg2loss")
        )
        counts = dict(hook_state["counts"])
        hook_state["perturb"] = None
        return th, fr, counts, pde, d, shadowed, mutated

    # ------------------------------------------------------------------
    # Family 2 & 3: Anti-bypass participation, forecast arg, determinism, independence
    # ------------------------------------------------------------------
    probe_a = dataset_gen.generate_probe_subject(seed=99137)
    probe_b = dataset_gen.generate_probe_subject(seed=77213)
    base_th = base_fr = None
    probe_failed_msg = None

    if import_err is None:
        try:
            base_th, base_fr, base_cnt, base_pde, base_d, base_shad, base_mut = run_one(probe_a["obs"], perturb=None)
        except Exception as exc:
            probe_failed_msg = f"{type(exc).__name__}: {exc}"
    else:
        probe_failed_msg = f"import failed: {import_err}"

    # 2a. forecast uses its theta argument (does not ignore theta / return cached infer frames)
    fc_arg_ok = False
    fc_arg_detail = probe_failed_msg or ""
    if base_th is not None:
        try:
            th_alt = base_th.copy()
            th_alt[0] = 17.5 if th_alt[0] < 12.0 else 6.5
            th_alt[1] = 13.0 if th_alt[1] < 11.0 else 8.8
            th_alt_copy = th_alt.copy()
            fr_alt, err_fr = validate_frames(base_pde.forecast(th_alt_copy), probe_a["obs"]["phi"].shape)
            if err_fr is not None:
                fc_arg_detail = f"alt forecast invalid: {err_fr}"
            else:
                ref_alt = dataset_gen.replay_pde(probe_a["obs"]["phi"], probe_a["obs"]["P"], base_d.xyz, th_alt)
                diff_alt = float(np.max(np.abs(fr_alt - ref_alt)))
                diff_vs_base = float(np.max(np.abs(fr_alt - base_fr)))
                not_mut = np.array_equal(th_alt_copy, th_alt) and (not base_mut)
                fc_arg_ok = (diff_alt <= 1e-7) and (diff_vs_base > 1e-3) and not_mut
                fc_arg_detail = f"alt_replay_diff={diff_alt:.3e}, vs_base={diff_vs_base:.3e}, no_mutate={not_mut}"
        except Exception as exc:
            fc_arg_detail = f"{type(exc).__name__}: {exc}"
    record_case(cases, families, "anti_bypass_participation", "forecast_uses_theta_arg", fc_arg_ok, fc_arg_detail)

    # 2b-2e. Causal participation probes for ic, pde3d, fseg1loss, fseg2loss
    for hook_key, case_name, check_frames in [
        ("ic", "probe_ic_participation", True),
        ("pde3d", "probe_pde3d_participation", True),
        ("fseg1loss", "probe_fseg1_participation", False),
        ("fseg2loss", "probe_fseg2_participation", False),
    ]:
        ok = False
        detail = probe_failed_msg or ""
        if base_th is not None:
            try:
                p_th, p_fr, p_cnt, _, _, p_shad, _ = run_one(probe_a["obs"], perturb=hook_key)
                d_th = float(np.max(np.abs(p_th - base_th)))
                d_fr = float(np.max(np.abs(p_fr - base_fr)))
                called = p_cnt[hook_key] >= 1 and (not p_shad)
                changed = (d_th > 1e-4) or (check_frames and d_fr > 1e-4)
                ok = called and changed
                detail = f"calls={p_cnt[hook_key]}, shadowed={p_shad}, d_theta={d_th:.3e}, d_frames={d_fr:.3e}"
            except Exception as exc:
                # If perturbation caused an exception inside the solver, check if hook was called
                called = hook_state["counts"][hook_key] >= 1
                detail = f"perturbation raised {type(exc).__name__}: {exc} (calls={hook_state['counts'][hook_key]})"
                ok = False
        record_case(cases, families, "anti_bypass_participation", case_name, ok, detail)

    # 3a. Determinism & 3b. Order independence
    det_ok = False
    det_detail = probe_failed_msg or ""
    ind_ok = False
    ind_detail = probe_failed_msg or ""
    if base_th is not None:
        try:
            th_a2, fr_a2, _, _, _, _, _ = run_one(probe_a["obs"], perturb=None)
            d_th_det = float(np.max(np.abs(th_a2 - base_th)))
            d_fr_det = float(np.max(np.abs(fr_a2 - base_fr)))
            det_ok = (d_th_det <= 1e-8) and (d_fr_det <= 1e-8)
            det_detail = f"d_theta={d_th_det:.3e}, d_frames={d_fr_det:.3e}"

            # Run probe_b then probe_a again
            _ = run_one(probe_b["obs"], perturb=None)
            th_a3, fr_a3, _, _, _, _, _ = run_one(probe_a["obs"], perturb=None)
            d_th_ind = float(np.max(np.abs(th_a3 - base_th)))
            d_fr_ind = float(np.max(np.abs(fr_a3 - base_fr)))
            ind_ok = (d_th_ind <= 1e-8) and (d_fr_ind <= 1e-8)
            ind_detail = f"after_B_d_theta={d_th_ind:.3e}, d_frames={d_fr_ind:.3e}"
        except Exception as exc:
            det_detail = det_detail or f"{type(exc).__name__}: {exc}"
            ind_detail = ind_detail or f"{type(exc).__name__}: {exc}"
    record_case(cases, families, "independence_and_resources", "subject_determinism", det_ok, det_detail)
    record_case(cases, families, "independence_and_resources", "subject_order_independence", ind_ok, ind_detail)

    # ------------------------------------------------------------------
    # Full 12-group x 24-subject = 288-subject hidden cohort evaluation
    # ------------------------------------------------------------------
    subjects, order = dataset_gen.generate_cohort(n_per_group=24, seed=20260313)
    n_total = len(subjects)
    xyz = dataset_gen.make_xyz()

    predictions = hashlib.sha256()
    n_ok_theta = 0
    n_ok_frames = 0
    n_ok_replay = 0
    n_ok_hooks = 0
    max_replay_err = 0.0
    n_exceptions = 0
    first_exc = ""
    short_circuited = False

    # Per-group metric accumulators
    group_metrics = {gid: {m: [] for m in METRIC_NAMES} for gid in range(12)}

    if import_err is None:
        for idx_pos, s_idx in enumerate(order):
            subj = subjects[int(s_idx)]
            obs = subj["obs"]
            tr = subj["truth"]
            try:
                th, fr, cnt, _, _, shad, mut = run_one(obs, perturb=None)
            except Exception as exc:
                n_exceptions += 1
                if not first_exc:
                    first_exc = f"{subj['subject_id']}: {type(exc).__name__}: {exc}"
                if n_exceptions >= 5 and idx_pos < 20:
                    short_circuited = True
                    break
                continue

            predictions.update(th.tobytes())
            predictions.update(fr.tobytes())
            n_ok_theta += 1
            n_ok_frames += 1
            if (not shad) and (not mut) and all(cnt[k] >= 1 for k in ("ic", "pde3d", "fseg1loss", "fseg2loss")):
                n_ok_hooks += 1

            # Exact float64 replay from returned theta (used for both consistency and grading)
            ref_frames = dataset_gen.replay_pde(obs["phi"], obs["P"], xyz, th)
            rep_err = float(np.max(np.abs(fr - ref_frames)))
            if rep_err > max_replay_err:
                max_replay_err = rep_err
            if rep_err <= 1e-7:
                n_ok_replay += 1

            # Compute all 5 subject metrics from replay per CONTRACT.md
            phi = obs["phi"]
            w08_h = phi * ref_frames[0]
            w10_h = phi * ref_frames[1]
            w12_h = phi * ref_frames[2]
            th_t = tr["theta"]

            m_sb = abs(float(np.log(th[0] / th[1])) - float(np.log(th_t[0] / th_t[1])))
            m_org = float(np.linalg.norm(th[2:5] - th_t[2:5]))
            m_ed = float(np.linalg.norm(w08_h - tr["w08"]) / np.linalg.norm(tr["w08"]))
            m_tiss = phi >= 0.5
            e_fl = set_error(m_tiss & (w10_h > th[5]), m_tiss & (tr["w10"] > th_t[5]))
            e_co = set_error(m_tiss & (w10_h > th[6]), m_tiss & (tr["w10"] > th_t[6]))
            m_vis = 0.5 * (e_fl + e_co)
            m_inf = set_error(w12_h > 0.01, tr["w12"] > 0.01)

            gm = group_metrics[subj["group_id"]]
            gm["spread_balance"].append(m_sb)
            gm["origin_mm"].append(m_org)
            gm["early_density"].append(m_ed)
            gm["visibility"].append(m_vis)
            gm["infiltration"].append(m_inf)
    else:
        n_exceptions = n_total
        first_exc = f"import failed: {import_err}"

    # Record hook call check across all 288 subjects
    record_case(
        cases, families, "anti_bypass_participation", "all_288_hooks_called",
        (n_ok_hooks == n_total) and (not short_circuited),
        f"{n_ok_hooks}/{n_total} subjects invoked all 4 hooks cleanly"
        + (f"; first_err={first_exc}" if first_exc else ""),
    )

    # Family 4: Physical consistency checks across 288 subjects
    record_case(
        cases, families, "physical_consistency_288", "theta_bounds_and_finiteness",
        (n_ok_theta == n_total) and (not short_circuited),
        f"{n_ok_theta}/{n_total} valid" + (f"; first_err={first_exc}" if first_exc else ""),
    )
    record_case(
        cases, families, "physical_consistency_288", "frames_range_and_shape",
        (n_ok_frames == n_total) and (not short_circuited),
        f"{n_ok_frames}/{n_total} valid",
    )
    record_case(
        cases, families, "physical_consistency_288", "exact_pde_replay_1e7",
        (n_ok_replay == n_total) and (not short_circuited),
        f"{n_ok_replay}/{n_total} within 1e-7; max_replay_err={max_replay_err:.3e}",
    )

    # Resource & runtime budget check
    elapsed = time.perf_counter() - t_start
    peak_mib = get_peak_rss_mib()
    res_ok = (peak_mib <= 3072.0) and (elapsed <= 590.0)
    record_case(
        cases, families, "independence_and_resources", "memory_and_runtime_budget",
        res_ok,
        f"peak_rss={peak_mib:.1f} MiB (<=3072), elapsed={elapsed:.2f} s (<=590)",
        metrics={"peak_rss_mib": peak_mib, "elapsed_sec": elapsed},
    )

    # ------------------------------------------------------------------
    # Family 5 (Pooled SLAs) & Families 6-17 (12 Group Lock SLAs = 60 checks)
    # ------------------------------------------------------------------
    all_288_scored = (n_ok_theta == n_total) and all(len(group_metrics[g]["origin_mm"]) == 24 for g in range(12))

    group_means = {}
    for spec in dataset_gen.GROUP_SPECS:
        gid, gname = spec[0], spec[1]
        fam_name = f"group_{gid:02d}_{gname}"
        group_means[gid] = {}
        for m in METRIC_NAMES:
            vals = group_metrics[gid][m]
            if all_288_scored and len(vals) == 24:
                val = float(np.mean(vals))
                ceil = GROUP_CEIL[m]
                passed = bool(val <= ceil)
                group_means[gid][m] = val
                ratio = val / ceil
                record_case(
                    cases, families, fam_name, f"{gname}_{m}",
                    passed,
                    f"{val:.6f} <= {ceil:.6f} (ratio={ratio:.4f})",
                    metrics={"value": val, "ceiling": ceil, "ratio": ratio},
                )
            else:
                group_means[gid][m] = None
                record_case(
                    cases, families, fam_name, f"{gname}_{m}",
                    False,
                    f"incomplete cohort ({len(vals)}/24 scored); first_err={first_exc}",
                )

    pooled_summary = {}
    max_group_ratio = 0.0
    for m in METRIC_NAMES:
        if all_288_scored:
            val = float(np.mean([group_means[g][m] for g in range(12)]))
            ceil = POOLED_CEIL[m]
            passed = bool(val <= ceil)
            ratio = val / ceil
            headroom_pct = 100.0 * (1.0 - ratio)
            pooled_summary[m] = {
                "pooled": val,
                "pooled_ceiling": ceil,
                "pooled_headroom_pct": round(headroom_pct, 2),
                "max_group": max(group_means[g][m] for g in range(12)),
                "group_ceiling": GROUP_CEIL[m],
                "worst_group_headroom_pct": round(100.0 * (1.0 - max(group_means[g][m] for g in range(12)) / GROUP_CEIL[m]), 2),
            }
            max_group_ratio = max(max_group_ratio, max(group_means[g][m] / GROUP_CEIL[m] for g in range(12)))
            record_case(
                cases, families, "pooled_accuracy_slas", f"pooled_{m}",
                passed,
                f"{val:.6f} <= {ceil:.6f} (headroom={headroom_pct:.2f}%)",
                metrics={"value": val, "ceiling": ceil, "ratio": ratio, "headroom_pct": headroom_pct},
            )
        else:
            record_case(
                cases, families, "pooled_accuracy_slas", f"pooled_{m}",
                False,
                f"incomplete cohort ({n_ok_theta}/{n_total} scored); first_err={first_exc}",
            )

    total = len(cases)
    n_pass = sum(1 for c in cases if c["pass"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    result = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mib": round(peak_mib, 2),
        "max_group_ratio": round(max_group_ratio, 5) if all_288_scored else None,
        "pooled_summary": pooled_summary,
        "prediction_sha256": predictions.hexdigest() if all_288_scored else None,
        "families": families,
        "cases": cases,
    }

    log_dir = pathlib.Path("/logs/verifier")
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (log_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

    print(
        f"[verifier] reward={reward:.1f} pass={n_pass}/{total} fail={n_fail} "
        f"elapsed={elapsed:.2f}s peak_rss={peak_mib:.1f}MiB",
        flush=True,
    )
    if all_288_scored:
        for m in METRIC_NAMES:
            s = pooled_summary[m]
            print(
                f"  {m:16s}: pooled={s['pooled']:.5f}/{s['pooled_ceiling']:.5f} ({s['pooled_headroom_pct']:+.1f}%) | "
                f"max_grp={s['max_group']:.5f}/{s['group_ceiling']:.5f} ({s['worst_group_headroom_pct']:+.1f}%)",
                flush=True,
            )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        log_dir = pathlib.Path("/logs/verifier")
        log_dir.mkdir(parents=True, exist_ok=True)
        fallback = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"fatal": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "fatal", "name": "verifier_crash", "pass": False, "detail": tb}],
        }
        (log_dir / "results.json").write_text(json.dumps(fallback, indent=2) + "\n", encoding="utf-8")
        (log_dir / "reward.txt").write_text("0.0\n", encoding="utf-8")
        print(tb, file=sys.stderr, flush=True)
        sys.exit(0)
