"""Blind independent hidden verifier for the conformer archive pipeline."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import pathlib
import resource
import shutil
import sys
import time
import traceback

import numpy as np

from reference_physics import (
    AXES,
    POOLED_LIMITS,
    REGIME_LIMITS,
    compute_full_reference,
    compute_trajectory_errors,
    ref_profiles,
    verify_and_reconstruct,
)
from workloads import (
    REGIME_SPECS,
    build_direct_profile_cases,
    build_interface_edge_cases,
    build_live_exec_cases,
    iter_regime_cases,
)

# Exact SHA-256 digests of fixed modules and uneditable prefixes from the public contract
FIXED_MODULE_SHA256 = {
    "pipeline.py": "144949fac849984d3133c2b6d255b5d56661b741deb42f2f02625e4605fcc891",
    "utils.py": "422ce8fc6a659e61106bb6b5f604af87433febdce7e5d21c19b907be3a0d006c",
    "cmap.py": "f77a1eb5c745e2a5f3cca1b97c80e4b25141476be4fc3f084715ee2621b13ca5",
}

EDITABLE_PREFIX_SPECS = {
    "cluster.py": (
        1128,
        "c6b1922601a280941c9932fe4f51c4170cc1418ae07fbe153969dc27c221610f",
    ),
    "trajectory.py": (
        2594,
        "d715b4a94aa3bfef89a0f37d1d9795f93e6ac720bdd4a1cd2eed9f85bc84c38f",
    ),
}

STAGED_MODULES = ("pipeline.py", "utils.py", "cmap.py", "cluster.py", "trajectory.py")
MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB


class ResultRecorder:
    def __init__(self):
        self.families: dict[str, dict] = {}
        self.cases: list[dict] = []
        self.metrics: dict = {}

    def record(self, family: str, name: str, passed: bool, detail: str = ""):
        fam = self.families.setdefault(family, {"pass": 0, "fail": 0, "total": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
        entry = {"family": family, "name": name, "passed": bool(passed)}
        if detail:
            entry["detail"] = detail
        self.cases.append(entry)

    def summary(self):
        total = len(self.cases)
        passed = sum(1 for c in self.cases if c["passed"])
        failed = total - passed
        return {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "families": self.families,
            "metrics": self.metrics,
            "cases": self.cases,
        }


def check_integrity_and_stage(workspace: pathlib.Path, staging: pathlib.Path, rec: ResultRecorder):
    """Family 1: Byte integrity, marker prefixes, isolated 5-file staging, silent imports."""
    fam = "F1_integrity_and_staging"
    ok_all = True

    for fname, expected_sha in FIXED_MODULE_SHA256.items():
        path = workspace / fname
        if not path.is_file():
            rec.record(fam, f"fixed_{fname}", False, "missing file")
            ok_all = False
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        ok = digest == expected_sha
        rec.record(fam, f"fixed_{fname}", ok, "" if ok else f"sha256 mismatch: {digest}")
        ok_all = ok_all and ok

    for fname, (pref_len, expected_pref_sha) in EDITABLE_PREFIX_SPECS.items():
        path = workspace / fname
        if not path.is_file():
            rec.record(fam, f"prefix_{fname}", False, "missing file")
            ok_all = False
            continue
        data = path.read_bytes()
        if len(data) < pref_len:
            rec.record(fam, f"prefix_{fname}", False, f"file shorter than prefix ({len(data)} < {pref_len})")
            ok_all = False
            continue
        digest = hashlib.sha256(data[:pref_len]).hexdigest()
        ok = digest == expected_pref_sha
        rec.record(fam, f"prefix_{fname}", ok, "" if ok else f"prefix sha256 mismatch: {digest}")
        ok_all = ok_all and ok

    if not ok_all:
        return None

    # Copy ONLY the five staged modules into the isolated staging directory
    for fname in STAGED_MODULES:
        shutil.copy2(workspace / fname, staging / fname)

    # Remove workspace from sys.path and import strictly from staging
    ws_str = str(workspace.resolve())
    sys.path = [p for p in sys.path if os.path.abspath(p or ".") != ws_str]
    sys.path.insert(0, str(staging.resolve()))
    os.chdir(staging)

    for mod_name in ("utils", "trajectory", "cmap", "cluster", "pipeline"):
        sys.modules.pop(mod_name, None)

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            import utils as mod_utils
            import trajectory as mod_trajectory
            import cmap as mod_cmap
            import cluster as mod_cluster
            import pipeline as mod_pipeline
        stdout_text = buf.getvalue()
        silent_ok = len(stdout_text) == 0
        rec.record(fam, "silent_imports", silent_ok, "" if silent_ok else f"unexpected stdout: {stdout_text[:120]!r}")
    except Exception as exc:
        rec.record(fam, "silent_imports", False, f"import error: {exc}")
        return None

    # Verify required methods exist on their original classes and come from staged files
    staged_root = str(staging.resolve())
    mod_ok = True
    for m_obj, m_name in (
        (mod_utils, "utils"),
        (mod_trajectory, "trajectory"),
        (mod_cmap, "cmap"),
        (mod_cluster, "cluster"),
        (mod_pipeline, "pipeline"),
    ):
        m_file = os.path.abspath(getattr(m_obj, "__file__", ""))
        if not m_file.startswith(staged_root):
            mod_ok = False
            rec.record(fam, f"staged_origin_{m_name}", False, f"loaded from {m_file}")
    if mod_ok:
        rec.record(fam, "staged_origins", True)

    methods_ok = (
        callable(getattr(mod_cluster.Clustering, "reduce", None))
        and callable(getattr(mod_trajectory.Trajectory, "profiles", None))
        and callable(getattr(mod_pipeline, "analyze", None))
    )
    rec.record(fam, "required_methods_present", methods_ok)
    if not (silent_ok and mod_ok and methods_ok):
        return None

    return {
        "utils": mod_utils,
        "trajectory": mod_trajectory,
        "cmap": mod_cmap,
        "cluster": mod_cluster,
        "pipeline": mod_pipeline,
    }


def check_live_execution_and_immutability(mods: dict, rec: ResultRecorder):
    """Family 2: Upstream call-trace verification, stage order, silent stdout, immutability."""
    fam = "F2_live_execution_and_immutability"
    mod_utils = mods["utils"]
    mod_trajectory = mods["trajectory"]
    mod_cmap = mods["cmap"]
    mod_cluster = mods["cluster"]
    mod_pipeline = mods["pipeline"]

    events: list[str] = []

    orig_superimpose = mod_trajectory.Trajectory.superimpose_to
    orig_kabsch = mod_utils.kabsch
    orig_mk_dmtx = mod_cmap.ContactMapFactory.mk_dmtx
    orig_mk_cmtx = mod_cmap.ContactMapFactory.mk_cmtx
    orig_reps = mod_cluster.Clustering.representatives
    orig_reduce = mod_cluster.Clustering.reduce
    orig_fractions = mod_pipeline.fractions
    orig_profiles = mod_trajectory.Trajectory.profiles

    def wrap_superimpose(self, *args, **kwargs):
        events.append("superimpose_to")
        return orig_superimpose(self, *args, **kwargs)

    def wrap_kabsch(*args, **kwargs):
        events.append("kabsch")
        return orig_kabsch(*args, **kwargs)

    def wrap_mk_dmtx(self, *args, **kwargs):
        events.append("mk_dmtx")
        return orig_mk_dmtx(self, *args, **kwargs)

    def wrap_mk_cmtx(self, *args, **kwargs):
        events.append("mk_cmtx")
        return orig_mk_cmtx(self, *args, **kwargs)

    def wrap_reps(self, *args, **kwargs):
        events.append("representatives")
        return orig_reps(self, *args, **kwargs)

    def wrap_reduce(self, *args, **kwargs):
        events.append("reduce")
        return orig_reduce(self, *args, **kwargs)

    def wrap_fractions(*args, **kwargs):
        events.append("fractions")
        return orig_fractions(*args, **kwargs)

    def wrap_profiles(self, *args, **kwargs):
        events.append("profiles")
        return orig_profiles(self, *args, **kwargs)

    mod_trajectory.Trajectory.superimpose_to = wrap_superimpose
    mod_utils.kabsch = wrap_kabsch
    mod_cmap.ContactMapFactory.mk_dmtx = wrap_mk_dmtx
    mod_cmap.ContactMapFactory.mk_cmtx = wrap_mk_cmtx
    mod_cluster.Clustering.representatives = wrap_reps
    mod_cluster.Clustering.reduce = wrap_reduce
    mod_pipeline.fractions = wrap_fractions
    mod_trajectory.Trajectory.profiles = wrap_profiles

    try:
        for case in build_live_exec_cases():
            events.clear()
            ref_in = case["reference"].copy()
            conf_in = case["confidence"].copy()
            coords_in = case["coordinates"].copy()
            base_in = case["base"].copy()
            bias_in = case["bias"].copy()
            f_count = base_in.size

            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    out = mod_pipeline.analyze(
                        ref_in,
                        conf_in,
                        coords_in,
                        case["cutoff"],
                        base_in,
                        bias_in,
                        case["k"],
                    )
                stdout_ok = len(buf.getvalue()) == 0
                immut_ok = (
                    np.array_equal(ref_in, case["reference"])
                    and np.array_equal(conf_in, case["confidence"])
                    and np.array_equal(coords_in, case["coordinates"])
                    and np.array_equal(base_in, case["base"])
                    and np.array_equal(bias_in, case["bias"])
                )
                # Verify exact upstream stage counts and ordering
                # Note: reduce() may call fractions() or profiles() internally, so check prefix & trailing stages
                expected_prefix = (
                    ["superimpose_to"]
                    + ["kabsch"] * f_count
                    + ["mk_dmtx", "mk_cmtx"] * f_count
                    + ["representatives", "reduce"]
                )
                prefix_ok = events[: len(expected_prefix)] == expected_prefix
                tail_events = events[len(expected_prefix) :]
                # The driver calls fractions then profiles after reduce returns
                tail_ok = len(tail_events) >= 2 and tail_events[-2:] == ["fractions", "profiles"]
                # Ensure no extra kabsch/dmtx/cmtx/superimpose bypasses
                counts_ok = (
                    events.count("superimpose_to") == 1
                    and events.count("kabsch") == f_count
                    and events.count("mk_dmtx") == f_count
                    and events.count("mk_cmtx") == f_count
                    and events.count("representatives") == 1
                    and events.count("reduce") == 1
                )
                verify_and_reconstruct(
                    out,
                    case["reference"],
                    case["confidence"],
                    case["coordinates"],
                    case["cutoff"],
                    case["base"],
                    case["bias"],
                    case["k"],
                )
                ok = stdout_ok and immut_ok and prefix_ok and tail_ok and counts_ok
                detail = ""
                if not ok:
                    detail = (
                        f"stdout_ok={stdout_ok} immut_ok={immut_ok} prefix_ok={prefix_ok} "
                        f"tail_ok={tail_ok} counts_ok={counts_ok}"
                    )
                rec.record(fam, case["name"], ok, detail)
            except Exception as exc:
                rec.record(fam, case["name"], False, f"exception: {exc}")
    finally:
        mod_trajectory.Trajectory.superimpose_to = orig_superimpose
        mod_utils.kabsch = orig_kabsch
        mod_cmap.ContactMapFactory.mk_dmtx = orig_mk_dmtx
        mod_cmap.ContactMapFactory.mk_cmtx = orig_mk_cmtx
        mod_cluster.Clustering.representatives = orig_reps
        mod_cluster.Clustering.reduce = orig_reduce
        mod_pipeline.fractions = orig_fractions
        mod_trajectory.Trajectory.profiles = orig_profiles


def check_direct_profiles(mods: dict, rec: ResultRecorder):
    """Family 3: Direct Trajectory.profiles checks, PSD, symmetry, Jensen, stationary, rigid equivariance."""
    fam = "F3_direct_profiles_invariants"
    Atoms = mods["trajectory"].Atoms
    Trajectory = mods["trajectory"].Trajectory

    for case in build_direct_profile_cases():
        name = case["name"]
        coords = case["coords"]
        weights = case["weights"]
        r_count, t_count, n_res, _ = coords.shape
        f_count = r_count * t_count
        b_rows = weights.shape[0]
        try:
            coords_in = coords.copy()
            weights_in = weights.copy()
            traj = Trajectory(Atoms(coords[0, 0].copy()), coords_in, list(range(f_count)))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res = traj.profiles(weights_in)
            if len(buf.getvalue()) != 0:
                raise ValueError("profiles wrote to stdout")
            if not isinstance(res, tuple) or len(res) != 3:
                raise ValueError("profiles must return a 3-tuple (M, A, D)")
            m_got, a_got, d_got = (np.asarray(x) for x in res)
            if m_got.shape != (b_rows, n_res, 3) or a_got.shape != (b_rows, n_res) or d_got.shape != (b_rows, n_res, n_res):
                raise ValueError(f"unexpected shapes: {m_got.shape}, {a_got.shape}, {d_got.shape}")
            for arr in (m_got, a_got, d_got):
                if not np.isrealobj(arr) or not np.all(np.isfinite(arr)):
                    raise ValueError("non-real or non-finite values in profiles output")
            if not np.array_equal(coords_in, coords) or not np.array_equal(weights_in, weights):
                raise ValueError("profiles mutated coordinates or probabilities")

            m_ref, a_ref, d_ref = ref_profiles(coords, weights)
            if float(np.max(np.abs(m_got - m_ref))) > 1e-7:
                raise ValueError(f"M mismatch: {np.max(np.abs(m_got - m_ref)):.3e}")
            if float(np.max(np.abs(a_got - a_ref))) > 1e-7:
                raise ValueError(f"A mismatch: {np.max(np.abs(a_got - a_ref)):.3e}")
            if float(np.max(np.abs(d_got - d_ref))) > 1e-7:
                raise ValueError(f"D mismatch: {np.max(np.abs(d_got - d_ref)):.3e}")

            if float(np.min(a_got)) < -1e-12:
                raise ValueError(f"negative A entry: {np.min(a_got):.3e}")
            for b_idx in range(b_rows):
                db = d_got[b_idx]
                sym_err = float(np.max(np.abs(db - db.T)))
                if sym_err > 1e-9:
                    raise ValueError(f"D asymmetry {sym_err:.3e} > 1e-9")
                eig_min = float(np.min(np.linalg.eigvalsh(0.5 * (db + db.T))))
                if eig_min < -1e-8:
                    raise ValueError(f"D min eigenvalue {eig_min:.3e} < -1e-8")
                jensen_viol = float(np.max(a_got[b_idx] ** 2 - np.diag(db)))
                if jensen_viol > 1e-9:
                    raise ValueError(f"Jensen violation A^2 - diag(D) = {jensen_viol:.3e} > 1e-9")

            for site in case.get("stationary", []):
                if float(np.max(np.abs(a_got[:, site]))) > 1e-10:
                    raise ValueError(f"stationary site {site} has |A| > 1e-10")
                if float(np.max(np.abs(d_got[:, site, :]))) > 1e-10 or float(np.max(np.abs(d_got[:, :, site]))) > 1e-10:
                    raise ValueError(f"stationary site {site} has |D| > 1e-10")

            if "rigid_rot" in case:
                rot = case["rigid_rot"]
                shift = case["rigid_shift"]
                coords_moved = coords @ rot + shift[None, None, None, :]
                traj2 = Trajectory(Atoms(coords_moved[0, 0].copy()), coords_moved.copy(), list(range(f_count)))
                m2, a2, d2 = (np.asarray(x) for x in traj2.profiles(weights.copy()))
                m_exp = m_got @ rot + shift[None, None, :]
                if float(np.max(np.abs(m2 - m_exp))) > 1e-7:
                    raise ValueError(f"M rigid equivariance failed: {np.max(np.abs(m2 - m_exp)):.3e}")
                if float(np.max(np.abs(a2 - a_got))) > 1e-7:
                    raise ValueError(f"A rigid invariance failed: {np.max(np.abs(a2 - a_got)):.3e}")
                if float(np.max(np.abs(d2 - d_got))) > 1e-7:
                    raise ValueError(f"D rigid invariance failed: {np.max(np.abs(d2 - d_got)):.3e}")

            rec.record(fam, name, True)
        except Exception as exc:
            rec.record(fam, name, False, str(exc))


def check_interface_edges_and_determinism(mods: dict, rec: ResultRecorder):
    """Family 4: Full valid interface bounds, replica conservation, cutoff equality, determinism."""
    fam = "F4_interface_edges_and_determinism"
    analyze = mods["pipeline"].analyze
    edge_cases = build_interface_edge_cases()
    saved_outputs = {}

    for case in edge_cases:
        name = case["name"]
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                out = analyze(
                    case["reference"].copy(),
                    case["confidence"].copy(),
                    case["coordinates"].copy(),
                    case["cutoff"],
                    case["base"].copy(),
                    case["bias"].copy(),
                    case["k"],
                )
            if len(buf.getvalue()) != 0:
                raise ValueError("analyze emitted stdout")
            verify_and_reconstruct(
                out,
                case["reference"],
                case["confidence"],
                case["coordinates"],
                case["cutoff"],
                case["base"],
                case["bias"],
                case["k"],
            )
            saved_outputs[name] = out.copy()
            rec.record(fam, name, True)
        except Exception as exc:
            rec.record(fam, name, False, str(exc))

    # Cross-case determinism: re-run two earlier cases after intervening unrelated calls
    for target_idx in (0, 2):
        case = edge_cases[target_idx]
        name = case["name"]
        if name not in saved_outputs:
            rec.record(fam, f"determinism_{name}", False, "initial run failed")
            continue
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                out2 = analyze(
                    case["reference"].copy(),
                    case["confidence"].copy(),
                    case["coordinates"].copy(),
                    case["cutoff"],
                    case["base"].copy(),
                    case["bias"].copy(),
                    case["k"],
                )
            if len(buf.getvalue()) != 0:
                raise ValueError("repeat call emitted stdout")
            diff = float(np.max(np.abs(out2 - saved_outputs[name])))
            ok = diff <= 1e-12
            rec.record(fam, f"determinism_{name}", ok, "" if ok else f"max abs diff {diff:.3e} > 1e-12")
        except Exception as exc:
            rec.record(fam, f"determinism_{name}", False, str(exc))


def check_quantitative_regimes(mods: dict, rec: ResultRecorder):
    """Families 5-8 (4 regimes x 128 trajectories) + Family 9 (pooled SLA & peak RSS)."""
    analyze = mods["pipeline"].analyze
    regime_rms_all: dict[str, dict[str, float]] = {}
    pooled_sq: dict[str, list[float]] = {ax: [] for ax in AXES}

    for regime_id, fam_name, seed in REGIME_SPECS:
        reg_sq: dict[str, list[float]] = {ax: [] for ax in AXES}
        valid_count = 0
        fail_reasons: list[str] = []
        max_recon = 0.0

        for case in iter_regime_cases(regime_id, seed, count=128):
            try:
                full_ref = compute_full_reference(
                    case["reference"],
                    case["confidence"],
                    case["coordinates"],
                    case["cutoff"],
                    case["base"],
                    case["bias"],
                )
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    out = analyze(
                        case["reference"].copy(),
                        case["confidence"].copy(),
                        case["coordinates"].copy(),
                        case["cutoff"],
                        case["base"].copy(),
                        case["bias"].copy(),
                        case["k"],
                    )
                if len(buf.getvalue()) != 0:
                    raise ValueError("analyze wrote to stdout")
                _, _, arch_rec, recon_err = verify_and_reconstruct(
                    out,
                    case["reference"],
                    case["confidence"],
                    case["coordinates"],
                    case["cutoff"],
                    case["base"],
                    case["bias"],
                    case["k"],
                    precomputed_full=full_ref,
                )
                if recon_err > max_recon:
                    max_recon = recon_err
                errs = compute_trajectory_errors(full_ref, arch_rec)
                for ax in AXES:
                    reg_sq[ax].append(errs[ax])
                    pooled_sq[ax].append(errs[ax])
                valid_count += 1
            except Exception as exc:
                if len(fail_reasons) < 5:
                    fail_reasons.append(f"{case['name']}: {exc}")

        all_valid = valid_count == 128
        rec.record(
            fam_name,
            f"regime{regime_id}_128_valid_and_consistent",
            all_valid,
            f"valid={valid_count}/128 max_recon={max_recon:.2e}" + (f" errs={fail_reasons}" if fail_reasons else ""),
        )

        reg_scores = {}
        for ax in AXES:
            if all_valid and len(reg_sq[ax]) == 128:
                val = float(np.sqrt(np.mean(reg_sq[ax])))
                lim = REGIME_LIMITS[ax]
                reg_scores[ax] = val
                ok = val <= lim
                rec.record(
                    fam_name,
                    f"regime{regime_id}_{ax}",
                    ok,
                    f"score={val:.6f} limit={lim:.6f} headroom={(1.0 - val / lim) * 100.0:.2f}%",
                )
            else:
                reg_scores[ax] = float("nan")
                rec.record(fam_name, f"regime{regime_id}_{ax}", False, "incomplete regime trajectories")
        regime_rms_all[fam_name] = reg_scores

    # Family 9: Pooled SLA across all 512 trajectories + RSS resource limit
    fam_pool = "F9_pooled_sla_and_resources"
    pooled_scores = {}
    all_512_ok = all(len(pooled_sq[ax]) == 512 for ax in AXES)
    for ax in AXES:
        if all_512_ok:
            val = float(np.sqrt(np.mean(pooled_sq[ax])))
            lim = POOLED_LIMITS[ax]
            pooled_scores[ax] = val
            ok = val <= lim
            rec.record(
                fam_pool,
                f"pooled_{ax}",
                ok,
                f"score={val:.6f} limit={lim:.6f} headroom={(1.0 - val / lim) * 100.0:.2f}%",
            )
        else:
            pooled_scores[ax] = float("nan")
            rec.record(fam_pool, f"pooled_{ax}", False, f"only {len(pooled_sq[ax])}/512 valid trajectories")

    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    rss_ok = rss_kib <= MAX_RSS_KIB
    rec.record(
        fam_pool,
        "peak_rss_under_3GiB",
        rss_ok,
        f"peak_rss_mib={rss_kib / 1024.0:.1f} limit_mib={MAX_RSS_KIB / 1024.0:.1f}",
    )

    rec.metrics["regimes"] = regime_rms_all
    rec.metrics["pooled"] = pooled_scores
    rec.metrics["peak_rss_mib"] = round(rss_kib / 1024.0, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--staging", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-reward", required=True)
    args = parser.parse_args()

    t0 = time.monotonic()
    rec = ResultRecorder()
    try:
        mods = check_integrity_and_stage(
            pathlib.Path(args.workspace),
            pathlib.Path(args.staging),
            rec,
        )
        if mods is not None:
            check_live_execution_and_immutability(mods, rec)
            check_direct_profiles(mods, rec)
            check_interface_edges_and_determinism(mods, rec)
            check_quantitative_regimes(mods, rec)
    except Exception as exc:
        rec.record("F0_fatal", "uncaught_exception", False, f"{exc}\n{traceback.format_exc()}")

    rec.metrics["elapsed_sec"] = round(time.monotonic() - t0, 3)
    summary = rec.summary()
    all_passed = summary["counts"]["total"] > 0 and summary["counts"]["fail"] == 0
    reward = 1.0 if all_passed else 0.0

    out_json = pathlib.Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    out_reward = pathlib.Path(args.out_reward)
    out_reward.parent.mkdir(parents=True, exist_ok=True)
    out_reward.write_text(f"{reward:.1f}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
