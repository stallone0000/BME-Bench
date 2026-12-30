"""Blind independent grader for the transmembrane helix-pair campaign task."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from workload import (
    M_EVAL,
    N_EVAL,
    N_REGIMES,
    REGIME_NAMES,
    TOTAL_WINDOWS,
    generate_full_eval_dataset,
    generate_probe_windows,
)

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

# Exact byte-for-byte SHA-256 digests from the public starter workspace
FROZEN_FULL_FILES = {
    "driver.py": (1479, "7644d11df2c7ef7c746666543035513c8e2723e1423995ff7cbf94e62eabcec7"),
    "core/__init__.py": (863, "626079f9c4998ec649057399f83b73448bf6d0f47a49de5ef00a1def22b13b0e"),
    "core/trainset.py": (9727, "0252deb40a6fbb3d4acf375736a7d48d881e6993e7ed57cf49ee45483f3ed520"),
}

FROZEN_PREFIX_FILES = {
    "core/rcmodel.py": (5173, "0d7ec93d01d187c28ed0ab05002248641ed278aebb407f9acac746c12f576cab"),
    "core/selector.py": (2233, "1759cb3ee6fb0dbf0e6174adc7112a0e7bb97bca5855134038fac17c3f436a0d"),
}

STAGED_FILES = (
    "driver.py",
    "core/__init__.py",
    "core/trainset.py",
    "core/rcmodel.py",
    "core/selector.py",
)

# Exact inclusive contract ceilings (no rounding before comparison)
METRIC_NAMES = (
    "commitment",
    "neighbor_diff",
    "equilibrium",
    "shooting_concentration",
    "reactive_coverage",
)
POOLED_LIMITS = {
    "commitment": 0.0180,
    "neighbor_diff": 0.00700,
    "equilibrium": 0.0740,
    "shooting_concentration": 0.332,
    "reactive_coverage": 0.334,
}
REGIME_LIMITS = {
    "commitment": 0.0206,
    "neighbor_diff": 0.00870,
    "equilibrium": 0.0816,
    "shooting_concentration": 0.350,
    "reactive_coverage": 0.358,
}

# 3 GiB working memory budget in KiB (Linux ru_maxrss is in KiB)
MAX_RSS_KIB = 3 * 1024 * 1024
SUBPROCESS_TIMEOUT_SEC = 510


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_frozen_files() -> tuple[bool, str]:
    errors = []
    for rel, (exp_len, exp_hash) in FROZEN_FULL_FILES.items():
        p = WORKSPACE / rel
        if not p.is_file() or p.is_symlink():
            errors.append(f"missing_or_symlink:{rel}")
            continue
        raw = p.read_bytes()
        if len(raw) != exp_len or _sha256_bytes(raw) != exp_hash:
            errors.append(f"modified_frozen_file:{rel}")

    marker = b"# === EXTENSION ===\n"
    for rel, (exp_len, exp_hash) in FROZEN_PREFIX_FILES.items():
        p = WORKSPACE / rel
        if not p.is_file() or p.is_symlink():
            errors.append(f"missing_or_symlink:{rel}")
            continue
        raw = p.read_bytes()
        if len(raw) < exp_len or not raw[:exp_len].endswith(marker) or _sha256_bytes(raw[:exp_len]) != exp_hash:
            errors.append(f"modified_frozen_prefix:{rel}")

    if errors:
        return False, "; ".join(errors)
    return True, "all 5 frozen files and extension prefixes match byte-for-byte"


def _stage_submission(stage_dir: Path) -> None:
    for rel in STAGED_FILES:
        src = WORKSPACE / rel
        dst = stage_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)


def _clean_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["TORCH_NUM_THREADS"] = "2"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run_invariants_probe(stage_dir: Path, tmp_dir: Path) -> tuple[dict[str, tuple[bool, str]], int]:
    """Run subclass/anti-bypass, immutability, determinism, and isolation checks in a clean subprocess."""
    w_small, w_a, w_b = generate_probe_windows()
    probe_npz = tmp_dir / "probe.npz"
    np.savez(
        probe_npz,
        s_cv=w_small[0],
        s_exp=w_small[1],
        s_cnt=w_small[2],
        s_ids=w_small[3],
        s_ends=w_small[4],
        a_cv=w_a[0],
        a_exp=w_a[1],
        a_cnt=w_a[2],
        a_ids=w_a[3],
        a_ends=w_a[4],
        b_cv=w_b[0],
        b_exp=w_b[1],
        b_cnt=w_b[2],
        b_ids=w_b[3],
        b_ends=w_b[4],
    )
    out_json = tmp_dir / "probe_out.json"
    probe_script = tmp_dir / "probe_runner.py"
    probe_script.write_text(
        r'''
import json, sys, traceback
from pathlib import Path
import numpy as np

stage_dir = sys.argv[1]
probe_npz = sys.argv[2]
out_json = sys.argv[3]

# Strictly isolate sys.path to the staged directory (exclude /workspace)
sys.path = [stage_dir] + [p for p in sys.path if Path(p).resolve() != Path("/workspace").resolve()]

res = {
    "subclass_and_hooks": [False, "not run"],
    "immutability_and_smoke": [False, "not run"],
    "determinism_and_isolation": [False, "not run"],
}

try:
    import driver
    from core.rcmodel import RCModel, Surface
    from core.selector import RCModelSelector, Planner
    from core.trainset import TrainSet

    # 1. Verify inheritance and unmodified base-class methods
    if not issubclass(Surface, RCModel) or not issubclass(Planner, RCModelSelector):
        raise AssertionError("Surface/Planner must subclass RCModel/RCModelSelector")
    for name in ("__init__", "__call__", "log_prob", "q", "z_sel", "_p_binom"):
        fn = getattr(RCModel, name)
        if getattr(fn, "__qualname__", "") != f"RCModel.{name}":
            raise AssertionError(f"Base method RCModel.{name} was replaced")
    for name in ("__init__", "_biases", "_lorentzian", "_gaussian"):
        fn = getattr(RCModelSelector, name)
        if getattr(fn, "__qualname__", "") != f"RCModelSelector.{name}":
            raise AssertionError(f"Base method RCModelSelector.{name} was replaced")
    # Ensure subclasses do not shadow base orchestration methods
    for name in ("__call__", "log_prob", "q", "z_sel", "_p_binom"):
        if name in Surface.__dict__:
            raise AssertionError(f"Surface must not override RCModel.{name}")
    for name in ("_biases", "_lorentzian", "_gaussian"):
        if name in Planner.__dict__:
            raise AssertionError(f"Planner must not override RCModelSelector.{name}")

    # Instrument base & subclass hooks to confirm genuine execution path
    calls = {"train_hook": 0, "log_prob": 0, "rc_call": 0, "z_sel": 0, "biases": 0, "correction": 0}
    orig_th = Surface.train_hook
    orig_lp = Surface._log_prob
    orig_call = RCModel.__call__
    orig_zsel = RCModel.z_sel
    orig_bias = RCModelSelector._biases
    orig_corr = Planner.correction

    def wrap_th(self, *a, **kw):
        calls["train_hook"] += 1
        return orig_th(self, *a, **kw)
    def wrap_lp(self, *a, **kw):
        calls["log_prob"] += 1
        return orig_lp(self, *a, **kw)
    def wrap_call(self, *a, **kw):
        calls["rc_call"] += 1
        return orig_call(self, *a, **kw)
    def wrap_zsel(self, *a, **kw):
        calls["z_sel"] += 1
        return orig_zsel(self, *a, **kw)
    def wrap_bias(self, *a, **kw):
        calls["biases"] += 1
        return orig_bias(self, *a, **kw)
    def wrap_corr(self, *a, **kw):
        calls["correction"] += 1
        return orig_corr(self, *a, **kw)

    Surface.train_hook = wrap_th
    Surface._log_prob = wrap_lp
    RCModel.__call__ = wrap_call
    RCModel.z_sel = wrap_zsel
    RCModelSelector._biases = wrap_bias
    Planner.correction = wrap_corr

    data = np.load(probe_npz, allow_pickle=False)
    s_cv, s_exp, s_cnt, s_ids, s_ends = data["s_cv"].copy(), data["s_exp"].copy(), data["s_cnt"].copy(), data["s_ids"].copy(), data["s_ends"].copy()
    s_cv0, s_exp0, s_cnt0, s_ids0, s_ends0 = s_cv.copy(), s_exp.copy(), s_cnt.copy(), s_ids.copy(), s_ends.copy()

    out_s = driver.run(s_cv, s_exp, s_cnt, s_ids, s_ends)
    if (calls["train_hook"] >= 1 and calls["rc_call"] >= 1 and calls["z_sel"] >= 1
            and calls["biases"] >= 1 and calls["correction"] >= 1 and calls["log_prob"] >= 2):
        res["subclass_and_hooks"] = [True, f"verified hook trace: {calls}"]
    else:
        res["subclass_and_hooks"] = [False, f"incomplete hook trace: {calls}"]

    # Restore unwrapped methods for clean tests
    Surface.train_hook = orig_th
    Surface._log_prob = orig_lp
    RCModel.__call__ = orig_call
    RCModel.z_sel = orig_zsel
    RCModelSelector._biases = orig_bias
    Planner.correction = orig_corr

    # 2. Check smoke output validity, input immutability, and repeated _log_prob consistency
    mutated = not (
        np.array_equal(s_cv, s_cv0)
        and np.array_equal(s_exp, s_exp0)
        and np.array_equal(s_cnt, s_cnt0)
        and np.array_equal(s_ids, s_ids0)
        and np.array_equal(s_ends, s_ends0)
    )
    valid_s = (
        out_s.shape == (3, 7, 8)
        and np.isfinite(out_s).all()
        and (out_s[0] > 0).all() and (out_s[0] < 1).all()
        and (out_s[1] > 0).all() and abs(float(out_s[1].sum()) - 1.0) <= 1e-8
        and (out_s[2] > 0).all() and abs(float(out_s[2].sum()) - 1.0) <= 1e-8
    )

    # Check repeated _log_prob calls and subset query on (21, 20)
    a_cv, a_exp, a_cnt, a_ids, a_ends = data["a_cv"].copy(), data["a_exp"].copy(), data["a_cnt"].copy(), data["a_ids"].copy(), data["a_ends"].copy()
    a_cv0, a_exp0, a_cnt0, a_ids0, a_ends0 = a_cv.copy(), a_exp.copy(), a_cnt.copy(), a_ids.copy(), a_ends.copy()
    n, m = a_exp.shape
    x = np.column_stack([np.arange(n * m), a_cv.reshape(n * m, 77)])
    ts = TrainSet(2, x[a_ids].copy(), a_ends.copy())
    desc0, shots0 = ts.descriptors.copy(), ts.shot_results.copy()
    model = Surface(states=("free", "bound"))
    mu = np.asarray(model.train_hook(ts, a_cv, a_exp, a_cnt), dtype=np.float64)
    interior = x[m:-m]
    lp1 = np.asarray(model._log_prob(interior, None), dtype=np.float64)
    lp2 = np.asarray(model._log_prob(interior, None), dtype=np.float64)
    sub_idx = np.array([0, 17, 199, 379], dtype=int)
    lp_sub = np.asarray(model._log_prob(interior[sub_idx], None), dtype=np.float64)
    mutated_a = not (
        np.array_equal(a_cv, a_cv0)
        and np.array_equal(a_exp, a_exp0)
        and np.array_equal(a_cnt, a_cnt0)
        and np.array_equal(ts.descriptors, desc0)
        and np.array_equal(ts.shot_results, shots0)
    )
    lp_ok = (
        lp1.shape == (len(interior), 1)
        and lp_sub.shape == (len(sub_idx), 1)
        and np.isfinite(lp1).all()
        and np.allclose(lp1, lp2, rtol=0.0, atol=1e-12)
        and np.allclose(lp_sub, lp1[sub_idx], rtol=0.0, atol=1e-12)
    )
    if (not mutated) and (not mutated_a) and valid_s and lp_ok:
        res["immutability_and_smoke"] = [True, "smoke (9,8), immutability, and _log_prob subset/repeat consistency passed"]
    else:
        res["immutability_and_smoke"] = [
            False,
            f"mutated_small={mutated}, mutated_std={mutated_a}, valid_small={valid_s}, lp_ok={lp_ok}",
        ]

    # 3. Check determinism and zero cross-window state leakage
    b_cv, b_exp, b_cnt, b_ids, b_ends = data["b_cv"].copy(), data["b_exp"].copy(), data["b_cnt"].copy(), data["b_ids"].copy(), data["b_ends"].copy()
    out_b1 = driver.run(b_cv, b_exp, b_cnt, b_ids, b_ends)
    _ = driver.run(a_cv, a_exp, a_cnt, a_ids, a_ends)
    out_b2 = driver.run(b_cv, b_exp, b_cnt, b_ids, b_ends)
    max_diff = float(np.max(np.abs(out_b1 - out_b2)))
    if np.isfinite(max_diff) and max_diff <= 1e-10:
        res["determinism_and_isolation"] = [True, f"max_abs_diff={max_diff:.3e}"]
    else:
        res["determinism_and_isolation"] = [False, f"non-deterministic or cross-window leak: max_abs_diff={max_diff:.3e}"]

except Exception as exc:
    tb = traceback.format_exc()
    for k, v in res.items():
        if not v[0] and v[1] == "not run":
            res[k] = [False, f"exception: {exc} | {tb[-400:]}"]

Path(out_json).write_text(json.dumps(res), encoding="utf-8")
'''
    )

    try:
        proc = subprocess.run(
            [sys.executable, str(probe_script), str(stage_dir), str(probe_npz), str(out_json)],
            cwd=str(stage_dir),
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "subclass_and_hooks": (False, "probe subprocess timed out (>90s)"),
            "immutability_and_smoke": (False, "probe subprocess timed out (>90s)"),
            "determinism_and_isolation": (False, "probe subprocess timed out (>90s)"),
        }, 0

    rss_kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if proc.returncode != 0 or not out_json.is_file():
        err = (proc.stderr or proc.stdout or "no output")[-500:]
        return {
            "subclass_and_hooks": (False, f"probe failed rc={proc.returncode}: {err}"),
            "immutability_and_smoke": (False, f"probe failed rc={proc.returncode}"),
            "determinism_and_isolation": (False, f"probe failed rc={proc.returncode}"),
        }, rss_kib

    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    return {k: (bool(v[0]), str(v[1])) for k, v in parsed.items()}, rss_kib


def _compute_window_sq_losses(
    preds: np.ndarray, p_true: np.ndarray, pi_true: np.ndarray
) -> dict[str, np.ndarray]:
    """Compute exact squared per-window contributions for all 5 contract metrics."""
    w_count, _, n_int_r, m = preds.shape
    n = n_int_r + 2
    n_edges = (2 * n - 3) * m

    u = preds[:, 0]
    mu = preds[:, 1]
    s = preds[:, 2]

    e = np.zeros((w_count, n, m), dtype=np.float64)
    e[:, 1:-1, :] = u - p_true

    c_comm = np.mean(e[:, 1:-1, :] ** 2, axis=(1, 2))

    # Unordered radial edges (rows 0..N-1) and interior periodic column edges (rows 1..N-2)
    er = np.diff(e, axis=1)
    ep = np.roll(e[:, 1:-1, :], -1, axis=2) - e[:, 1:-1, :]
    c_ndiff = (np.sum(er ** 2, axis=(1, 2)) + np.sum(ep ** 2, axis=(1, 2))) / float(n_edges)

    c_eq = 0.5 * np.sum((np.sqrt(mu) - np.sqrt(pi_true)) ** 2, axis=(1, 2))

    rho_unnorm = pi_true * p_true * (1.0 - p_true)
    rho = rho_unnorm / np.sum(rho_unnorm, axis=(1, 2), keepdims=True)
    c_conc = np.sum(s * ((p_true - 0.5) ** 2), axis=(1, 2))
    c_cov = 0.5 * np.sum((np.sqrt(s) - np.sqrt(rho)) ** 2, axis=(1, 2))

    return {
        "commitment": c_comm,
        "neighbor_diff": c_ndiff,
        "equilibrium": c_eq,
        "shooting_concentration": c_conc,
        "reactive_coverage": c_cov,
    }


def _write_outputs(
    cases: list[dict],
    metrics_summary: dict,
    timing: dict,
    memory: dict,
) -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed

    families: dict[str, dict[str, int]] = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    reward = 1.0 if (total > 0 and failed == 0) else 0.0
    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "families": families,
        "metrics": metrics_summary,
        "timing": timing,
        "memory": memory,
        "cases": cases,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    return 0


def main() -> int:
    t_start = time.monotonic()
    cases: list[dict] = []
    metrics_summary: dict = {}
    timing: dict = {}
    memory: dict = {"limit_kib": MAX_RSS_KIB}

    def add_case(family: str, name: str, passed: bool, detail: str, value=None, limit=None):
        item = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if value is not None:
            item["value"] = float(value)
        if limit is not None:
            item["limit"] = float(limit)
        cases.append(item)

    # Family 1: Integrity, anti-bypass, invariants, hard validity
    ok_frozen, msg_frozen = _check_frozen_files()
    add_case("integrity_and_anti_bypass", "fixed_files_byte_exact", ok_frozen, msg_frozen)

    if not ok_frozen:
        # Populate remaining expected cases as failed cleanly without executing untrusted tampered driver
        for name in (
            "subclass_and_hooks",
            "immutability_and_smoke",
            "determinism_and_isolation",
            "hard_validity_all_384_windows",
            "memory_budget_3gib",
        ):
            add_case("integrity_and_anti_bypass", name, False, "skipped due to frozen file integrity failure")
        for m in METRIC_NAMES:
            add_case("pooled_sla", f"pooled_{m}", False, "skipped due to frozen file integrity failure", limit=POOLED_LIMITS[m])
        for g_name in REGIME_NAMES:
            for m in METRIC_NAMES:
                add_case(g_name, f"{g_name}_{m}", False, "skipped due to frozen file integrity failure", limit=REGIME_LIMITS[m])
        timing["total_sec"] = round(time.monotonic() - t_start, 3)
        return _write_outputs(cases, metrics_summary, timing, memory)

    tmp_root = Path(tempfile.mkdtemp(prefix="bmebench_verify_"))
    try:
        stage_dir = tmp_root / "staged"
        stage_dir.mkdir(parents=True, exist_ok=True)
        _stage_submission(stage_dir)

        t_probe = time.monotonic()
        probe_res, rss_probe = _run_invariants_probe(stage_dir, tmp_root)
        timing["probe_sec"] = round(time.monotonic() - t_probe, 3)
        for k in ("subclass_and_hooks", "immutability_and_smoke", "determinism_and_isolation"):
            ok, msg = probe_res[k]
            add_case("integrity_and_anti_bypass", k, ok, msg)

        t_gen = time.monotonic()
        ds = generate_full_eval_dataset()
        timing["generate_sec"] = round(time.monotonic() - t_gen, 3)

        in_npz = tmp_root / "eval_batch.npz"
        out_npz = tmp_root / "eval_out.npy"
        np.savez(
            in_npz,
            cv=ds["cv"],
            exposure=ds["exposure"],
            counts=ds["counts"],
            ids=ds["ids"],
            ends=ds["ends"],
        )

        # Execute candidate strictly via staged frozen driver.py in clean subprocess
        t_run = time.monotonic()
        run_ok = False
        run_msg = ""
        try:
            proc = subprocess.run(
                [sys.executable, str(stage_dir / "driver.py"), str(in_npz), str(out_npz)],
                cwd=str(stage_dir),
                env=_clean_env(),
                capture_output=True,
                text=True,
                timeout=SUBPROCESS_TIMEOUT_SEC,
                check=False,
            )
            if proc.returncode == 0 and out_npz.is_file():
                run_ok = True
                run_msg = "driver batch completed cleanly"
            else:
                tail = (proc.stderr or proc.stdout or "no output")[-600:]
                run_msg = f"driver exited rc={proc.returncode}: {tail}"
        except subprocess.TimeoutExpired:
            run_msg = f"driver timed out after {SUBPROCESS_TIMEOUT_SEC}s"
        timing["candidate_eval_sec"] = round(time.monotonic() - t_run, 3)

        peak_rss_kib = max(rss_probe, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        memory["peak_child_rss_kib"] = int(peak_rss_kib)
        mem_ok = peak_rss_kib <= MAX_RSS_KIB
        add_case(
            "integrity_and_anti_bypass",
            "memory_budget_3gib",
            mem_ok,
            f"peak_child_rss={peak_rss_kib / 1024.0:.1f} MiB (limit {MAX_RSS_KIB / 1024.0:.0f} MiB)",
            value=peak_rss_kib / 1024.0,
            limit=MAX_RSS_KIB / 1024.0,
        )

        preds = None
        hard_ok = False
        hard_msg = run_msg
        if run_ok:
            try:
                preds = np.load(out_npz, allow_pickle=False)
                expected_shape = (TOTAL_WINDOWS, 3, N_EVAL - 2, M_EVAL)
                if preds.shape != expected_shape:
                    hard_msg = f"bad output shape {preds.shape}, expected {expected_shape}"
                elif preds.dtype != np.float64:
                    hard_msg = f"bad output dtype {preds.dtype}, expected float64"
                elif not np.isfinite(preds).all():
                    hard_msg = "non-finite values in output"
                else:
                    u = preds[:, 0]
                    mu = preds[:, 1]
                    s = preds[:, 2]
                    u_ok = bool(np.all((u > 0.0) & (u < 1.0)))
                    mu_pos = bool(np.all(mu > 0.0))
                    s_pos = bool(np.all(s > 0.0))
                    mu_sum_err = float(np.max(np.abs(np.sum(mu, axis=(1, 2)) - 1.0)))
                    s_sum_err = float(np.max(np.abs(np.sum(s, axis=(1, 2)) - 1.0)))
                    if u_ok and mu_pos and s_pos and mu_sum_err <= 1e-8 and s_sum_err <= 1e-8:
                        hard_ok = True
                        hard_msg = (
                            f"all {TOTAL_WINDOWS} windows valid; "
                            f"max|sum(mu)-1|={mu_sum_err:.2e}, max|sum(s)-1|={s_sum_err:.2e}"
                        )
                    else:
                        hard_msg = (
                            f"u_in_0_1={u_ok}, mu_pos={mu_pos}, s_pos={s_pos}, "
                            f"mu_sum_err={mu_sum_err:.2e}, s_sum_err={s_sum_err:.2e}"
                        )
            except Exception as exc:
                hard_msg = f"failed to load/validate output array: {exc}"

        add_case("integrity_and_anti_bypass", "hard_validity_all_384_windows", hard_ok, hard_msg)

        if not hard_ok or preds is None:
            for m in METRIC_NAMES:
                add_case("pooled_sla", f"pooled_{m}", False, f"unavailable: {hard_msg}", limit=POOLED_LIMITS[m])
            for g_name in REGIME_NAMES:
                for m in METRIC_NAMES:
                    add_case(g_name, f"{g_name}_{m}", False, f"unavailable: {hard_msg}", limit=REGIME_LIMITS[m])
            timing["total_sec"] = round(time.monotonic() - t_start, 3)
            return _write_outputs(cases, metrics_summary, timing, memory)

        sq = _compute_window_sq_losses(preds, ds["p_true"], ds["pi_true"])
        regimes = ds["regimes"]

        pooled_scores = {}
        for m in METRIC_NAMES:
            val = float(np.sqrt(np.mean(sq[m])))
            lim = POOLED_LIMITS[m]
            headroom_pct = (1.0 - val / lim) * 100.0
            pooled_scores[m] = {"value": val, "limit": lim, "headroom_pct": round(headroom_pct, 2)}
            add_case(
                "pooled_sla",
                f"pooled_{m}",
                val <= lim,
                f"{val:.6f} <= {lim:.6f} (headroom {headroom_pct:+.2f}%)",
                value=val,
                limit=lim,
            )

        regime_scores = {}
        for g_idx, g_name in enumerate(REGIME_NAMES):
            mask = regimes == g_idx
            regime_scores[g_name] = {}
            for m in METRIC_NAMES:
                val = float(np.sqrt(np.mean(sq[m][mask])))
                lim = REGIME_LIMITS[m]
                headroom_pct = (1.0 - val / lim) * 100.0
                regime_scores[g_name][m] = {
                    "value": val,
                    "limit": lim,
                    "headroom_pct": round(headroom_pct, 2),
                }
                add_case(
                    g_name,
                    f"{g_name}_{m}",
                    val <= lim,
                    f"{val:.6f} <= {lim:.6f} (headroom {headroom_pct:+.2f}%)",
                    value=val,
                    limit=lim,
                )

        metrics_summary["pooled"] = pooled_scores
        metrics_summary["regimes"] = regime_scores
        metrics_summary["worst_regime"] = {
            m: max(
                ((g_name, regime_scores[g_name][m]["value"]) for g_name in REGIME_NAMES),
                key=lambda kv: kv[1],
            )
            for m in METRIC_NAMES
        }
        timing["total_sec"] = round(time.monotonic() - t_start, 3)
        return _write_outputs(cases, metrics_summary, timing, memory)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
