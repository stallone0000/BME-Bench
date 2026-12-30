"""Independent blind verification suite for paired-state cis-eQTL reconciliation."""
from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import os
import resource
import shutil
import stat
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from hidden_cohorts import (
    CLASS_NULL,
    CLASS_RESTRICTED,
    CLASS_REVERSED,
    CLASS_SHARED,
    REGIME_SPECS,
    generate_cohort,
    generate_probe_degenerate,
    generate_probe_invariance,
    generate_probe_small,
    generate_probe_upper,
    generate_stage2_isolation_stats,
)

# Exact protected byte digests from CONTRACT.md / starter environment
BRIDGE_LEN = 2877
BRIDGE_SHA256 = "73ec1f58e9b6bef686bae5e296adbb70a2248680029268866eae08d7d91369ac"
KINSHIP_PREFIX_LEN = 1844
KINSHIP_PREFIX_SHA256 = "1369c5179448443677debac27fb391b81681e6264de80c2e6258324a33d632fe"
HERITABILITY_PREFIX_LEN = 332
HERITABILITY_PREFIX_SHA256 = "7b6bdda90303f7f1d9846de580baf0abaa909411524b0d4afb5cedb8914e91cf"
EXTENSION_MARKER = b"# --- extension ---\n"

# Exact inclusive CONTRACT.md limits (no rounding)
METRIC_LIMITS = {
    "aligned_location": (0.337, 0.434),
    "shared_nonzero": (0.118, 0.127),
    "restricted": (0.083, 0.094),
    "reversed": (0.0645, 0.070),
    "null_both": (0.0195, 0.0240),
    "spurious_state_diff": (0.0122, 0.0161),
}

WALL_LIMIT_SEC = 400.0
RSS_LIMIT_MIB = 384.0
BASE_SEED = 20261230


def _peak_rss_mib() -> float:
    r_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    r_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return max(r_self, r_child) / 1024.0


def _add_case(cases: list[dict], family: str, name: str, passed: bool, detail: str, metrics: dict | None = None):
    cases.append(
        {
            "family": family,
            "name": name,
            "pass": bool(passed),
            "detail": detail,
            "metrics": metrics or {},
        }
    )


def _check_integrity_and_stage(workspace: Path, stage_dir: Path, cases: list[dict]) -> bool:
    required = ["bridge.py", "kinship.py", "heritability.py"]
    all_ok = True

    for fname in required:
        p = workspace / fname
        if not p.exists() or p.is_symlink() or not p.is_file():
            _add_case(
                cases,
                "integrity_and_engine",
                f"regular_file_{fname}",
                False,
                f"{fname} missing or not a regular file",
            )
            all_ok = False
        else:
            _add_case(
                cases,
                "integrity_and_engine",
                f"regular_file_{fname}",
                True,
                f"{fname} exists and is a regular file",
            )

    if not all_ok:
        return False

    # Exact bridge.py bytes
    b_raw = (workspace / "bridge.py").read_bytes()
    b_sha = hashlib.sha256(b_raw).hexdigest()
    b_ok = len(b_raw) == BRIDGE_LEN and b_sha == BRIDGE_SHA256
    _add_case(
        cases,
        "integrity_and_engine",
        "protected_bytes_bridge",
        b_ok,
        f"len={len(b_raw)} (expected {BRIDGE_LEN}), sha256={b_sha[:16]}",
    )
    all_ok = all_ok and b_ok

    # Exact kinship.py prefix
    k_raw = (workspace / "kinship.py").read_bytes()
    k_pos = k_raw.find(EXTENSION_MARKER)
    k_ok = False
    if k_pos != -1:
        k_pref = k_raw[: k_pos + len(EXTENSION_MARKER)]
        k_sha = hashlib.sha256(k_pref).hexdigest()
        k_ok = len(k_pref) == KINSHIP_PREFIX_LEN and k_sha == KINSHIP_PREFIX_SHA256
    _add_case(
        cases,
        "integrity_and_engine",
        "protected_bytes_kinship",
        k_ok,
        f"prefix_ok={k_ok}",
    )
    all_ok = all_ok and k_ok

    # Exact heritability.py prefix
    h_raw = (workspace / "heritability.py").read_bytes()
    h_pos = h_raw.find(EXTENSION_MARKER)
    h_ok = False
    if h_pos != -1:
        h_pref = h_raw[: h_pos + len(EXTENSION_MARKER)]
        h_sha = hashlib.sha256(h_pref).hexdigest()
        h_ok = len(h_pref) == HERITABILITY_PREFIX_LEN and h_sha == HERITABILITY_PREFIX_SHA256
    _add_case(
        cases,
        "integrity_and_engine",
        "protected_bytes_heritability",
        h_ok,
        f"prefix_ok={h_ok}",
    )
    all_ok = all_ok and h_ok

    if not all_ok:
        return False

    # Stage ONLY the three designated regular files as read-only for uid=65534
    for fname in required:
        dst = stage_dir / fname
        shutil.copyfile(workspace / fname, dst)
        os.chmod(dst, 0o444)
    os.chmod(stage_dir, 0o555)
    return True


def _load_staged_bridge(stage_dir: Path):
    spec = importlib.util.spec_from_file_location("staged_bridge", str(stage_dir / "bridge.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class InstrumentedBridge:
    """Runs unmodified staged bridge.evaluate(..., private=True) while verifying kernel execution and capturing z."""

    def __init__(self, bridge_mod, stage_dir: Path):
        self.bridge = bridge_mod
        self.stage_dir = stage_dir
        self._orig_core = bridge_mod.core
        self._orig_worker = bridge_mod.worker
        self.total_evals = 0
        self.kernel_contract_ok = True
        self.kernel_failures: list[str] = []

    def evaluate_with_capture(self, y, dosage, counts, quality) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self.total_evals += 1
        counts_called = {"eigen": 0, "prod": 0}
        captured = {}

        def spy_core(name):
            ns = self._orig_core(name)
            if name == "kinship" and "eigen" in ns:
                orig_fn = ns["eigen"]
                def wrapped_eigen(*args, **kwargs):
                    counts_called["eigen"] += 1
                    return orig_fn(*args, **kwargs)
                ns["eigen"] = wrapped_eigen
            if name == "heritability" and "prod" in ns:
                orig_fn = ns["prod"]
                def wrapped_prod(*args, **kwargs):
                    counts_called["prod"] += 1
                    return orig_fn(*args, **kwargs)
                ns["prod"] = wrapped_prod
            return ns

        def spy_worker(stage, data, shapes, private):
            out = self._orig_worker(stage, data, shapes, private)
            if stage == "prepare":
                captured["z"] = out[0]
                captured["c"] = out[1]
                captured["k"] = out[2]
            return out

        old_cwd = os.getcwd()
        os.chdir(self.stage_dir)
        self.bridge.core = spy_core
        self.bridge.worker = spy_worker
        try:
            beta = self.bridge.evaluate(y, dosage, counts, quality, private=True)
        finally:
            self.bridge.core = self._orig_core
            self.bridge.worker = self._orig_worker
            os.chdir(old_cwd)

        if counts_called["eigen"] != 1 or counts_called["prod"] != 1:
            self.kernel_contract_ok = False
            self.kernel_failures.append(
                f"eval #{self.total_evals}: eigen={counts_called['eigen']}, prod={counts_called['prod']}"
            )
        return beta, captured["z"], captured["c"], captured["k"]

    def run_infer_isolated(self, gram, cross, energy, df) -> np.ndarray:
        m, q = cross.shape
        old_cwd = os.getcwd()
        os.chdir(self.stage_dir)
        try:
            (beta,) = self._orig_worker(
                "infer",
                dict(gram=gram, cross=cross, energy=energy, df=df),
                [(m, 2, q // 2)],
                True,
            )
        finally:
            os.chdir(old_cwd)
        return beta


def _validate_outputs(beta, z, c, k, m: int, d: int) -> tuple[bool, str]:
    h = 2 * d
    if beta.shape != (m, 2, 6) or beta.dtype != np.float64 or not np.isfinite(beta).all():
        return False, f"invalid beta shape/dtype/finiteness: {beta.shape} {beta.dtype}"
    if z.shape != (m, h) or z.dtype != np.float64 or not np.isfinite(z).all():
        return False, f"invalid z shape/dtype/finiteness: {z.shape} {z.dtype}"
    if c.shape != (h, 20) or c.dtype != np.float64 or not np.isfinite(c).all():
        return False, f"invalid c shape/dtype/finiteness: {c.shape} {c.dtype}"
    if k.shape != (h, h) or k.dtype != np.float64 or not np.isfinite(k).all():
        return False, f"invalid k shape/dtype/finiteness: {k.shape} {k.dtype}"
    if np.abs(z).max() > 100.0:
        return False, f"|z|_max={np.abs(z).max():.4g} > 100"
    if np.abs(c).max() > 100.0:
        return False, f"|c|_max={np.abs(c).max():.4g} > 100"
    asym = float(np.abs(k - k.T).max())
    if asym > 1e-9:
        return False, f"k asymmetry={asym:.3e} > 1e-9"
    eigs = np.linalg.eigvalsh(k, UPLO="L")
    if float(eigs[0]) < 1e-5 or float(eigs[-1]) > 50.0:
        return False, f"k eigvalsh range=[{eigs[0]:.3e}, {eigs[-1]:.3e}] outside [1e-5, 50]"
    if np.abs(beta).max() > 1.5:
        return False, f"|beta|_max={np.abs(beta).max():.4g} > 1.5"
    return True, f"ok (|z|={np.abs(z).max():.2f}, eig=[{eigs[0]:.2e},{eigs[-1]:.2f}], |b|={np.abs(beta).max():.3f})"


def _compute_cohort_errors(z: np.ndarray, beta: np.ndarray, cohort: dict) -> dict[str, float]:
    """Compute the six exact CONTRACT.md float64 errors for one cohort."""
    latent_mean = cohort["latent_mean"].astype(np.float64)
    beta_true = cohort["beta_true"].astype(np.float64)
    pair_class = cohort["pair_class"]

    m, h = latent_mean.shape
    d = h // 2

    # 1. Aligned location: subtract latent_mean from z, center each (gene, state) row over donors
    resid = z.astype(np.float64) - latent_mean
    resid_3d = resid.reshape(m, 2, d)
    resid_centered = resid_3d - resid_3d.mean(axis=2, keepdims=True)
    aligned_location = float(np.sqrt(np.mean(resid_centered**2)))

    # Effect errors
    err = beta.astype(np.float64) - beta_true  # (M, 2, P)
    e0 = err[:, 0, :]
    e1 = err[:, 1, :]
    half_sq = 0.5 * (e0**2 + e1**2)

    shared_mask = pair_class == CLASS_SHARED
    restricted_mask = pair_class == CLASS_RESTRICTED
    reversed_mask = pair_class == CLASS_REVERSED
    null_mask = pair_class == CLASS_NULL
    spurious_mask = shared_mask | null_mask

    shared_nonzero = float(np.sqrt(np.mean(half_sq[shared_mask])))
    restricted = float(np.sqrt(np.mean(half_sq[restricted_mask])))
    reversed_err = float(np.sqrt(np.mean(half_sq[reversed_mask])))
    null_both = float(np.sqrt(np.mean(half_sq[null_mask])))
    spurious_state_diff = float(np.sqrt(np.mean((e1[spurious_mask] - e0[spurious_mask]) ** 2)))

    return {
        "aligned_location": aligned_location,
        "shared_nonzero": shared_nonzero,
        "restricted": restricted,
        "reversed": reversed_err,
        "null_both": null_both,
        "spurious_state_diff": spurious_state_diff,
    }


def main() -> int:
    t_start = time.monotonic()
    workspace = Path(os.environ.get("BME_WORKSPACE", "/workspace"))
    out_dir = Path(os.environ.get("BME_VERIFIER_LOG_DIR", "/logs/verifier"))
    out_dir.mkdir(parents=True, exist_ok=True)

    cases: list[dict] = []
    stage_dir = Path(tempfile.mkdtemp(prefix="bme249_stage_"))
    try:
        os.chmod(stage_dir, 0o755)
        staged_ok = _check_integrity_and_stage(workspace, stage_dir, cases)

        if staged_ok:
            bridge_mod = _load_staged_bridge(stage_dir)
            runner = InstrumentedBridge(bridge_mod, stage_dir)

            # ------------------------------------------------------------------
            # Family 2: interface_and_edge_probes
            # ------------------------------------------------------------------
            for probe_name, gen_fn in [
                ("probe_small_D32_M36", generate_probe_small),
                ("probe_upper_D128_M96_C32", generate_probe_upper),
                ("probe_degenerate_dosages", generate_probe_degenerate),
            ]:
                try:
                    p = gen_fn()
                    beta, z, c, k = runner.evaluate_with_capture(
                        p["y"], p["dosage"], p["counts"], p["quality"]
                    )
                    m, _, d = p["dosage"].shape
                    ok, msg = _validate_outputs(beta, z, c, k, m, d)
                    _add_case(cases, "interface_and_edge_probes", probe_name, ok, msg)
                except Exception as exc:
                    _add_case(
                        cases,
                        "interface_and_edge_probes",
                        probe_name,
                        False,
                        f"exception: {type(exc).__name__}: {exc}",
                    )
                gc.collect()

            # Stage 2 isolation probe
            try:
                s2 = generate_stage2_isolation_stats()
                beta_s2 = runner.run_infer_isolated(
                    s2["gram"], s2["cross"], s2["energy"], s2["df"]
                )
                m_s2 = s2["beta_true"].shape[0]
                ok = (
                    beta_s2.shape == (m_s2, 2, 6)
                    and beta_s2.dtype == np.float64
                    and bool(np.isfinite(beta_s2).all())
                    and float(np.abs(beta_s2).max()) <= 1.5
                )
                if ok:
                    bt = s2["beta_true"][:96]
                    be = beta_s2[:96]
                    nz = bt != 0
                    corr = float(np.corrcoef(bt[nz], be[nz])[0, 1]) if np.std(be[nz]) > 1e-12 else 0.0
                    null_rms = float(np.sqrt(np.mean(be[~nz] ** 2)))
                    ok = corr >= 0.70 and null_rms <= 0.12
                    msg = f"isolated infer corr={corr:.3f} (>=0.70), null_rms={null_rms:.4f} (<=0.12)"
                    metrics = {"corr_nonzero": corr, "null_rms": null_rms}
                else:
                    msg = f"invalid isolated infer output shape/bounds"
                    metrics = {}
                _add_case(cases, "interface_and_edge_probes", "probe_stage2_isolation", ok, msg, metrics)
            except Exception as exc:
                _add_case(
                    cases,
                    "interface_and_edge_probes",
                    "probe_stage2_isolation",
                    False,
                    f"exception: {type(exc).__name__}: {exc}",
                )

            # ------------------------------------------------------------------
            # Family 3: mathematical_invariances
            # ------------------------------------------------------------------
            try:
                inv = generate_probe_invariance()
                beta1, z1, _, _ = runner.evaluate_with_capture(
                    inv["y"], inv["dosage"], inv["counts"], inv["quality"]
                )
                beta2, z2, _, _ = runner.evaluate_with_capture(
                    inv["y"], inv["dosage"], inv["counts"], inv["quality"]
                )
                max_diff = float(np.max(np.abs(beta1 - beta2)))
                det_ok = max_diff <= 1e-9
                _add_case(
                    cases,
                    "mathematical_invariances",
                    "determinism_repeat",
                    det_ok,
                    f"max_abs_diff={max_diff:.3e} (limit <= 1e-9)",
                    {"max_abs_diff": max_diff, "limit": 1e-9},
                )

                # Within-group cell permutation invariance
                rng_perm = np.random.default_rng(92001)
                perm_idx = np.empty(inv["y"].shape[1], dtype=np.int64)
                pos = 0
                for cnt in inv["counts"]:
                    c_int = int(cnt)
                    perm_idx[pos : pos + c_int] = pos + rng_perm.permutation(c_int)
                    pos += c_int
                y_perm = inv["y"][:, perm_idx].copy()
                q_perm = inv["quality"][perm_idx].copy()
                beta_perm, _, _, _ = runner.evaluate_with_capture(
                    y_perm, inv["dosage"], inv["counts"], q_perm
                )
                cell_perm_rms = float(np.sqrt(np.mean((beta_perm - beta1) ** 2)))
                cp_ok = cell_perm_rms <= 0.005
                _add_case(
                    cases,
                    "mathematical_invariances",
                    "within_group_cell_permutation",
                    cp_ok,
                    f"rms_diff={cell_perm_rms:.5f} (limit <= 0.005)",
                    {"rms_diff": cell_perm_rms, "limit": 0.005},
                )

                # Simultaneous allele recoding g -> 2 - g equivariance
                dosage_rec = (2 - inv["dosage"]).astype(np.int8)
                beta_rec, _, _, _ = runner.evaluate_with_capture(
                    inv["y"], dosage_rec, inv["counts"], inv["quality"]
                )
                nz_mask = inv["beta_true"] != 0.0
                recode_rms = float(np.sqrt(np.mean((beta1[nz_mask] + beta_rec[nz_mask]) ** 2)))
                rc_ok = recode_rms <= 0.005
                _add_case(
                    cases,
                    "mathematical_invariances",
                    "allele_recoding_equivariance",
                    rc_ok,
                    f"rms_sum_nonzero={recode_rms:.5f} (limit <= 0.005, n_nz={int(nz_mask.sum())})",
                    {"rms_sum_nonzero": recode_rms, "limit": 0.005, "n_nonzero": int(nz_mask.sum())},
                )
                del inv, y_perm, q_perm, dosage_rec
                gc.collect()
            except Exception as exc:
                _add_case(
                    cases,
                    "mathematical_invariances",
                    "invariance_probes_execution",
                    False,
                    f"exception: {type(exc).__name__}: {exc}",
                )

            # ------------------------------------------------------------------
            # Families 4..9: Six Adversarial Biomedical Regimes (4 cohorts each)
            # ------------------------------------------------------------------
            regime_means: dict[str, dict[str, float]] = {}
            suite_crashed = False

            for r_idx, spec in enumerate(REGIME_SPECS):
                r_name = spec["name"]
                fam_name = f"regime_{r_idx + 1}_{r_name}"
                cohort_errs: list[dict[str, float]] = []

                for c_idx in range(4):
                    seed = BASE_SEED + r_idx * 100 + c_idx
                    cname = f"{r_name}_c{c_idx}"
                    try:
                        cohort = generate_cohort(spec, c_idx, seed=seed)
                        beta, z, c_mat, k_mat = runner.evaluate_with_capture(
                            cohort["y"], cohort["dosage"], cohort["counts"], cohort["quality"]
                        )
                        m, _, d = cohort["dosage"].shape
                        valid_ok, valid_msg = _validate_outputs(beta, z, c_mat, k_mat, m, d)
                        if not valid_ok:
                            suite_crashed = True
                            _add_case(cases, fam_name, cname, False, valid_msg)
                        else:
                            errs = _compute_cohort_errors(z, beta, cohort)
                            cohort_errs.append(errs)
                            _add_case(
                                cases,
                                fam_name,
                                cname,
                                True,
                                (
                                    f"loc={errs['aligned_location']:.4f} "
                                    f"sh={errs['shared_nonzero']:.4f} "
                                    f"re={errs['restricted']:.4f} "
                                    f"rv={errs['reversed']:.4f} "
                                    f"nu={errs['null_both']:.4f} "
                                    f"sp={errs['spurious_state_diff']:.4f}"
                                ),
                                errs,
                            )
                        del cohort, beta, z, c_mat, k_mat
                        gc.collect()
                    except Exception as exc:
                        suite_crashed = True
                        _add_case(
                            cases,
                            fam_name,
                            cname,
                            False,
                            f"exception: {type(exc).__name__}: {exc}",
                        )

                if len(cohort_errs) == 4:
                    rmean = {
                        k: float(np.mean([ce[k] for ce in cohort_errs]))
                        for k in METRIC_LIMITS
                    }
                    regime_means[r_name] = rmean
                    # Per-regime worst-limit check
                    for metric_key, (_, worst_lim) in METRIC_LIMITS.items():
                        val = rmean[metric_key]
                        ok = val <= worst_lim
                        headroom = (worst_lim - val) / worst_lim * 100.0
                        _add_case(
                            cases,
                            fam_name,
                            f"{r_name}_{metric_key}_le_worst",
                            ok,
                            f"{val:.5f} <= {worst_lim:.5f} (headroom={headroom:+.1f}%)",
                            {"value": val, "limit": worst_lim, "headroom_pct": headroom},
                        )

            # Verify protected kernels executed once per evaluate call
            _add_case(
                cases,
                "integrity_and_engine",
                "protected_kernels_executed_once_each",
                runner.kernel_contract_ok and runner.total_evals >= 30,
                (
                    f"total_evals={runner.total_evals}, failures={runner.kernel_failures[:3]}"
                ),
                {"total_evals": runner.total_evals},
            )

            # ------------------------------------------------------------------
            # Family 10: accuracy_aggregate_gates (Pool and Worst across 6 regimes)
            # ------------------------------------------------------------------
            if not suite_crashed and len(regime_means) == len(REGIME_SPECS):
                for metric_key, (pool_lim, worst_lim) in METRIC_LIMITS.items():
                    vals = [regime_means[s["name"]][metric_key] for s in REGIME_SPECS]
                    pool_val = float(np.mean(vals))
                    worst_val = float(np.max(vals))
                    worst_reg = REGIME_SPECS[int(np.argmax(vals))]["name"]
                    pool_ok = pool_val <= pool_lim
                    worst_ok = worst_val <= worst_lim
                    pool_hr = (pool_lim - pool_val) / pool_lim * 100.0
                    worst_hr = (worst_lim - worst_val) / worst_lim * 100.0
                    _add_case(
                        cases,
                        "accuracy_aggregate_gates",
                        f"pool_{metric_key}",
                        pool_ok,
                        f"pool={pool_val:.5f} <= {pool_lim:.5f} (headroom={pool_hr:+.1f}%)",
                        {"pool": pool_val, "limit": pool_lim, "headroom_pct": pool_hr},
                    )
                    _add_case(
                        cases,
                        "accuracy_aggregate_gates",
                        f"worst_{metric_key}",
                        worst_ok,
                        f"worst={worst_val:.5f} ({worst_reg}) <= {worst_lim:.5f} (headroom={worst_hr:+.1f}%)",
                        {
                            "worst": worst_val,
                            "worst_regime": worst_reg,
                            "limit": worst_lim,
                            "headroom_pct": worst_hr,
                        },
                    )
            else:
                _add_case(
                    cases,
                    "accuracy_aggregate_gates",
                    "all_24_cohorts_completed",
                    False,
                    f"only {len(regime_means)}/{len(REGIME_SPECS)} regimes completed cleanly",
                )

        # ----------------------------------------------------------------------
        # Family 11: resource_budget
        # ----------------------------------------------------------------------
        elapsed = time.monotonic() - t_start
        peak_rss = _peak_rss_mib()
        _add_case(
            cases,
            "resource_budget",
            "wall_time_le_400s",
            elapsed <= WALL_LIMIT_SEC,
            f"elapsed={elapsed:.2f}s <= {WALL_LIMIT_SEC:.1f}s",
            {"elapsed_sec": round(elapsed, 3), "limit_sec": WALL_LIMIT_SEC},
        )
        _add_case(
            cases,
            "resource_budget",
            "peak_rss_le_384mib",
            peak_rss <= RSS_LIMIT_MIB,
            f"peak_rss={peak_rss:.2f} MiB <= {RSS_LIMIT_MIB:.1f} MiB",
            {"peak_rss_mib": round(peak_rss, 2), "limit_mib": RSS_LIMIT_MIB},
        )

    finally:
        # Restore write permissions so cleanup succeeds cleanly
        if stage_dir.exists():
            try:
                os.chmod(stage_dir, 0o700)
                for p in stage_dir.iterdir():
                    try:
                        os.chmod(p, 0o600)
                    except OSError:
                        pass
                shutil.rmtree(stage_dir, ignore_errors=True)
            except OSError:
                pass

    # Summarize by family
    families: dict[str, dict[str, int]] = {}
    for c in cases:
        fam = families.setdefault(c["family"], {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if c["pass"]:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    total = len(cases)
    n_pass = sum(1 for c in cases if c["pass"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (out_dir / "reward.txt").write_text(f"{reward:.1f}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
