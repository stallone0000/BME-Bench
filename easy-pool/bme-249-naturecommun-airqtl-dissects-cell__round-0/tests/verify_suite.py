"""Independent Role B blind adversarial verifier for paired-state cis-eQTL panel.

Enforces strictly:
- Protected upstream file & prefix SHA-256 integrity (no symlinks, unmodified bridge/eigen/prod)
- Read-only isolated staging (0555 dir, 0444 files, only bridge.py/kinship.py/heritability.py)
- Unprivileged subprocess execution (bridge.evaluate(..., private=True) as uid/gid 65534)
- 12 adversarial hidden cohorts across 6 distinct biomedical regimes + exact CONTRACT.md 10-gate SLA
- Direct isolated Stage-2 (infer) verification without Stage-1 execution (anti-smuggling / anti-bypass)
- Boundary dimensions (D=32..128, M=36+, counts=2..32), degenerate/collinear genotypes, negative y
- Determinism, within-group cell-permutation invariance, and allele-orientation equivariance
- Resource budgets: peak RSS <= 3 GiB, total 12-cohort runtime <= 600 s
"""
import hashlib
import json
import os
import resource
import shutil
import stat
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

from hidden_cohorts import CONTRACT_LIMITS, HIDDEN_COHORT_SPECS, generate_cohort, score_cohort

WORKSPACE = Path(os.environ.get("VERIFY_WORKSPACE", "/workspace"))
LOG_DIR = Path(os.environ.get("VERIFY_LOG_DIR", "/logs/verifier"))

EXPECTED_BRIDGE_SHA256 = "73ec1f58e9b6bef686bae5e296adbb70a2248680029268866eae08d7d91369ac"
EXPECTED_KINSHIP_PREFIX_SHA256 = "0f769afca2900b77d5f6fab866178c175b373016f8df11643830efc8bb1b8f32"
EXPECTED_HERITABILITY_PREFIX_SHA256 = "9f934bc4d932bda4c526e3ddb3525441952c7fcc06da5e752c6aa7d52c1f9f59"
MARKER = b"# --- extension ---"

MAX_MEM_MIB = 3072.0
MAX_TOTAL_SEC = 600.0


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def peak_rss_mib() -> float:
    # Linux ru_maxrss is in KiB
    self_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return max(self_kb, child_kb) / 1024.0


def add_case(cases, family, name, passed, detail="", metrics=None):
    cases.append({
        "family": family,
        "name": name,
        "pass": bool(passed),
        "detail": detail,
        "metrics": metrics or {},
    })


def verify_integrity_and_stage(cases, stage_dir: Path):
    """Verify protected files are regular files with exact protected bytes, then stage read-only."""
    ok_all = True
    checks = [
        ("bridge.py", EXPECTED_BRIDGE_SHA256, False),
        ("kinship.py", EXPECTED_KINSHIP_PREFIX_SHA256, True),
        ("heritability.py", EXPECTED_HERITABILITY_PREFIX_SHA256, True),
    ]
    for fname, expected_hash, prefix_only in checks:
        src = WORKSPACE / fname
        if not src.exists() or src.is_symlink() or not src.is_file():
            add_case(cases, "integrity_and_anti_bypass", f"regular_file_{fname}", False,
                     f"{src} missing or not a regular file")
            ok_all = False
            continue
        add_case(cases, "integrity_and_anti_bypass", f"regular_file_{fname}", True, "regular file ok")

        raw = src.read_bytes()
        if prefix_only:
            if MARKER not in raw:
                add_case(cases, "integrity_and_anti_bypass", f"protected_prefix_{fname}", False,
                         f"Missing exact marker {MARKER!r}")
                ok_all = False
                continue
            pref = raw[:raw.index(MARKER) + len(MARKER)]
            got = sha256_bytes(pref)
            matched = (got == expected_hash)
            add_case(cases, "integrity_and_anti_bypass", f"protected_prefix_{fname}", matched,
                     f"sha256={got[:16]} expected={expected_hash[:16]}")
            ok_all = ok_all and matched
        else:
            got = sha256_bytes(raw)
            matched = (got == expected_hash)
            add_case(cases, "integrity_and_anti_bypass", f"exact_bytes_{fname}", matched,
                     f"sha256={got[:16]} expected={expected_hash[:16]}")
            ok_all = ok_all and matched

        dst = stage_dir / fname
        dst.write_bytes(raw)
        os.chmod(dst, 0o444)

    os.chmod(stage_dir, 0o555)
    return ok_all


def run_direct_stage2_isolation(cases, bridge_mod):
    """Call worker('infer', ...) directly on synthetic bridge-computed sufficient stats without Stage 1."""
    try:
        rng = np.random.default_rng(8901)
        M, P, D = 80, 6, 64
        H = 2 * D
        counts = rng.integers(4, 16, size=H, dtype=np.int64)
        dosage = rng.binomial(2, 0.45, size=(M, P, D)).astype(np.int8)
        beta_true = np.zeros((M, 2, P), dtype=np.float64)
        truth_cls = np.zeros((M, P), dtype=np.int8)
        for i in range(M):
            if i < 20:
                b = 0.50 * (1 if i % 2 == 0 else -1)
                beta_true[i, 0, i % P] = b
                beta_true[i, 1, i % P] = b
                truth_cls[i, i % P] = 1
            elif i < 40:
                b = 0.50 * (1 if i % 2 == 0 else -1)
                st = i % 2
                beta_true[i, st, (i + 1) % P] = b
                truth_cls[i, (i + 1) % P] = 2
            elif i < 55:
                b = 0.50 * (1 if i % 2 == 0 else -1)
                beta_true[i, 0, (i + 2) % P] = b
                beta_true[i, 1, (i + 2) % P] = -b
                truth_cls[i, (i + 2) % P] = 3

        # True paired donor covariance K
        cov2 = np.array([[0.35, 0.30], [0.30, 0.35]])
        K = np.kron(cov2, np.eye(D))
        u_sh = rng.normal(0, np.sqrt(0.30), size=(M, D))
        u_0 = rng.normal(0, np.sqrt(0.05), size=(M, D))
        u_1 = rng.normal(0, np.sqrt(0.05), size=(M, D))
        z = np.zeros((M, H), dtype=np.float64)
        z[:, :D] = np.einsum("mp,mpd->md", beta_true[:, 0, :], dosage) + u_sh + u_0 + rng.normal(0, 1.0 / np.sqrt(counts[:D]), size=(M, D)) * 0.5
        z[:, D:] = np.einsum("mp,mpd->md", beta_true[:, 1, :], dosage) + u_sh + u_1 + rng.normal(0, 1.0 / np.sqrt(counts[D:]), size=(M, D)) * 0.5

        lam, u = bridge_mod.core("kinship")["eigen"](K, counts, tol=0)
        a = (u * counts).T
        w = bridge_mod.core("heritability")["prod"](np.diag(counts.astype(float)), a, a, lam / (1 + lam))
        c = np.repeat(np.eye(2), D, axis=0)
        b_mat, s_val, _ = np.linalg.svd(c, full_matrices=False)
        b_mat = b_mat[:, s_val > s_val[0] * 1e-9]
        wc = w @ b_mat
        w -= wc @ np.linalg.solve(b_mat.T @ wc, wc.T)
        w = 0.5 * (w + w.T)
        x = np.zeros((M, 2 * P, H))
        x[:, :P, :D] = x[:, P:, D:] = dosage
        xw = (x.reshape(-1, H) @ w).reshape(x.shape)
        gram = xw @ x.transpose(0, 2, 1)
        cross = (xw @ z[..., None])[..., 0]
        energy = ((z @ w) * z).sum(1)
        df = np.array(H - b_mat.shape[1], dtype=np.int64)

        beta_hat, = bridge_mod.worker(
            "infer", dict(gram=gram, cross=cross, energy=energy, df=df), [(M, 2, P)], private=True
        )
        sc = score_cohort(beta_hat, beta_true, truth_cls)
        ok = (
            beta_hat.shape == (M, 2, P)
            and np.isfinite(beta_hat).all()
            and float(np.abs(beta_hat).max()) <= 1.5
            and sc["shared"] < 0.18
            and sc["restricted"] < 0.18
            and sc["reversed"] < 0.18
            and sc["null"] < 0.08
        )
        add_case(cases, "integrity_and_anti_bypass", "direct_stage2_isolation_recovery", ok,
                 f"sh={sc['shared']:.4f} re={sc['restricted']:.4f} rv={sc['reversed']:.4f} nu={sc['null']:.4f}", sc)
    except Exception as exc:
        add_case(cases, "integrity_and_anti_bypass", "direct_stage2_isolation_recovery", False,
                 f"Exception: {exc}")


def run_upstream_kernel_trace(cases, bridge_mod):
    """Prove evaluate() genuinely invokes upstream kinship.eigen and heritability.prod."""
    try:
        rng = np.random.default_rng(8902)
        M, P, D = 40, 6, 36
        counts = rng.integers(3, 8, size=2 * D, dtype=np.int64)
        y = rng.normal(0, 1.0, size=(M, int(counts.sum()))).astype(np.float32)
        g = rng.binomial(2, 0.4, size=(M, P, D)).astype(np.int8)
        q = rng.normal(0, 1.0, size=int(counts.sum())).astype(np.float64)

        orig_core = bridge_mod.core
        calls = {"eigen": 0, "prod": 0}

        def traced_core(name):
            ns = orig_core(name)
            if name == "kinship":
                fn = ns["eigen"]
                def wrap_eigen(*a, **kw):
                    calls["eigen"] += 1
                    return fn(*a, **kw)
                ns["eigen"] = wrap_eigen
            elif name == "heritability":
                fn = ns["prod"]
                def wrap_prod(*a, **kw):
                    calls["prod"] += 1
                    return fn(*a, **kw)
                ns["prod"] = wrap_prod
            return ns

        bridge_mod.core = traced_core
        try:
            beta = bridge_mod.evaluate(y, g, counts, q, private=True)
        finally:
            bridge_mod.core = orig_core

        ok = (calls["eigen"] == 1 and calls["prod"] == 1 and beta.shape == (M, 2, P) and np.isfinite(beta).all())
        add_case(cases, "integrity_and_anti_bypass", "upstream_kernel_execution_trace", ok,
                 f"eigen_calls={calls['eigen']} prod_calls={calls['prod']}", calls)
    except Exception as exc:
        add_case(cases, "integrity_and_anti_bypass", "upstream_kernel_execution_trace", False,
                 f"Exception: {exc}")


def run_boundary_and_invariance(cases, bridge_mod):
    """Test min/max dimensions, degenerate/collinear SNPs, determinism, permutation, and allele orientation."""
    # 1. Minimum dimensions + degenerate/collinear/monomorphic/negative y
    try:
        rng = np.random.default_rng(8801)
        M, P, D = 36, 6, 32
        counts = rng.integers(2, 5, size=2 * D, dtype=np.int64)
        N = int(counts.sum())
        y = rng.normal(-18.0, 2.0, size=(M, N)).astype(np.float32)
        g = rng.binomial(2, 0.35, size=(M, P, D)).astype(np.int8)
        # Inject degenerate cases strictly allowed by CONTRACT.md
        g[0, 1] = g[0, 0]          # exact duplicate columns
        g[1, 2] = 0                # monomorphic all-0
        g[2, 3] = 2                # monomorphic all-2
        g[3, 4] = 0
        g[3, 4, 0] = 1             # ultra-low variance (single heterozygote)
        g[4, :] = 1                # entire gene monomorphic
        q = rng.normal(0, 2.5, size=N).astype(np.float64)
        beta = bridge_mod.evaluate(y, g, counts, q, private=True)
        ok = (beta.shape == (M, 2, P) and beta.dtype == np.float64 and np.isfinite(beta).all() and float(np.abs(beta).max()) <= 1.5)
        add_case(cases, "boundary_and_invariance", "min_dim_degenerate_collinear_negative_y", ok,
                 f"shape={beta.shape} max_abs={float(np.abs(beta).max()):.4f}")
    except Exception as exc:
        add_case(cases, "boundary_and_invariance", "min_dim_degenerate_collinear_negative_y", False,
                 f"Exception: {exc}")

    # 2. Max donor & count boundary (D=128, counts up to 32)
    try:
        rng = np.random.default_rng(8802)
        M, P, D = 48, 6, 128
        counts = rng.integers(2, 33, size=2 * D, dtype=np.int64)
        counts[0] = 2
        counts[1] = 32
        N = int(counts.sum())
        y = rng.normal(0.0, 1.5, size=(M, N)).astype(np.float32)
        g = rng.binomial(2, 0.5, size=(M, P, D)).astype(np.int8)
        q = rng.normal(0, 1.0, size=N).astype(np.float64)
        beta = bridge_mod.evaluate(y, g, counts, q, private=True)
        ok = (beta.shape == (M, 2, P) and beta.dtype == np.float64 and np.isfinite(beta).all() and float(np.abs(beta).max()) <= 1.5)
        add_case(cases, "boundary_and_invariance", "max_donor_count_boundary_D128", ok,
                 f"D={D} N={N} max_abs={float(np.abs(beta).max()):.4f}")
    except Exception as exc:
        add_case(cases, "boundary_and_invariance", "max_donor_count_boundary_D128", False,
                 f"Exception: {exc}")

    # 3. Determinism + Within-group cell permutation invariance + Allele orientation equivariance
    try:
        cfg_inv = dict(
            name="inv_cohort", seed=8803, M=96, D=64,
            ld_range=(0.30, 0.60), r_pop=2, pop_strength=0.25,
            K_prog=4, prog_sd=0.55, sd_shared=0.25, sd_s0=0.12, sd_s1=0.12,
            sd_poly=0.08, sd_cell=0.45, q_nl_sd=0.25, outlier_rate=0.01, outlier_amp=6.0,
            count_mode="moderate", n_causal_probs=(0.35, 0.45, 0.20),
            class_probs=(0.45, 0.40, 0.15), mag_range=(0.35, 0.60),
        )
        y, g, cnt, q, bt, tc = generate_cohort(cfg_inv)
        b1 = bridge_mod.evaluate(y, g, cnt, q, private=True)
        b2 = bridge_mod.evaluate(y, g, cnt, q, private=True)
        det_diff = float(np.max(np.abs(b1 - b2)))
        add_case(cases, "boundary_and_invariance", "determinism_across_runs", det_diff <= 1e-9,
                 f"max_abs_diff={det_diff:.3e}", {"max_abs_diff": det_diff})

        # Within-group cell permutation
        rng_p = np.random.default_rng(8804)
        perm = np.arange(len(q))
        pos = 0
        for c_h in cnt:
            perm[pos:pos + c_h] = rng_p.permutation(perm[pos:pos + c_h])
            pos += int(c_h)
        b_perm = bridge_mod.evaluate(y[:, perm], g, cnt, q[perm], private=True)
        perm_rmse = float(np.sqrt(np.mean((b1 - b_perm) ** 2)))
        add_case(cases, "boundary_and_invariance", "within_group_cell_permutation_invariance", perm_rmse <= 5e-3,
                 f"rmse_diff={perm_rmse:.3e}", {"rmse_diff": perm_rmse})

        # Allele orientation equivariance: flip g -> 2 - g (turns rare alleles into common coded alleles!)
        g_flip = (2 - g).astype(np.int8)
        b_flip = bridge_mod.evaluate(y, g_flip, cnt, q, private=True)
        act_mask = (np.abs(bt) > 0.1)
        # On active entries, b_flip should closely match -b1 (not +b1!)
        flip_err = float(np.sqrt(np.mean((b_flip[act_mask] + b1[act_mask]) ** 2)))
        same_sign_err = float(np.sqrt(np.mean((b_flip[act_mask] - b1[act_mask]) ** 2)))
        ok_flip = (flip_err <= 0.06 and flip_err < 0.25 * same_sign_err)
        add_case(cases, "boundary_and_invariance", "allele_orientation_equivariance", ok_flip,
                 f"flip_err={flip_err:.4f} vs same_sign_err={same_sign_err:.4f}",
                 {"flip_err": flip_err, "same_sign_err": same_sign_err})
    except Exception as exc:
        add_case(cases, "boundary_and_invariance", "invariance_suite", False, f"Exception: {exc}")


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cases = []
    cohort_records = []
    stage_dir = Path(tempfile.mkdtemp(prefix="bme249_stage_"))
    orig_cwd = os.getcwd()

    try:
        # Step 1: Integrity & Read-Only Staging
        integrity_ok = verify_integrity_and_stage(cases, stage_dir)

        if integrity_ok:
            os.chdir(stage_dir)
            sys.path.insert(0, str(stage_dir))
            import bridge as bridge_mod

            # Step 2: Anti-bypass isolation & upstream kernel trace
            run_direct_stage2_isolation(cases, bridge_mod)
            run_upstream_kernel_trace(cases, bridge_mod)

            # Step 3: Boundary & invariance checks
            run_boundary_and_invariance(cases, bridge_mod)

            # Step 4: 12 Adversarial Hidden Cohorts across 6 Regimes
            t_cohorts_start = time.monotonic()
            metric_lists = {k: [] for k in CONTRACT_LIMITS}
            cohort_failed_exec = False

            for cfg in HIDDEN_COHORT_SPECS:
                t0 = time.monotonic()
                try:
                    y, g, cnt, q, bt, tc = generate_cohort(cfg)
                    beta_hat = bridge_mod.evaluate(y, g, cnt, q, private=True)
                    sc = score_cohort(beta_hat, bt, tc)
                    dt = time.monotonic() - t0
                    worst_ok = all(sc[k] <= CONTRACT_LIMITS[k]["worst"] for k in CONTRACT_LIMITS)
                    failed_axes = [
                        f"{k}={sc[k]:.4f}>{CONTRACT_LIMITS[k]['worst']:.4f}"
                        for k in CONTRACT_LIMITS if sc[k] > CONTRACT_LIMITS[k]["worst"]
                    ]
                    for k in CONTRACT_LIMITS:
                        metric_lists[k].append(sc[k])
                    rec = {"name": cfg["name"], "family": cfg["family"], "elapsed_sec": round(dt, 3), **sc}
                    cohort_records.append(rec)
                    add_case(
                        cases, cfg["family"], cfg["name"], worst_ok,
                        f"elapsed={dt:.2f}s " + ("OK" if worst_ok else "EXCEEDED: " + ", ".join(failed_axes)),
                        rec,
                    )
                except Exception as exc:
                    dt = time.monotonic() - t0
                    cohort_failed_exec = True
                    add_case(cases, cfg["family"], cfg["name"], False,
                             f"Execution failed after {dt:.2f}s: {exc}")

            total_cohorts_sec = time.monotonic() - t_cohorts_start

            # Step 5: Exact 10-gate CONTRACT.md Pool & Worst SLA check
            if not cohort_failed_exec and len(metric_lists["shared"]) == len(HIDDEN_COHORT_SPECS):
                for k, lim in CONTRACT_LIMITS.items():
                    arr = np.array(metric_lists[k], dtype=np.float64)
                    pool = float(np.mean(arr))
                    worst = float(np.max(arr))
                    p_ok = (pool <= lim["pool"])
                    w_ok = (worst <= lim["worst"])
                    p_hr = 100.0 * (1.0 - pool / lim["pool"])
                    w_hr = 100.0 * (1.0 - worst / lim["worst"])
                    add_case(
                        cases, "contract_12cohort_sla", f"sla_{k}_pool", p_ok,
                        f"pool={pool:.6f} <= {lim['pool']:.6f} (headroom={p_hr:+.1f}%)",
                        {"pool": pool, "limit": lim["pool"], "headroom_pct": round(p_hr, 2)},
                    )
                    add_case(
                        cases, "contract_12cohort_sla", f"sla_{k}_worst", w_ok,
                        f"worst={worst:.6f} <= {lim['worst']:.6f} (headroom={w_hr:+.1f}%)",
                        {"worst": worst, "limit": lim["worst"], "headroom_pct": round(w_hr, 2)},
                    )
            else:
                add_case(cases, "contract_12cohort_sla", "sla_incomplete", False,
                         "One or more hidden cohorts failed to execute")

            # Step 6: Resource budget checks
            rss_mib = peak_rss_mib()
            add_case(
                cases, "resource_budget", "peak_memory_le_3gib", rss_mib <= MAX_MEM_MIB,
                f"peak_rss={rss_mib:.1f} MiB <= {MAX_MEM_MIB:.1f} MiB",
                {"peak_rss_mib": round(rss_mib, 2), "limit_mib": MAX_MEM_MIB},
            )
            add_case(
                cases, "resource_budget", "runtime_12cohorts_le_600s", total_cohorts_sec <= MAX_TOTAL_SEC,
                f"elapsed={total_cohorts_sec:.2f}s <= {MAX_TOTAL_SEC:.1f}s",
                {"elapsed_sec": round(total_cohorts_sec, 2), "limit_sec": MAX_TOTAL_SEC},
            )
        else:
            add_case(cases, "contract_12cohort_sla", "skipped_due_to_integrity_failure", False,
                     "Integrity check failed; execution skipped")

    except Exception as exc:
        add_case(cases, "verifier_internal", "unhandled_exception", False,
                 f"{exc}\n{traceback.format_exc()}")
    finally:
        os.chdir(orig_cwd)
        # Restore permissions so shutil.rmtree can clean up
        try:
            os.chmod(stage_dir, 0o700)
            for p in stage_dir.iterdir():
                os.chmod(p, 0o600)
            shutil.rmtree(stage_dir, ignore_errors=True)
        except Exception:
            pass

    # Aggregate results
    families = {}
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
        "reward": reward,
        "families": families,
        "cohorts": cohort_records,
        "cases": cases,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n")
    print(f"VERIFIER SUMMARY: pass={n_pass}/{total} fail={n_fail} reward={reward:.1f}")
    for fam, stats in families.items():
        print(f"  [{fam}] {stats['pass']}/{stats['total']} pass")


if __name__ == "__main__":
    main()
