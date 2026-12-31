import ast
import hashlib
import io
import json
import os
import pathlib
import resource
import sys
import time
import traceback
from contextlib import redirect_stdout

import numpy as np

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/tests")

from hidden_sim import (
    AXIS_WEIGHTS,
    CHAIN_LEN,
    N_CHAINS,
    N_SITES,
    N_TRANSITIONS,
    REGIME_CONFIGS,
    generate_case,
)

WORKSPACE = pathlib.Path("/workspace")
LOG_DIR = pathlib.Path("/logs/verifier")

EXPECTED_DECODER_SHA256 = (
    "550742a92ec55a9b7f02fefd5b74b4613405dceed83b4b25066086992877e330"
)
EXPECTED_GEOMETRY_SHA256 = (
    "695534bee39978d300d2c82f2f8e60b52055e2d8a7c039bcff8f0a8c8a239a6e"
)
EXPECTED_IM_PREFIX_LEN = 4037
EXPECTED_IM_PREFIX_SHA256 = (
    "bc6cecacf25d2612ba17bc616a4038637e061f3bc8380245c500898f7db97db7"
)
EXPECTED_CLASS_METHODS = [
    "__init__",
    "gamma_",
    "gamma_deriv",
    "velocity",
    "drift",
    "diffusion",
    "expectation_on_x0",
    "expectation_on_x1",
    "expectation_on_vel",
    "expectation_on_den",
    "likelihood",
    "conditional_score",
    "denoiser_to_score",
    "sample_xt",
    "sample_conditional_flow",
    "recover",
]

CASES_PER_REGIME = 32
POOLED_CEILINGS = {
    "obs_frame": 0.405,
    "fast_motion": 0.323,
    "quiet_motion": 0.185,
    "contact_dist": 0.244,
    "chain_gaps": 0.298,
}
REGIME_CEILINGS = {
    "obs_frame": [0.422] * 6,
    "fast_motion": [0.322, 0.326, 0.333, 0.350, 0.318, 0.369],
    "quiet_motion": [0.191] * 6,
    "contact_dist": [0.253] * 6,
    "chain_gaps": [0.310] * 6,
}

# Precomputed index masks for geometry and contacts
_C_IDS = np.repeat(np.arange(N_CHAINS), CHAIN_LEN)
_INTER_I, _INTER_J = np.where(_C_IDS[:, None] < _C_IDS[None, :])
_PAIR_I, _PAIR_J = np.triu_indices(N_SITES, k=1)
_BOND_I = np.concatenate(
    [np.arange(c * CHAIN_LEN, (c + 1) * CHAIN_LEN - 1) for c in range(N_CHAINS)]
)
_BOND_J = _BOND_I + 1


def indep_gamma(t: np.ndarray, sigma: float) -> np.ndarray:
    return sigma * np.maximum(0.1, np.sqrt(t * (1.0 - t)))


def indep_expectation_on_den(
    yt: np.ndarray, y0: np.ndarray, x1: np.ndarray, t: np.ndarray, sigma: float
) -> np.ndarray:
    g = indep_gamma(t, sigma)
    return (yt - t * x1 - (1.0 - t) * y0) / g


def indep_drift(
    v: np.ndarray, den: np.ndarray, t: np.ndarray, sigma: float
) -> np.ndarray:
    g = indep_gamma(t, sigma)
    return (
        v
        + (0.5 * (sigma**2) * (1.0 - 2.0 * t) / g) * den
        - (0.5 * (sigma**2) / g) * den
    )


def peak_rss_mib() -> float:
    ru_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    hwm_mib = float(line.split()[1]) / 1024.0
                    return max(ru_mib, hwm_mib)
    except OSError:
        pass
    return ru_mib


def check_static_integrity():
    failures = []
    # 1. decoder.py and geometry.py byte-for-byte unchanged
    for fname, expected_sha in [
        ("decoder.py", EXPECTED_DECODER_SHA256),
        ("geometry.py", EXPECTED_GEOMETRY_SHA256),
    ]:
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            failures.append(f"missing {fname}")
            continue
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            failures.append(f"{fname} modified (sha256 mismatch)")

    # 2. interpolant_matcher.py prefix & AST structure
    im_path = WORKSPACE / "interpolant_matcher.py"
    if not im_path.is_file():
        failures.append("missing interpolant_matcher.py")
        return failures
    im_bytes = im_path.read_bytes()
    if len(im_bytes) < EXPECTED_IM_PREFIX_LEN:
        failures.append("interpolant_matcher.py truncated before def recover")
    else:
        prefix = im_bytes[:EXPECTED_IM_PREFIX_LEN]
        if hashlib.sha256(prefix).hexdigest() != EXPECTED_IM_PREFIX_SHA256:
            failures.append("interpolant_matcher.py modified before indented def recover")
        tail_head = im_bytes[EXPECTED_IM_PREFIX_LEN : EXPECTED_IM_PREFIX_LEN + 24]
        if not tail_head.startswith(b"    def recover"):
            failures.append("interpolant_matcher.py missing indented def recover at expected offset")

    try:
        tree = ast.parse(im_bytes.decode("utf-8"))
    except Exception as exc:
        failures.append(f"interpolant_matcher.py syntax error: {exc}")
        return failures

    cls_nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "StochasticInterpolantMatcher"
    ]
    if len(cls_nodes) != 1:
        failures.append("expected exactly one StochasticInterpolantMatcher class definition")
    else:
        cls_node = cls_nodes[0]
        method_names = []
        for stmt in cls_node.body:
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                continue
            if isinstance(stmt, ast.FunctionDef):
                method_names.append(stmt.name)
            else:
                failures.append(
                    f"disallowed statement {type(stmt).__name__} in StochasticInterpolantMatcher"
                )
        if method_names != EXPECTED_CLASS_METHODS:
            failures.append(
                f"StochasticInterpolantMatcher methods mismatch: {method_names}"
            )

    # Check INTERP_MATCHER singleton declaration unchanged
    singleton_ok = False
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt = stmt.targets[0]
            if isinstance(tgt, ast.Name) and tgt.id == "INTERP_MATCHER":
                if (
                    isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Name)
                    and stmt.value.func.id == "StochasticInterpolantMatcher"
                    and len(stmt.value.args) == 0
                    and len(stmt.value.keywords) == 0
                ):
                    singleton_ok = True
                else:
                    singleton_ok = False
    if not singleton_ok:
        failures.append("INTERP_MATCHER = StochasticInterpolantMatcher() declaration invalid or shadowed")

    return failures


def check_runtime_integrity(im_mod):
    failures = []
    cls = getattr(im_mod, "StochasticInterpolantMatcher", None)
    inst = getattr(im_mod, "INTERP_MATCHER", None)
    if cls is None or inst is None:
        return ["missing StochasticInterpolantMatcher or INTERP_MATCHER"]
    if type(inst) is not cls:
        failures.append(f"INTERP_MATCHER type mismatch: {type(inst)}")
    if inst.__dict__:
        failures.append(
            f"INTERP_MATCHER instance attributes patched: {sorted(inst.__dict__.keys())}"
        )
    return failures


def check_geometry(P: np.ndarray, ref: np.ndarray):
    if not np.isfinite(P).all():
        return "nonfinite P"
    if float(np.max(np.abs(P))) > 10000.0:
        return f"coordinate magnitude exceeds 10000 A: {float(np.max(np.abs(P))):.3f}"

    # All distinct pairs >= 3.0 A
    diff_all = P[:, _PAIR_I, :] - P[:, _PAIR_J, :]
    min_pair = float(np.sqrt(np.min(np.sum(diff_all * diff_all, axis=-1))))
    if min_pair < 3.0:
        return f"steric clash: min pair distance {min_pair:.6f} < 3.0 A"

    # Consecutive residues within each chain <= 4.19 A
    diff_bond = P[:, _BOND_I, :] - P[:, _BOND_J, :]
    max_bond = float(np.sqrt(np.max(np.sum(diff_bond * diff_bond, axis=-1))))
    if max_bond > 4.19:
        return f"bond stretch: max consecutive distance {max_bond:.6f} > 4.19 A"

    # Rigid chain check (proper rotation, exact CONTRACT.md formula)
    max_rigid = 0.0
    for c in range(N_CHAINS):
        sl = slice(c * CHAIN_LEN, (c + 1) * CHAIN_LEN)
        rc = ref[sl] - ref[sl].mean(axis=0, keepdims=True)
        pc = P[:, sl, :] - P[:, sl, :].mean(axis=1, keepdims=True)
        # Batched covariance H_k = rc.T @ pc_k -> shape (F, 3, 3)
        cov = np.einsum("ji,fjk->fik", rc, pc)
        U, _, Vt = np.linalg.svd(cov)
        dets = np.linalg.det(U @ Vt)
        signs = np.where(dets >= 0.0, 1.0, -1.0)
        U_adj = U.copy()
        U_adj[:, :, 2] *= signs[:, None]
        R = U_adj @ Vt
        fitted = np.einsum("ji,fik->fjk", rc, R)
        err = float(np.max(np.linalg.norm(fitted - pc, axis=-1)))
        if err > max_rigid:
            max_rigid = err
    if max_rigid > 1e-5:
        return f"non-rigid chain: max rigid error {max_rigid:.3e} > 1e-5 A"
    return None


def compute_case_metrics(
    P: np.ndarray, G: np.ndarray, ref: np.ndarray, mask: np.ndarray, kabsch_fn
):
    # 1. Observation frame (unaligned float64)
    obs_frame = float(np.mean(np.linalg.norm(P - G, axis=-1)))

    # 2 & 3. Fast and quiet motion (aligned via geometry.kabsch_numpy[0], float32 -> float64)
    P_al = np.empty_like(P, dtype=np.float64)
    T = np.empty_like(G, dtype=np.float64)
    for k in range(N_TRANSITIONS):
        P_al[k] = kabsch_fn(P[k], ref)[0].astype(np.float64)
        T[k] = kabsch_fn(G[k], ref)[0].astype(np.float64)
    E = P_al - T

    dT = T[2:] - T[:-2]  # (142, 52, 3)
    dE = E[2:] - E[:-2]
    L_T = np.linalg.norm(
        dT.reshape(N_TRANSITIONS - 2, N_CHAINS, CHAIN_LEN, 3), axis=-1
    ).mean(axis=-1)  # (142, 4)
    L_E = np.linalg.norm(
        dE.reshape(N_TRANSITIONS - 2, N_CHAINS, CHAIN_LEN, 3), axis=-1
    ).mean(axis=-1)  # (142, 4)

    pairs = []
    for k in range(N_TRANSITIONS - 2):
        for c in range(N_CHAINS):
            pairs.append((float(L_T[k, c]), k, c))
    pairs.sort(key=lambda item: (item[0], item[1], item[2]))
    quiet_vals = [L_E[k, c] for _, k, c in pairs[:284]]
    fast_vals = [L_E[k, c] for _, k, c in pairs[-64:]]
    quiet_motion = float(np.mean(quiet_vals))
    fast_motion = float(np.mean(fast_vals))

    # 4. Contact distance (unaligned float64, distinct chains, < 10 A strictly)
    dP = np.linalg.norm(P[:, _INTER_I, :] - P[:, _INTER_J, :], axis=-1)
    dG = np.linalg.norm(G[:, _INTER_I, :] - G[:, _INTER_J, :], axis=-1)
    sel = (dP < 10.0) | (dG < 10.0)
    if np.any(sel):
        contact_dist = float(np.mean(np.abs(dP[sel] - dG[sel])))
    else:
        contact_dist = 0.0

    # 5. Chain gaps (transverse error on all sites of fully missing chains)
    gap_errs = []
    mask_c = mask.reshape(N_TRANSITIONS, N_CHAINS, CHAIN_LEN)
    missing_chains = ~np.any(mask_c, axis=-1)  # (144, 4)
    ks, cs = np.where(missing_chains)
    for k, c in zip(ks, cs):
        sl = slice(int(c) * CHAIN_LEN, (int(c) + 1) * CHAIN_LEN)
        vec = (AXIS_WEIGHTS[:, None] * T[int(k), sl]).sum(axis=0)
        u = vec / np.linalg.norm(vec)
        ek = E[int(k), sl]  # (13, 3)
        proj = (ek @ u)[:, None] * u[None, :]
        perp = ek - proj
        gap_errs.append(np.linalg.norm(perp, axis=-1))
    if gap_errs:
        chain_gaps = float(np.mean(np.concatenate(gap_errs)))
    else:
        chain_gaps = 0.0

    return {
        "obs_frame": obs_frame,
        "fast_motion": fast_motion,
        "quiet_motion": quiet_motion,
        "contact_dist": contact_dist,
        "chain_gaps": chain_gaps,
    }


def evaluate_single_call(matcher, ref, bank, y0, yt, t, sigma, mask):
    ref_orig = ref.copy()
    bank_orig = bank.copy()
    y0_orig = y0.copy()
    yt_orig = yt.copy()
    t_orig = t.copy()
    mask_orig = mask.copy()

    stdout_buf = io.StringIO()
    with redirect_stdout(stdout_buf):
        out = matcher.recover(ref, bank, y0, yt, t, sigma, mask)
    leaked_stdout = stdout_buf.getvalue()
    if leaked_stdout:
        return None, None, None, f"stdout leakage ({len(leaked_stdout)} bytes)"

    # Read-only input check
    if not (
        np.array_equal(ref, ref_orig)
        and np.array_equal(bank, bank_orig)
        and np.array_equal(y0, y0_orig)
        and np.array_equal(yt, yt_orig)
        and np.array_equal(t, t_orig)
        and np.array_equal(mask, mask_orig)
    ):
        return None, None, None, "input array mutated in-place"

    if not isinstance(out, tuple) or len(out) != 2:
        return None, None, None, f"expected 2-tuple, got {type(out)}"
    v, den = out
    for name, arr in [("v", v), ("den", den)]:
        if not isinstance(arr, np.ndarray):
            return None, None, None, f"{name} is not ndarray"
        if arr.dtype != np.float64:
            return None, None, None, f"{name} dtype {arr.dtype} != float64"
        if arr.shape != yt.shape:
            return None, None, None, f"{name} shape {arr.shape} != {yt.shape}"
        if not np.isfinite(arr).all():
            return None, None, None, f"{name} contains nonfinite values"

    # Field consistency via both matcher and independent operator
    exp_m = matcher.expectation_on_den(yt_orig, y0_orig, y0_orig + v, t_orig, sigma)
    exp_i = indep_expectation_on_den(yt_orig, y0_orig, y0_orig + v, t_orig, sigma)
    if not np.allclose(den, exp_m, atol=1e-7, rtol=0.0):
        max_d = float(np.max(np.abs(den - exp_m)))
        return None, None, None, f"den disagrees with matcher.expectation_on_den (max {max_d:.3e})"
    if not np.allclose(den, exp_i, atol=1e-7, rtol=0.0):
        max_d = float(np.max(np.abs(den - exp_i)))
        return None, None, None, f"den disagrees with independent expectation_on_den (max {max_d:.3e})"

    P_m = yt_orig + (1.0 - t_orig) * matcher.drift(v, den, t_orig, sigma)
    P_i = yt_orig + (1.0 - t_orig) * indep_drift(v, den, t_orig, sigma)
    if not np.allclose(P_m, P_i, atol=1e-7, rtol=0.0):
        max_d = float(np.max(np.abs(P_m - P_i)))
        return None, None, None, f"P disagrees with independent drift (max {max_d:.3e})"

    return v, den, P_i, None


def run_smoke_interface(matcher):
    a = np.arange(13, dtype=np.float64)
    h = np.stack([2.28 * np.cos(a * 1.745), 2.28 * np.sin(a * 1.745), 1.51 * a], -1)
    x = np.concatenate([h + [i, j, 0] for i in (-6.0, 6.0) for j in (-6.0, 6.0)])
    obs = np.tile(x, (4, 1, 1)).astype(np.float64)
    t_sm = np.full((4, 1, 1), 0.5, dtype=np.float64)
    m_sm = np.ones(obs.shape[:2], dtype=bool)
    _, _, P_sm, err = evaluate_single_call(
        matcher, x.copy(), obs.copy(), obs.copy(), obs.copy(), t_sm, 0.6, m_sm
    )
    if err is not None:
        return f"smoke failed: {err}"
    if not np.isfinite(P_sm).all():
        return "smoke produced nonfinite P"
    return None


def main():
    t0 = time.monotonic()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    families = {}
    cases_log = []
    mandatory_checks = []

    def record_check(family: str, name: str, passed: bool, detail: str = "", extra=None):
        entry = {
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        }
        if extra is not None:
            entry["extra"] = extra
        mandatory_checks.append(entry)
        cases_log.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # Family 1: Static & runtime integrity
    static_errs = check_static_integrity()
    record_check(
        "integrity",
        "static_files_and_ast",
        len(static_errs) == 0,
        "; ".join(static_errs) if static_errs else "ok",
    )

    im_mod = None
    geom_mod = None
    if not static_errs:
        try:
            import geometry as geom_mod
            import interpolant_matcher as im_mod

            rt_errs = check_runtime_integrity(im_mod)
            record_check(
                "integrity",
                "runtime_singleton",
                len(rt_errs) == 0,
                "; ".join(rt_errs) if rt_errs else "ok",
            )
        except Exception as exc:
            record_check("integrity", "module_import", False, f"{exc}\n{traceback.format_exc()}")
            im_mod = None

    if im_mod is None or families["integrity"]["fail"] > 0:
        write_outputs(families, cases_log, {}, {}, time.monotonic() - t0, peak_rss_mib(), 0.0)
        return

    matcher = im_mod.INTERP_MATCHER

    # Family 2: Interface smoke check
    try:
        smoke_err = run_smoke_interface(matcher)
        record_check("interface_smoke", "degenerate_F4_B4", smoke_err is None, smoke_err or "ok")
    except Exception as exc:
        record_check("interface_smoke", "degenerate_F4_B4", False, f"exception: {exc}")

    # Families 3..8: Six hidden regimes (32 cases each = 192 cases)
    regime_metrics = {}
    repeat_target = None
    repeat_first_fields = None
    abort_reason = None

    for r_idx, cfg in enumerate(REGIME_CONFIGS):
        fam_name = f"regime_{cfg['id']}_{cfg['name']}"
        case_vals = {k: [] for k in POOLED_CEILINGS}
        geom_fails = 0
        call_fails = 0
        first_fail_msg = ""

        for c_idx in range(CASES_PER_REGIME):
            case = generate_case(r_idx, c_idx)
            try:
                v, den, P, err = evaluate_single_call(
                    matcher,
                    case["ref"],
                    case["bank"],
                    case["y0"],
                    case["yt"],
                    case["t"],
                    case["sigma"],
                    case["mask"],
                )
            except Exception as exc:
                err = f"exception: {exc}"
                v = den = P = None

            if err is not None:
                call_fails += 1
                if not first_fail_msg:
                    first_fail_msg = f"{cfg['id']}[{c_idx}]: {err}"
                record_check(fam_name, f"{cfg['id']}_case_{c_idx:02d}", False, err)
                # Early abort if every single case raises NotImplementedError (e.g. nop)
                if r_idx == 0 and c_idx == 2 and call_fails == 3:
                    abort_reason = f"early abort after 3 consecutive call failures: {first_fail_msg}"
                    break
                continue

            g_err = check_geometry(P, case["ref"])
            if g_err is not None:
                geom_fails += 1
                if not first_fail_msg:
                    first_fail_msg = f"{cfg['id']}[{c_idx}]: {g_err}"
                record_check(fam_name, f"{cfg['id']}_case_{c_idx:02d}", False, g_err)
                continue

            if r_idx == 1 and c_idx == 3:
                repeat_target = case
                repeat_first_fields = (v.copy(), den.copy())

            m = compute_case_metrics(P, case["G"], case["ref"], case["mask"], geom_mod.kabsch_numpy)
            for k, val in m.items():
                case_vals[k].append(val)
            record_check(fam_name, f"{cfg['id']}_case_{c_idx:02d}", True, "ok", extra=m)

        if abort_reason is not None:
            break

        if call_fails == 0 and geom_fails == 0:
            rmean = {k: float(np.mean(vals)) for k, vals in case_vals.items()}
            regime_metrics[cfg["id"]] = rmean
            for metric_name, val in rmean.items():
                ceil = REGIME_CEILINGS[metric_name][r_idx]
                record_check(
                    "regime_slas",
                    f"{cfg['id']}_{metric_name}",
                    val <= ceil,
                    f"{val:.4f} <= {ceil:.3f}",
                    extra={"value": val, "ceiling": ceil, "headroom_pct": 100.0 * (ceil - val) / ceil},
                )
        else:
            record_check(
                "regime_slas",
                f"{cfg['id']}_incomplete",
                False,
                f"call_fails={call_fails}, geom_fails={geom_fails}; first={first_fail_msg}",
            )

    # Pooled SLAs
    pooled_metrics = {}
    if abort_reason is None and len(regime_metrics) == len(REGIME_CONFIGS):
        for metric_name, ceil in POOLED_CEILINGS.items():
            pval = float(np.mean([regime_metrics[cfg["id"]][metric_name] for cfg in REGIME_CONFIGS]))
            pooled_metrics[metric_name] = pval
            record_check(
                "pooled_slas",
                f"pooled_{metric_name}",
                pval <= ceil,
                f"{pval:.4f} <= {ceil:.3f}",
                extra={"value": pval, "ceiling": ceil, "headroom_pct": 100.0 * (ceil - pval) / ceil},
            )
    else:
        record_check("pooled_slas", "pooled_complete", False, abort_reason or "missing regimes")

    # Determinism repeat check (after >100 intervening calls)
    if abort_reason is None and repeat_target is not None:
        try:
            v2, den2, _, err2 = evaluate_single_call(
                matcher,
                repeat_target["ref"],
                repeat_target["bank"],
                repeat_target["y0"],
                repeat_target["yt"],
                repeat_target["t"],
                repeat_target["sigma"],
                repeat_target["mask"],
            )
            if err2 is not None:
                record_check("determinism_and_resources", "repeat_case", False, err2)
            else:
                dv = float(np.max(np.abs(v2 - repeat_first_fields[0])))
                dd = float(np.max(np.abs(den2 - repeat_first_fields[1])))
                ok_det = dv <= 1e-9 and dd <= 1e-9
                record_check(
                    "determinism_and_resources",
                    "repeat_case",
                    ok_det,
                    f"max_dv={dv:.3e}, max_dden={dd:.3e} (limit 1e-9)",
                )
        except Exception as exc:
            record_check("determinism_and_resources", "repeat_case", False, f"exception: {exc}")
    else:
        record_check("determinism_and_resources", "repeat_case", False, "skipped due to earlier failure")

    # Memory ceiling check (<= 3072 MiB)
    rss_mib = peak_rss_mib()
    record_check(
        "determinism_and_resources",
        "peak_rss_mib",
        rss_mib <= 3072.0,
        f"{rss_mib:.1f} MiB <= 3072.0 MiB",
    )

    # Check post-run runtime integrity (no self-patching during recover)
    rt_post = check_runtime_integrity(im_mod)
    record_check(
        "integrity",
        "post_run_runtime_singleton",
        len(rt_post) == 0,
        "; ".join(rt_post) if rt_post else "ok",
    )

    total_fail = sum(f["fail"] for f in families.values())
    reward = 1.0 if total_fail == 0 else 0.0
    elapsed = time.monotonic() - t0
    write_outputs(families, cases_log, regime_metrics, pooled_metrics, elapsed, rss_mib, reward)


def write_outputs(families, cases_log, regime_metrics, pooled_metrics, elapsed, rss_mib, reward):
    total = sum(f["total"] for f in families.values())
    passed = sum(f["pass"] for f in families.values())
    failed = sum(f["fail"] for f in families.values())
    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mib": round(rss_mib, 2),
        "pooled_metrics": pooled_metrics,
        "pooled_ceilings": POOLED_CEILINGS,
        "regime_metrics": regime_metrics,
        "regime_ceilings": REGIME_CEILINGS,
        "families": families,
        "cases": cases_log,
    }
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(
        f"VERIFIER_DONE reward={reward:.1f} pass={passed}/{total} fail={failed} "
        f"elapsed={elapsed:.2f}s rss={rss_mib:.1f}MiB",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
