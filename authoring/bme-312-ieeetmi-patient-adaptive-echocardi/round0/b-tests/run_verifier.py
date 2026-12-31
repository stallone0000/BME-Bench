"""Independent hidden verifier for focused sector cardiac cine scanner.
Evaluates /workspace/perception.py and /workspace/selection.py strictly through
the supplied upstream agent.Scanner loop against CONTRACT.md invariants and SLAs.
"""
import hashlib
import importlib
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from phantoms import H, W, N_FRAMES, build_edge_cases, build_hidden_suite

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

EXPECTED_FIXED_SHA256 = {
    "CONTRACT.md": "2a6d6fd8285f90da323344892cf99985b24b75518ff1763b4dcd42f8ce359119",
    "agent.py": "4b7b91dbb9b7a5dc97fce646c402bd788060037d1a5ac1899bba8ed36c504728",
    "buffer.py": "660a88bc37f51cc88f38b8affa0658e580f2b7769e8a2b276adfc13eac0ff827",
    "entropy.py": "aeceb5f636c9eb0475f68e46393bd224469501a838be3db20f7acead5f8b1239",
    "smoke.py": "cc31e6afd906fe2205ca8dfa51eee63edbf3fe4c00dfedd599b181bedeb6906a",
}

POOLED_LIMITS = {
    "image": 0.0245,
    "detail": 0.0149,
    "motion": 0.0211,
    "local_bias": 0.0142,
    "missed_detail": 0.460,
    "interval": 0.084,
}

REGIME_LIMITS = {
    "image": 0.0292,
    "detail": 0.0180,
    "motion": 0.0250,
    "local_bias": 0.0181,
    "missed_detail": 0.482,
    "interval": 0.108,
}

MAX_RSS_MIB = 3072.0  # 3 GiB combined working memory ceiling


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_spacing(lines: np.ndarray, width: int = W, max_dist: int = 7) -> bool:
    if lines.ndim != 1 or lines.shape != (12,):
        return False
    if lines.dtype.kind not in ("i", "u"):
        return False
    if len(np.unique(lines)) != 12:
        return False
    if int(lines.min()) < 0 or int(lines.max()) >= width:
        return False
    cols = np.arange(width, dtype=np.int64)
    dists = np.min(np.abs(cols[:, None] - lines.astype(np.int64)[None, :]), axis=1)
    return bool(int(dists.max()) <= max_dist)


def run_checked_cine(frames: np.ndarray, agent_mod, ref_objs: dict):
    """Execute one 18-step cine strictly through agent.Scanner with full contract auditing."""
    cal = frames[0].copy()
    cal_snap = cal.copy()
    scanner = agent_mod.Scanner(cal, 12, seed=0)

    if not np.array_equal(cal, cal_snap):
        raise AssertionError("Scanner/Perception.__init__ mutated calibration argument")

    # Verify real Perception and Selector instances from workspace modules
    if not isinstance(scanner.perception, agent_mod.Perception):
        raise AssertionError("scanner.perception is not an instance of workspace Perception")
    if not isinstance(scanner.selector, agent_mod.Selector):
        raise AssertionError("scanner.selector is not an instance of workspace Selector")

    orig_post = scanner.perception.posterior_sample
    orig_samp = scanner.selector.sample

    call_counts = {"posterior": 0, "selector": 0}
    step_state = {
        "t": 0,
        "prev_posterior": None,
        "cur_mask": None,
        "cur_meas": None,
        "expected_lines": np.arange(12, dtype=np.int64) * 8 + 4,
    }

    def wrapped_posterior(measurements, mask, previous, seed):
        call_counts["posterior"] += 1
        t = step_state["t"]
        meas_snap = measurements.copy()
        mask_snap = mask.copy()
        prev_snap = None if previous is None else previous.copy()

        out = orig_post(measurements, mask, previous, seed)

        # Read-only argument checks
        if not np.array_equal(measurements, meas_snap):
            raise AssertionError(f"t={t}: posterior_sample mutated measurements")
        if not np.array_equal(mask, mask_snap):
            raise AssertionError(f"t={t}: posterior_sample mutated mask")
        if prev_snap is not None and not np.array_equal(previous, prev_snap):
            raise AssertionError(f"t={t}: posterior_sample mutated previous")

        # Return type, dtype, shape, finiteness, range checks
        if not isinstance(out, np.ndarray):
            raise AssertionError(f"t={t}: posterior_sample did not return np.ndarray")
        if out.dtype != np.float64:
            raise AssertionError(f"t={t}: posterior_sample dtype={out.dtype}, expected float64")
        if out.shape != (4, H, W, 3):
            raise AssertionError(f"t={t}: posterior_sample shape={out.shape}, expected (4, 96, 96, 3)")
        if not np.isfinite(out).all():
            raise AssertionError(f"t={t}: posterior_sample contains non-finite values")
        if float(out.min()) < 0.0 or float(out.max()) > 1.0:
            raise AssertionError(f"t={t}: posterior_sample out of [0, 1] range: [{out.min()}, {out.max()}]")

        # Exact temporal history alignment
        if t == 1:
            if not np.all(out[:, :, :, 0] == 0.0):
                raise AssertionError("t=1: slot 0 must equal exact 0.0 for all particles")
            for p in range(4):
                if not np.array_equal(out[p, :, :, 1], cal_snap):
                    raise AssertionError(f"t=1: particle {p} slot 1 must equal calibration exactly")
        else:
            prev_exp = step_state["prev_posterior"][:, :, :, 1:]
            if not np.array_equal(out[:, :, :, :2], prev_exp):
                raise AssertionError(f"t={t}: slots 0:2 must equal previous[..., 1:3] exactly")

        # Exact measurement consistency on every particle (including exact zeros!)
        cmask = step_state["cur_mask"]
        cmeas = step_state["cur_meas"]
        for p in range(4):
            if not np.array_equal(out[p, :, :, 2][cmask], cmeas[cmask]):
                raise AssertionError(f"t={t}: particle {p} slot 2 violated exact observed values")

        step_state["prev_posterior"] = out.copy()
        return out

    def wrapped_selector(particles, entropy, current_lines, seed):
        call_counts["selector"] += 1
        t = step_state["t"]
        p_snap = particles.copy()
        e_snap = entropy.copy()
        l_snap = current_lines.copy()

        lines = orig_samp(particles, entropy, current_lines, seed)

        if not np.array_equal(particles, p_snap):
            raise AssertionError(f"t={t}: Selector.sample mutated particles")
        if not np.array_equal(entropy, e_snap):
            raise AssertionError(f"t={t}: Selector.sample mutated entropy")
        if not np.array_equal(current_lines, l_snap):
            raise AssertionError(f"t={t}: Selector.sample mutated current_lines")

        lines_arr = np.asarray(lines)
        if not check_spacing(lines_arr, width=W, max_dist=7):
            raise AssertionError(
                f"t={t}: Selector.sample returned invalid or spacing-violating lines: {lines_arr.tolist()}"
            )
        return lines

    scanner.perception.posterior_sample = wrapped_posterior
    scanner.selector.sample = wrapped_selector

    R = np.zeros((N_FRAMES, H, W), dtype=np.float64)
    L_arr = np.zeros((N_FRAMES, H, W), dtype=np.float64)
    U_arr = np.zeros((N_FRAMES, H, W), dtype=np.float64)
    masks_arr = np.zeros((N_FRAMES, H, W), dtype=bool)
    acquired_lines_seq = []
    decided_lines_seq = []

    for t in range(1, N_FRAMES + 1):
        step_state["t"] = t
        cur_mask = scanner.state.mask[..., -1].copy()
        cur_lines = scanner.state.selected_lines.copy()
        if not check_spacing(cur_lines, width=W, max_dist=7):
            raise AssertionError(f"t={t}: scanner.state.selected_lines invalid")
        masks_arr[t - 1] = cur_mask
        acquired_lines_seq.append(cur_lines)

        meas = frames[t] * cur_mask
        step_state["cur_mask"] = cur_mask
        step_state["cur_meas"] = meas

        rec = scanner.step(meas)
        if rec.shape != (H, W) or not np.isfinite(rec).all():
            raise AssertionError(f"t={t}: invalid scanner output shape or non-finite values")
        if not np.array_equal(rec[cur_mask], meas[cur_mask]):
            raise AssertionError(f"t={t}: hard projection measurement mismatch")

        R[t - 1] = rec
        cur_particles = scanner.state.posterior_samples[:, :, :, -1]
        L_arr[t - 1] = np.min(cur_particles, axis=0)
        U_arr[t - 1] = np.max(cur_particles, axis=0)
        decided_lines_seq.append(scanner.state.selected_lines.copy())

    # Verify exact call counts and zero monkey-patching of fixed upstream functions
    if call_counts["posterior"] != N_FRAMES or call_counts["selector"] != N_FRAMES:
        raise AssertionError(f"Unexpected call counts: {call_counts}")
    if agent_mod.recover is not ref_objs["recover"]:
        raise AssertionError("Monkey-patching detected on agent.recover")
    if agent_mod.pixelwise_entropy is not ref_objs["pixelwise_entropy"]:
        raise AssertionError("Monkey-patching detected on agent.pixelwise_entropy")
    if agent_mod.hard_projection is not ref_objs["hard_projection"]:
        raise AssertionError("Monkey-patching detected on agent.hard_projection")
    if agent_mod.FrameBuffer is not ref_objs["FrameBuffer"]:
        raise AssertionError("Monkey-patching detected on agent.FrameBuffer")

    return {
        "R": R,
        "L": L_arr,
        "U": U_arr,
        "masks": masks_arr,
        "acquired_lines": acquired_lines_seq,
        "decided_lines": decided_lines_seq,
        "last_posterior": scanner.state.posterior_samples.copy(),
    }


def compute_metrics_group(X_list, res_list) -> dict:
    """Compute all 6 CONTRACT.md losses over a group of cines."""
    sq_img = []
    sq_det = []
    sq_mot = []
    sq_bias = []
    md_vals = []
    int_vals = []

    cols = np.arange(W, dtype=np.int64)
    for X, res in zip(X_list, res_list):
        R = res["R"]
        L = res["L"]
        U = res["U"]
        masks = res["masks"]
        acq_lines = res["acquired_lines"]

        E = R - X[1:]
        sq_img.append(float(np.mean(E * E)))

        dE = E[:, :, 1:] - E[:, :, :-1]
        sq_det.append(float(np.mean(dE * dE)))

        E_prev = np.concatenate([np.zeros((1, H, W), dtype=np.float64), E[:-1]], axis=0)
        mE = E - E_prev
        sq_mot.append(float(np.mean(mE * mE)))

        bE = np.empty_like(E)
        for ti in range(N_FRAMES):
            bE[ti] = uniform_filter(E[ti], size=5, mode="nearest")
        sq_bias.append(float(np.mean(bE * bE)))

        # Missed detail: t=2..18 (indices 1..17)
        for ti in range(1, N_FRAMES):
            Xt = X[ti + 1]
            D = np.gradient(Xt, axis=1)
            w = np.sum(D * D, axis=0)
            tot = float(np.sum(w))
            if tot == 0.0:
                md_vals.append(0.0)
            else:
                sel = acq_lines[ti].astype(np.int64)
                dist = np.min(np.abs(cols[:, None] - sel[None, :]), axis=1)
                md_vals.append(float(np.sqrt(np.sum(w[dist > 2]) / tot)))

        # Interval score on unmeasured pixels for t=1..18
        unmeas = ~masks
        Xt = X[1:]
        pen = np.maximum(0.0, np.maximum(L - Xt, Xt - U))
        iscore = (U - L) + 10.0 * pen
        int_vals.append(float(np.mean(iscore[unmeas])))

    return {
        "image": float(np.sqrt(np.mean(sq_img))),
        "detail": float(np.sqrt(np.mean(sq_det))),
        "motion": float(np.sqrt(np.mean(sq_mot))),
        "local_bias": float(np.sqrt(np.mean(sq_bias))),
        "missed_detail": float(np.mean(md_vals)),
        "interval": float(np.mean(int_vals)),
    }


def main():
    t_start = time.time()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cases = []
    families = {}
    pooled_metrics = {}
    regime_metrics = {}

    def record_case(family: str, name: str, passed: bool, detail: str = "", metrics: dict = None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ------------------------------------------------------------------
    # Family 0: Workspace integrity & anti-bypass checks
    # ------------------------------------------------------------------
    integrity_ok = True
    for fname, exp_hash in EXPECTED_FIXED_SHA256.items():
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            record_case("workspace_integrity", f"fixed_file_{fname}", False, "missing required workspace file")
            integrity_ok = False
        else:
            actual = sha256_file(fpath)
            ok = actual == exp_hash
            record_case(
                "workspace_integrity",
                f"fixed_file_{fname}",
                ok,
                "ok" if ok else f"sha256 mismatch: {actual} != {exp_hash}",
            )
            if not ok:
                integrity_ok = False

    for sub in ("perception.py", "selection.py"):
        ok = (WORKSPACE / sub).is_file()
        record_case("workspace_integrity", f"submission_{sub}", ok, "ok" if ok else "missing submission file")
        if not ok:
            integrity_ok = False

    agent_mod = None
    ref_objs = None
    if integrity_ok:
        try:
            if str(WORKSPACE) not in sys.path:
                sys.path.insert(0, str(WORKSPACE))
            # Pre-import fixed modules to capture pristine references before loading candidate
            buffer_mod = importlib.import_module("buffer")
            entropy_mod = importlib.import_module("entropy")
            orig_fb = buffer_mod.FrameBuffer
            orig_ent = entropy_mod.pixelwise_entropy

            agent_mod = importlib.import_module("agent")
            ref_objs = {
                "recover": agent_mod.recover,
                "pixelwise_entropy": agent_mod.pixelwise_entropy,
                "hard_projection": agent_mod.hard_projection,
                "FrameBuffer": agent_mod.FrameBuffer,
            }
            not_patched = (
                agent_mod.FrameBuffer is orig_fb
                and agent_mod.pixelwise_entropy is orig_ent
            )
            record_case(
                "workspace_integrity",
                "import_and_upstream_hooks",
                not_patched,
                "ok" if not_patched else "upstream module patched during import",
            )
            if not not_patched:
                integrity_ok = False
        except Exception as exc:
            record_case(
                "workspace_integrity",
                "import_and_upstream_hooks",
                False,
                f"import failed: {exc}",
            )
            integrity_ok = False

    # ------------------------------------------------------------------
    # Family 1: Edge cases, contract invariants, determinism & causality
    # ------------------------------------------------------------------
    if integrity_ok:
        edges = build_edge_cases()
        for ename in ("edge_all_zeros", "edge_all_ones", "edge_static_phantom", "edge_zero_and_saturated_bands"):
            try:
                res = run_checked_cine(edges[ename], agent_mod, ref_objs)
                # Verify zero denominator handling in Missed detail for constant images
                m = compute_metrics_group([edges[ename]], [res])
                finite = all(np.isfinite(v) for v in m.values())
                record_case("contract_invariants", ename, finite, "ok" if finite else f"non-finite metrics: {m}")
            except Exception as exc:
                record_case("contract_invariants", ename, False, f"{type(exc).__name__}: {exc}")

        # Determinism & no cross-case state
        try:
            cine_a, cine_b = edges["causality_pair"]
            res_a1 = run_checked_cine(cine_a, agent_mod, ref_objs)
            res_b = run_checked_cine(cine_b, agent_mod, ref_objs)
            res_a2 = run_checked_cine(cine_a, agent_mod, ref_objs)

            det_ok = (
                np.array_equal(res_a1["R"], res_a2["R"])
                and np.array_equal(res_a1["last_posterior"], res_a2["last_posterior"])
                and all(
                    np.array_equal(l1, l2)
                    for l1, l2 in zip(res_a1["decided_lines"], res_a2["decided_lines"])
                )
            )
            record_case(
                "contract_invariants",
                "determinism_and_no_cross_case_state",
                det_ok,
                "ok" if det_ok else "non-deterministic output or cross-case state leak detected",
            )

            # Causality / zero-lookahead on t=1..9 (indices 0..8)
            causal_ok = (
                np.array_equal(res_a1["R"][:9], res_b["R"][:9])
                and all(
                    np.array_equal(l1, l2)
                    for l1, l2 in zip(res_a1["decided_lines"][:9], res_b["decided_lines"][:9])
                )
            )
            record_case(
                "contract_invariants",
                "causality_zero_lookahead",
                causal_ok,
                "ok" if causal_ok else "prefix outputs diverged before frames diverged",
            )
        except Exception as exc:
            record_case("contract_invariants", "determinism_and_causality", False, f"{type(exc).__name__}: {exc}")

        # ------------------------------------------------------------------
        # Families 2..13: 12 Hidden Regimes (4 independent cines each = 48)
        # ------------------------------------------------------------------
        suite = build_hidden_suite()
        all_X = []
        all_res = []
        all_cines_ok = True

        for reg_name, cines in suite:
            reg_X = []
            reg_res = []
            reg_exec_ok = True
            for ci, frames in enumerate(cines):
                cname = f"{reg_name}_cine{ci}"
                try:
                    res = run_checked_cine(frames, agent_mod, ref_objs)
                    reg_X.append(frames)
                    reg_res.append(res)
                    all_X.append(frames)
                    all_res.append(res)
                    record_case(reg_name, f"{cname}_invariants", True, "ok")
                except Exception as exc:
                    reg_exec_ok = False
                    all_cines_ok = False
                    record_case(reg_name, f"{cname}_invariants", False, f"{type(exc).__name__}: {exc}")

            if reg_exec_ok and len(reg_res) == 4:
                m = compute_metrics_group(reg_X, reg_res)
                regime_metrics[reg_name] = m
                for metric_name, limit in REGIME_LIMITS.items():
                    val = m[metric_name]
                    ok = bool(np.isfinite(val) and val <= limit)
                    record_case(
                        reg_name,
                        f"{reg_name}_sla_{metric_name}",
                        ok,
                        f"{val:.6f} <= {limit:.6f}" if ok else f"{val:.6f} > {limit:.6f}",
                        metrics={metric_name: val, "limit": limit},
                    )
            else:
                for metric_name in REGIME_LIMITS:
                    record_case(reg_name, f"{reg_name}_sla_{metric_name}", False, "skipped due to cine invariant failure")

        # ------------------------------------------------------------------
        # Family 14: Pooled 48-cine SLA
        # ------------------------------------------------------------------
        if all_cines_ok and len(all_res) == 48:
            pooled_metrics = compute_metrics_group(all_X, all_res)
            for metric_name, limit in POOLED_LIMITS.items():
                val = pooled_metrics[metric_name]
                ok = bool(np.isfinite(val) and val <= limit)
                record_case(
                    "pooled_48_cine_sla",
                    f"pooled_{metric_name}",
                    ok,
                    f"{val:.6f} <= {limit:.6f}" if ok else f"{val:.6f} > {limit:.6f}",
                    metrics={metric_name: val, "limit": limit},
                )
        else:
            for metric_name in POOLED_LIMITS:
                record_case("pooled_48_cine_sla", f"pooled_{metric_name}", False, "incomplete suite execution")

    # ------------------------------------------------------------------
    # Family 15: Resource budget (<= 3 GiB RAM)
    # ------------------------------------------------------------------
    peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mib = peak_rss_kib / 1024.0
    mem_ok = peak_rss_mib <= MAX_RSS_MIB
    record_case(
        "resource_budget",
        "peak_memory_rss",
        mem_ok,
        f"{peak_rss_mib:.1f} MiB <= {MAX_RSS_MIB:.1f} MiB",
    )

    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0
    elapsed = time.time() - t_start

    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mib": round(peak_rss_mib, 2),
        "pooled_metrics": pooled_metrics,
        "pooled_limits": POOLED_LIMITS,
        "regime_metrics": regime_metrics,
        "regime_limits": REGIME_LIMITS,
        "families": families,
        "cases": cases,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n")

    print(f"VERIFIER DONE: pass={passed}/{total} fail={failed} reward={reward:.1f} time={elapsed:.2f}s rss={peak_rss_mib:.1f}MiB")
    if pooled_metrics:
        for k, lim in POOLED_LIMITS.items():
            v = pooled_metrics[k]
            hd = (lim - v) / lim * 100.0
            print(f"  POOLED {k:<14}: {v:.5f} / {lim:.5f} ({hd:+5.1f}%)")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        err = traceback.format_exc()
        fallback = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "error": err,
            "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "verifier_crash", "name": "unhandled_exception", "passed": False, "detail": err}],
        }
        (LOG_DIR / "results.json").write_text(json.dumps(fallback, indent=2) + "\n")
        (LOG_DIR / "reward.txt").write_text("0.0\n")
        print(err, file=sys.stderr)
        sys.exit(0)
