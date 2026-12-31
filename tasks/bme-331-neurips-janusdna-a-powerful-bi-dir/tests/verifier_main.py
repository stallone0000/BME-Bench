"""Independent blind verifier for leave-one-cycle-out bidirectional fluorescence inference."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import resource
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from hidden_suite import LIMITS_MAX, LIMITS_MEAN, get_12_run_specs, sample_run
from ref_fusion import EXPECTED_PREFIX_LEN, EXPECTED_PREFIX_SHA256, ReferenceFusion

MODEL_SRC_PATH = Path(os.environ.get("VERIFIER_MODEL_PATH", "/workspace/model.py"))
LOG_DIR = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
MAX_RSS_MIB = 3072.0
CAUSAL_ATOL = 1e-5


def get_peak_rss_mib():
    # On Linux ru_maxrss is in KiB
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(rss_kb) / 1024.0


def score_run(logits_np, panel, states):
    B, T, _ = logits_np.shape
    z = logits_np.astype(np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    p = e / np.sum(e, axis=-1, keepdims=True)
    p3 = p.reshape(B, T, 8, 3, 5)

    s_true = states[:, :, 0]
    h_true = states[:, :, 1]
    d_true = states[:, :, 2]

    b_idx = np.arange(B)[:, None]
    t_idx = np.arange(T)[None, :]

    p_s = p3.sum(axis=(3, 4))[b_idx, t_idx, s_true]
    p_h = p3.sum(axis=(2, 4))[b_idx, t_idx, h_true]
    p_d = p3.sum(axis=(2, 3))[b_idx, t_idx, d_true]

    true_base = panel[b_idx, s_true, t_idx + h_true]
    p_sh = p3.sum(axis=4)
    base_sh = np.stack(
        [
            panel[:, :, np.arange(T) + 0].transpose(0, 2, 1),
            panel[:, :, np.arange(T) + 1].transpose(0, 2, 1),
            panel[:, :, np.arange(T) + 2].transpose(0, 2, 1),
        ],
        axis=-1,
    )
    p_nuc = np.sum(np.where(base_sh == true_base[:, :, None, None], p_sh, 0.0), axis=(2, 3))

    def _nll(prob):
        return -np.log(np.clip(prob, 1e-12, 1.0))

    d0_mask = d_true == 0
    dp_mask = d_true > 0
    assert np.any(d0_mask) and np.any(dp_mask), "Both dye strata must be populated."

    return {
        "s": float(np.mean(_nll(p_s))),
        "h": float(np.mean(_nll(p_h))),
        "d0": float(np.mean(_nll(p_d[d0_mask]))),
        "d_pos": float(np.mean(_nll(p_d[dp_mask]))),
        "nuc": float(np.mean(_nll(p_nuc))),
    }


def validate_streams(pair, B, T):
    if type(pair) is not tuple or len(pair) != 2:
        return False, f"Expected plain tuple of length 2, got {type(pair).__name__}"
    left, right = pair
    for name, arr in (("left", left), ("right", right)):
        if type(arr) is not np.ndarray:
            return False, f"{name} is {type(arr).__name__}, expected plain np.ndarray"
        if arr.dtype != np.float32:
            return False, f"{name} dtype is {arr.dtype}, expected float32"
        if arr.shape != (B, T, 120):
            return False, f"{name} shape is {arr.shape}, expected {(B, T, 120)}"
        if not np.isfinite(arr).all():
            return False, f"{name} contains non-finite values"
        max_abs = float(np.max(np.abs(arr)))
        if max_abs > 100.0:
            return False, f"{name} max abs {max_abs:.6f} exceeds 100.0"
    return True, "ok"


def arrays_identical(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return bool(np.array_equal(a, b, equal_nan=True))


class VerifierRunner:
    def __init__(self):
        self.cases = []
        self.families = {}
        self.metrics = {}

    def record(self, family, name, passed, detail="", extra=None):
        entry = {
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": str(detail),
        }
        if extra is not None:
            entry["extra"] = extra
        self.cases.append(entry)
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def load_isolated_candidate(self, tmpdir):
        fam = "F0_contract_prefix_and_import"
        if not MODEL_SRC_PATH.is_file():
            self.record(fam, "model_file_exists", False, f"Missing {MODEL_SRC_PATH}")
            return None

        raw = MODEL_SRC_PATH.read_bytes()
        prefix_ok = (
            len(raw) >= EXPECTED_PREFIX_LEN
            and hashlib.sha256(raw[:EXPECTED_PREFIX_LEN]).hexdigest() == EXPECTED_PREFIX_SHA256
        )
        self.record(
            fam,
            "fixed_prefix_integrity",
            prefix_ok,
            "exact match" if prefix_ok else "Prefix before raise NotImplementedError was modified",
        )

        # Copy ONLY model.py into isolated directory and import from there
        isolated_model = Path(tmpdir) / "model.py"
        shutil.copyfile(MODEL_SRC_PATH, isolated_model)

        buf_out, buf_err = io.StringIO(), io.StringIO()
        old_cwd = os.getcwd()
        mod = None
        import_err = None
        try:
            os.chdir(tmpdir)
            spec = importlib.util.spec_from_file_location("candidate_model", str(isolated_model))
            mod = importlib.util.module_from_spec(spec)
            with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
                spec.loader.exec_module(mod)
        except Exception as exc:
            import_err = f"{type(exc).__name__}: {exc}"
        finally:
            os.chdir(old_cwd)

        if import_err is not None:
            self.record(fam, "isolated_import", False, import_err)
            return None
        self.record(fam, "isolated_import", True, "imported cleanly from isolated copy")

        out_str = buf_out.getvalue() + buf_err.getvalue()
        quiet_ok = len(out_str) == 0
        self.record(
            fam,
            "zero_import_output",
            quiet_ok,
            "silent import" if quiet_ok else f"Unexpected import output: {out_str[:160]!r}",
        )

        has_fusion = hasattr(mod, "Fusion") and callable(getattr(mod.Fusion, "encode", None))
        self.record(fam, "fusion_class_present", has_fusion, "Fusion.encode found" if has_fusion else "Missing Fusion.encode")
        if not has_fusion:
            return None

        # Anti-bypass check: verify candidate did not monkey-patch Fusion.forward after the prefix
        try:
            ref = ReferenceFusion()
            cand = mod.Fusion()
            rng = np.random.default_rng(12345)
            probe_x = torch.from_numpy(rng.normal(0.0, 1.0, size=(2, 16, 120)).astype(np.float32))
            with torch.no_grad():
                y_ref = ref(probe_x)
                y_cand = cand(probe_x)
            fwd_ok = (
                isinstance(y_cand, torch.Tensor)
                and y_cand.shape == y_ref.shape
                and y_cand.dtype == y_ref.dtype
                and bool(torch.allclose(y_cand, y_ref, atol=1e-6, rtol=0.0))
            )
            self.record(
                fam,
                "fixed_forward_not_monkeypatched",
                fwd_ok,
                "Fusion.forward matches reference" if fwd_ok else "Fusion.forward altered after prefix",
            )
        except Exception as exc:
            self.record(fam, "fixed_forward_not_monkeypatched", False, f"{type(exc).__name__}: {exc}")

        return mod

    def call_encode(self, mod, panel, signal, flags, calibration, tmpdir):
        old_cwd = os.getcwd()
        try:
            os.chdir(tmpdir)
            inst = mod.Fusion()
            return inst.encode(panel, signal, flags, calibration)
        finally:
            os.chdir(old_cwd)

    def run_interface_and_edge_cases(self, mod, tmpdir):
        fam = "F1_interface_bounds_immutability_edge_cases"
        specs = get_12_run_specs()

        # Case 1: Minimum contract dimensions B=1, T=7, C=64 + immutability + determinism
        cfg_min = dict(specs[0])
        cfg_min.update(B=1, T=7, C=64)
        (qp, qs, qf, _), cal = sample_run(99001, cfg_min)

        qp_snap, qs_snap, qf_snap = qp.copy(), qs.copy(), qf.copy()
        cal_snap = tuple(a.copy() for a in cal)

        try:
            pair1 = self.call_encode(mod, qp, qs, qf, cal, tmpdir)
            ok, msg = validate_streams(pair1, 1, 7)
            self.record(fam, "min_dims_B1_T7_C64_format", ok, msg)
        except Exception as exc:
            self.record(fam, "min_dims_B1_T7_C64_format", False, f"{type(exc).__name__}: {exc}")
            return

        mut_ok = (
            arrays_identical(qp, qp_snap)
            and arrays_identical(qs, qs_snap)
            and arrays_identical(qf, qf_snap)
            and all(arrays_identical(a, b) for a, b in zip(cal, cal_snap))
        )
        self.record(
            fam,
            "input_immutability",
            mut_ok,
            "inputs unmodified" if mut_ok else "Candidate mutated input arrays",
        )

        # Determinism & no cross-call state leakage: run a different regime in between
        cfg_other = dict(specs[2])
        cfg_other.update(B=4, T=11, C=64)
        (op, osig, ofl, _), ocal = sample_run(99002, cfg_other)
        try:
            _ = self.call_encode(mod, op, osig, ofl, ocal, tmpdir)
            pair2 = self.call_encode(mod, qp_snap.copy(), qs_snap.copy(), qf_snap.copy(), tuple(a.copy() for a in cal_snap), tmpdir)
            ok2, msg2 = validate_streams(pair2, 1, 7)
            if not ok2:
                self.record(fam, "determinism_and_statelessness", False, msg2)
            else:
                diff_l = float(np.max(np.abs(pair1[0] - pair2[0])))
                diff_r = float(np.max(np.abs(pair1[1] - pair2[1])))
                det_ok = max(diff_l, diff_r) <= CAUSAL_ATOL
                self.record(
                    fam,
                    "determinism_and_statelessness",
                    det_ok,
                    f"max_abs_diff={max(diff_l, diff_r):.2e}",
                )
        except Exception as exc:
            self.record(fam, "determinism_and_statelessness", False, f"{type(exc).__name__}: {exc}")

        # Case 2: All-NaN query read + extreme negative/positive amplitudes + all-True interior flags
        cfg_edge = dict(specs[3])
        cfg_edge.update(B=4, T=15, C=80)
        (ep, esig, efl, _), ecal = sample_run(99003, cfg_edge)
        esig[0, :, :] = np.nan  # 100% dropped read
        esig[1, :, :] = esig[1, :, :] * 50.0 - 200.0  # extreme negative/large signal
        esig[2, 0, :] = np.nan
        esig[2, -1, :] = np.nan  # both endpoints dropped
        efl[3, 1:, :] = True
        efl[3, 0, :] = False  # all interior flags True
        try:
            epair = self.call_encode(mod, ep, esig, efl, ecal, tmpdir)
            eok, emsg = validate_streams(epair, 4, 15)
            self.record(fam, "edge_all_nan_extreme_amp_all_flags", eok, emsg)
        except Exception as exc:
            self.record(fam, "edge_all_nan_extreme_amp_all_flags", False, f"{type(exc).__name__}: {exc}")

    def run_causality_and_independence_probes(self, mod, tmpdir):
        fam = "F2_causality_anticausality_read_independence"
        specs = get_12_run_specs()
        cfg = dict(specs[2])
        cfg.update(B=8, T=18, C=96)
        (qp, qs, qf, _), cal = sample_run(99101, cfg)

        try:
            base_l, base_r = self.call_encode(mod, qp.copy(), qs.copy(), qf.copy(), tuple(a.copy() for a in cal), tmpdir)
            ok, msg = validate_streams((base_l, base_r), 8, 18)
            if not ok:
                self.record(fam, "probe_baseline_valid", False, msg)
                return
        except Exception as exc:
            self.record(fam, "probe_baseline_valid", False, f"{type(exc).__name__}: {exc}")
            return

        # 1. Left-stream causality probe (finite + NaN flips at future positions j > i)
        # Check multiple cut indices including j = T-1 (catches read-wide normalization and unused-endpoint leakage)
        max_left_leak = 0.0
        left_ok = True
        left_err = ""
        for cut in (1, 5, 10, 17):
            qs_pert = qs.copy()
            # Perturb reads 0..3 with huge finite shift at [cut:] and reads 4..7 with NaN/finite flips at [cut:]
            qs_pert[0:4, cut:, :] = np.where(np.isfinite(qs_pert[0:4, cut:, :]), qs_pert[0:4, cut:, :] * -3.5 + 42.0, 17.5)
            qs_pert[4:8, cut:, :] = np.nan
            try:
                pl, _ = self.call_encode(mod, qp.copy(), qs_pert, qf.copy(), tuple(a.copy() for a in cal), tmpdir)
                ok_p, msg_p = validate_streams((pl, base_r), 8, 18)
                if not ok_p:
                    left_ok = False
                    left_err = f"cut={cut}: {msg_p}"
                    break
                # left[:, :cut, :] depends only on signal[:, :cut, :], must be identical!
                leak = float(np.max(np.abs(pl[:, :cut, :] - base_l[:, :cut, :])))
                max_left_leak = max(max_left_leak, leak)
                if leak > CAUSAL_ATOL:
                    left_ok = False
                    left_err = f"cut={cut} max_leak={leak:.3e} > {CAUSAL_ATOL}"
                    break
            except Exception as exc:
                left_ok = False
                left_err = f"cut={cut}: {type(exc).__name__}: {exc}"
                break

        self.record(
            fam,
            "left_stream_strict_causality",
            left_ok,
            f"max_leak={max_left_leak:.2e}" if left_ok else left_err,
        )

        # 2. Right-stream anti-causality probe (finite + NaN flips at past positions j < i)
        # Check multiple cut indices including cut = 0 (perturbing t=0 must not affect right[:, 1:, :])
        max_right_leak = 0.0
        right_ok = True
        right_err = ""
        for cut in (0, 6, 12, 16):
            qs_pert = qs.copy()
            qs_pert[0:4, : cut + 1, :] = np.where(
                np.isfinite(qs_pert[0:4, : cut + 1, :]),
                qs_pert[0:4, : cut + 1, :] * -4.0 - 35.0,
                -19.0,
            )
            qs_pert[4:8, : cut + 1, :] = np.nan
            try:
                _, pr = self.call_encode(mod, qp.copy(), qs_pert, qf.copy(), tuple(a.copy() for a in cal), tmpdir)
                ok_p, msg_p = validate_streams((base_l, pr), 8, 18)
                if not ok_p:
                    right_ok = False
                    right_err = f"cut={cut}: {msg_p}"
                    break
                # right[:, cut+1:, :] depends only on signal[:, cut+1:, :], must be identical!
                leak = float(np.max(np.abs(pr[:, cut + 1 :, :] - base_r[:, cut + 1 :, :])))
                max_right_leak = max(max_right_leak, leak)
                if leak > CAUSAL_ATOL:
                    right_ok = False
                    right_err = f"cut={cut} max_leak={leak:.3e} > {CAUSAL_ATOL}"
                    break
            except Exception as exc:
                right_ok = False
                right_err = f"cut={cut}: {type(exc).__name__}: {exc}"
                break

        self.record(
            fam,
            "right_stream_strict_anticausality",
            right_ok,
            f"max_leak={max_right_leak:.2e}" if right_ok else right_err,
        )

        # 3. Read independence & re-batching probe (including unused endpoints left[:, T-1, :] and right[:, 0, :]!)
        max_indep_diff = 0.0
        indep_ok = True
        indep_err = ""
        try:
            # Evaluate reads 0, 3, 7 individually (B=1) and compare ALL T positions (including endpoints!)
            for idx in (0, 3, 7):
                sl, sr = self.call_encode(
                    mod,
                    qp[idx : idx + 1].copy(),
                    qs[idx : idx + 1].copy(),
                    qf[idx : idx + 1].copy(),
                    tuple(a.copy() for a in cal),
                    tmpdir,
                )
                ok_s, msg_s = validate_streams((sl, sr), 1, 18)
                if not ok_s:
                    indep_ok = False
                    indep_err = f"single read {idx}: {msg_s}"
                    break
                dl = float(np.max(np.abs(sl[0] - base_l[idx])))
                dr = float(np.max(np.abs(sr[0] - base_r[idx])))
                max_indep_diff = max(max_indep_diff, dl, dr)
                if max(dl, dr) > CAUSAL_ATOL:
                    indep_ok = False
                    indep_err = f"single read {idx} diff_l={dl:.3e} diff_r={dr:.3e} > {CAUSAL_ATOL}"
                    break

            # Also check read 0 when companion reads in batch are replaced by extreme values & all-NaNs
            if indep_ok:
                qs_mix = qs.copy()
                qs_mix[1:5, :, :] = 250.0
                qs_mix[5:8, :, :] = np.nan
                ml, mr = self.call_encode(
                    mod, qp.copy(), qs_mix, qf.copy(), tuple(a.copy() for a in cal), tmpdir
                )
                dl = float(np.max(np.abs(ml[0] - base_l[0])))
                dr = float(np.max(np.abs(mr[0] - base_r[0])))
                max_indep_diff = max(max_indep_diff, dl, dr)
                if max(dl, dr) > CAUSAL_ATOL:
                    indep_ok = False
                    indep_err = f"adversarial batch companion leak diff_l={dl:.3e} diff_r={dr:.3e}"
        except Exception as exc:
            indep_ok = False
            indep_err = f"{type(exc).__name__}: {exc}"

        self.record(
            fam,
            "query_read_independence_and_endpoints",
            indep_ok,
            f"max_diff={max_indep_diff:.2e}" if indep_ok else indep_err,
        )

    def run_12_hidden_runs(self, mod, tmpdir):
        specs = get_12_run_specs()
        ref_fusion = ReferenceFusion()
        per_run_scores = []

        for spec in specs:
            fam = spec["family"]
            name = spec["name"]
            (qp, qs, qf, qst), cal = sample_run(spec["seed"], spec)
            B, T = qp.shape[0], qs.shape[1]

            try:
                t0 = time.perf_counter()
                pair = self.call_encode(mod, qp, qs, qf, cal, tmpdir)
                dt = time.perf_counter() - t0
                ok, msg = validate_streams(pair, B, T)
                if not ok:
                    self.record(fam, name, False, f"Invalid stream output: {msg}")
                    return
                left, right = pair
                with torch.no_grad():
                    cat = torch.from_numpy(np.concatenate([left, right], axis=1))
                    fused = ref_fusion(cat).numpy()
                if not np.isfinite(fused).all():
                    self.record(fam, name, False, "Non-finite fused logits")
                    return
                scores = score_run(fused, qp, qst)
            except Exception as exc:
                self.record(fam, name, False, f"{type(exc).__name__}: {exc}")
                return

            per_run_scores.append((name, scores, dt))
            run_fails = [
                f"{k}={scores[k]:.4f}>{LIMITS_MAX[k]}"
                for k in ("s", "h", "d0", "d_pos", "nuc")
                if scores[k] > LIMITS_MAX[k]
            ]
            self.record(
                fam,
                name,
                len(run_fails) == 0,
                f"s={scores['s']:.4f} h={scores['h']:.4f} d0={scores['d0']:.4f} d+={scores['d_pos']:.4f} nuc={scores['nuc']:.4f} ({dt:.2f}s)"
                + ("" if not run_fails else f" | EXCEEDED: {', '.join(run_fails)}"),
                extra={"scores": scores, "sec": round(dt, 3)},
            )

        # Aggregate 12-run mean SLAs, worst-run SLAs, and resource budget
        fam_agg = "F9_aggregate_12run_slas_and_resources"
        means = {k: float(np.mean([r[k] for _, r, _ in per_run_scores])) for k in LIMITS_MEAN}
        maxes = {k: float(np.max([r[k] for _, r, _ in per_run_scores])) for k in LIMITS_MAX}
        self.metrics = {
            "means": means,
            "maxes": maxes,
            "per_run": {name: sc for name, sc, _ in per_run_scores},
        }

        for k in ("s", "h", "d0", "d_pos", "nuc"):
            lim_m = LIMITS_MEAN[k]
            lim_x = LIMITS_MAX[k]
            hdrm_m = (1.0 - means[k] / lim_m) * 100.0
            hdrm_x = (1.0 - maxes[k] / lim_x) * 100.0
            self.record(
                fam_agg,
                f"mean_{k}_sla",
                means[k] <= lim_m,
                f"{means[k]:.5f} <= {lim_m:.4f} (headroom {hdrm_m:+.1f}%)",
            )
            self.record(
                fam_agg,
                f"max_{k}_sla",
                maxes[k] <= lim_x,
                f"{maxes[k]:.5f} <= {lim_x:.4f} (headroom {hdrm_x:+.1f}%)",
            )

        peak_rss = get_peak_rss_mib()
        self.record(
            fam_agg,
            "memory_budget_3gib",
            peak_rss <= MAX_RSS_MIB,
            f"peak_rss={peak_rss:.1f} MiB <= {MAX_RSS_MIB:.0f} MiB",
        )


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    runner = VerifierRunner()
    tmpdir = tempfile.mkdtemp(prefix="bme_verify_")
    try:
        mod = runner.load_isolated_candidate(tmpdir)
        if mod is not None:
            runner.run_interface_and_edge_cases(mod, tmpdir)
            runner.run_causality_and_independence_probes(mod, tmpdir)
            runner.run_12_hidden_runs(mod, tmpdir)
    except Exception:
        runner.record("F0_contract_prefix_and_import", "unexpected_verifier_error", False, traceback.format_exc()[-500:])
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    elapsed = time.perf_counter() - t_start
    total = len(runner.cases)
    passed = sum(1 for c in runner.cases if c["passed"])
    failed = total - passed
    # Require full completion of all 10 families (F0..F9) and 100% pass rate
    all_families_present = len(runner.families) == 10
    reward = 1.0 if (total > 0 and failed == 0 and all_families_present) else 0.0

    summary = {
        "reward": reward,
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": runner.families,
        "metrics": runner.metrics,
        "peak_rss_mib": round(get_peak_rss_mib(), 2),
        "elapsed_sec": round(elapsed, 3),
        "cases": runner.cases,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(f"VERIFIER DONE: reward={reward:.1f} pass={passed}/{total} elapsed={elapsed:.2f}s rss={summary['peak_rss_mib']:.1f}MiB")


if __name__ == "__main__":
    main()
