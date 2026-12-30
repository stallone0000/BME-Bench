"""Blind independent verifier for the visual fMRI adapter benchmark."""

import ast
import hashlib
import json
import os
import pickle
import resource
import select
import struct
import subprocess
import sys
import time
import traceback

import numpy as np

# Parent imports ONLY /tests and /opt/frozen (NEVER /workspace)
sys.path.insert(0, "/tests")
sys.path.insert(0, "/opt/frozen")

from phantoms import (  # noqa: E402
    REGIMES,
    build_maps,
    compute_clean_bold,
    generate_subject,
    make_smoke_fixture,
    rel_l2,
    spatial_diffs,
)

# Normative CONTRACT.md limits (inclusive on unrounded values)
LIMITS_POOLED = {
    "W": 0.0265,
    "X": 0.232,
    "dX": 0.369,
    "BOLD": 0.0653,
    "C": 0.150,
}
LIMITS_REGIME = {
    "W": 0.0355,
    "X": 0.268,
    "dX": 0.441,
    "BOLD": 0.0759,
    "C": 0.175,
}
MEMORY_LIMIT_MIB = 3072.0
PER_CALL_TIMEOUT_SEC = 45.0


def _parent_peak_rss_mib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _normalized_ast_dump(path, strip_methods):
    """Parse Python source and strip ONLY the specified ClassName.method_name bodies."""
    with open(path, "r", encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src, filename=path)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in strip_methods:
            allowed = strip_methods[node.name]
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in allowed:
                    item.body = []
    return ast.dump(tree, include_attributes=False)


def _check_ast_integrity():
    specs = [
        ("base_encoders.py", {}),
        ("prf.py", {}),
        ("brain_moe_encoder.py", {"BrainMoEMulti": {"calibrate", "recover"}}),
        ("routers.py", {"ExpertRouter": {"subject_maps"}}),
    ]
    mismatches = []
    for fname, strip_map in specs:
        ws_path = os.path.join("/workspace", fname)
        fr_path = os.path.join("/opt/frozen", fname)
        if not os.path.isfile(ws_path):
            mismatches.append(f"Missing {ws_path}")
            continue
        try:
            d_ws = _normalized_ast_dump(ws_path, strip_map)
            d_fr = _normalized_ast_dump(fr_path, strip_map)
            if d_ws != d_fr:
                mismatches.append(f"AST mismatch outside permitted method bodies in {fname}")
        except Exception as exc:
            mismatches.append(f"AST parse error in {fname}: {exc}")
    return len(mismatches) == 0, mismatches


class WorkerClient:
    def __init__(self):
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = "/workspace"
        self.proc = subprocess.Popen(
            [sys.executable, "/tests/worker_runner.py"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd="/workspace",
            env=env,
        )
        self.peak_rss_mib = 0.0
        init_resp = self._recv(timeout=30.0)
        if not init_resp.get("ok"):
            raise RuntimeError(init_resp.get("error", "Worker failed to start"))

    def _read_exact(self, n, deadline):
        buf = bytearray()
        fd = self.proc.stdout.fileno()
        while len(buf) < n:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("Worker timed out")
            rlist, _, _ = select.select([fd], [], [], rem)
            if not rlist:
                raise TimeoutError("Worker timed out")
            chunk = os.read(fd, n - len(buf))
            if not chunk:
                err_tail = self.proc.stderr.read().decode("utf-8", errors="replace")[-1500:]
                raise EOFError(f"Worker exited unexpectedly. stderr:\n{err_tail}")
            buf.extend(chunk)
        return bytes(buf)

    def _recv(self, timeout=PER_CALL_TIMEOUT_SEC):
        deadline = time.monotonic() + timeout
        hdr = self._read_exact(8, deadline)
        (length,) = struct.unpack(">Q", hdr)
        payload = self._read_exact(length, deadline)
        resp = pickle.loads(payload)
        if "rss_mib" in resp:
            self.peak_rss_mib = max(self.peak_rss_mib, float(resp["rss_mib"]))
        return resp

    def call(self, req, timeout=PER_CALL_TIMEOUT_SEC):
        payload = pickle.dumps(req, protocol=pickle.HIGHEST_PROTOCOL)
        self.proc.stdin.write(struct.pack(">Q", len(payload)))
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()
        return self._recv(timeout=timeout)

    def close(self):
        try:
            if self.proc.poll() is None:
                self.call({"cmd": "shutdown"}, timeout=5.0)
        except Exception:
            pass
        try:
            self.proc.kill()
            self.proc.wait(timeout=5.0)
        except Exception:
            pass


def _is_native_ndarray(arr, expected_shape, expected_dtype):
    return (
        type(arr) is np.ndarray
        and arr.shape == expected_shape
        and arr.dtype == expected_dtype
        and arr.flags["C_CONTIGUOUS"]
        and bool(np.isfinite(arr).all())
    )


def main():
    t_start = time.monotonic()
    cases = []
    families = {}
    regimes_out = {}
    summary = {}

    def add_case(family, cid, passed, detail=""):
        cases.append({"id": cid, "family": family, "passed": bool(passed), "detail": detail})
        f = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        f["total"] += 1
        if passed:
            f["pass"] += 1
        else:
            f["fail"] += 1

    # Load frozen reference probe from /opt/frozen
    import brain_moe_encoder as frozen_bme

    frozen_model = frozen_bme.instrument()
    frozen_sd_hashes = {}
    for k, v in frozen_model.state_dict().items():
        arr = v.detach().cpu().numpy()
        frozen_sd_hashes[k] = (
            arr.shape,
            str(arr.dtype),
            hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest(),
        )

    # ---------------- F1: AST & Frozen Probe Integrity ----------------
    ast_ok, ast_errs = _check_ast_integrity()
    add_case("F1_integrity_and_ast", "ast_exact_match", ast_ok, "; ".join(ast_errs) if ast_errs else "OK")

    worker = None
    try:
        worker = WorkerClient()
        meta = worker.call({"cmd": "check_meta"}, timeout=20.0)
        if not meta.get("ok"):
            add_case("F1_integrity_and_ast", "frozen_probe_weights", False, meta.get("error", "meta failed"))
        else:
            sd_match = (not meta["training"]) and (meta["state_hashes"] == frozen_sd_hashes)
            add_case(
                "F1_integrity_and_ast",
                "frozen_probe_weights",
                sd_match,
                "OK" if sd_match else f"training={meta['training']} or state_dict mismatch",
            )
    except Exception as exc:
        add_case("F1_integrity_and_ast", "frozen_probe_weights", False, f"Worker init failed: {exc}")

    # ---------------- F2: Interface, Immutability, Anti-Bypass, Determinism ----------------
    if worker is not None:
        # 2a. Smoke shape-only fixture
        try:
            sm_loc, sm_scn = make_smoke_fixture()
            resp = worker.call({"cmd": "run_full", "localizer": sm_loc, "scan": sm_scn, "readonly": True}, timeout=25.0)
            if not resp.get("ok"):
                add_case("F2_interface_and_contract_guards", "smoke_shape_interface", False, resp.get("error", ""))
            else:
                W, M, O, X, C = resp["result"]
                ok = (
                    _is_native_ndarray(W, (6, 2), np.float64)
                    and _is_native_ndarray(M, (1, 6, 128), np.float64)
                    and _is_native_ndarray(O, (1, 1), np.int64)
                    and _is_native_ndarray(X, (4, 128), np.float64)
                    and _is_native_ndarray(C, (4, 4, 32), np.float64)
                    and (not resp["mutated"])
                )
                add_case(
                    "F2_interface_and_contract_guards",
                    "smoke_shape_interface",
                    ok,
                    "OK" if ok else f"shapes/dtypes/mutated invalid: mutated={resp['mutated']}",
                )
        except Exception as exc:
            add_case("F2_interface_and_contract_guards", "smoke_shape_interface", False, str(exc))

        # 2b. Component isolation & anti-bypass (on a dedicated hidden check subject)
        try:
            c_loc, c_scn, _ = generate_subject(REGIMES[0], seed=990101)
            rng_p = np.random.default_rng(777)
            W_probe = np.ascontiguousarray(rng_p.uniform(-1.2, 1.2, size=(384, 2)), dtype=np.float64)
            M_expected = build_maps(c_scn["xy"], c_scn["sigma"], c_scn["gaze"], W_probe)
            resp = worker.call(
                {"cmd": "run_components", "localizer": c_loc, "scan": c_scn, "W_probe": W_probe},
                timeout=60.0,
            )
            if not resp.get("ok"):
                add_case("F2_interface_and_contract_guards", "component_maps_and_antibypass", False, resp.get("error", ""))
            else:
                W_cal = resp["W_cal"]
                M_pr = resp["M_probe"]
                O_pos, X_pos = resp["O_pos"], resp["X_pos"]
                O_neg, X_neg = resp["O_neg"], resp["X_neg"]
                map_err = float(np.max(np.abs(M_pr - M_expected))) if M_pr.shape == M_expected.shape else float("inf")
                norm_pos = float(np.linalg.norm(X_pos))
                sign_sym_err = float(np.linalg.norm(X_neg + X_pos) / max(norm_pos, 1e-12))
                diff_from_pos = float(np.linalg.norm(X_neg - X_pos) / max(norm_pos, 1e-12))
                ok_comp = (
                    _is_native_ndarray(W_cal, (384, 2), np.float64)
                    and _is_native_ndarray(M_pr, (25, 384, 128), np.float64)
                    and map_err <= 1e-9
                    and norm_pos > 1e-3
                    and bool(np.array_equal(O_pos, O_neg))
                    and sign_sym_err <= 0.05
                    and diff_from_pos >= 1.5
                )
                add_case(
                    "F2_interface_and_contract_guards",
                    "component_maps_and_antibypass",
                    ok_comp,
                    f"map_err={map_err:.2e}, O_eq={np.array_equal(O_pos, O_neg)}, sym_err={sign_sym_err:.4f}, flip_diff={diff_from_pos:.4f}",
                )
        except Exception as exc:
            add_case("F2_interface_and_contract_guards", "component_maps_and_antibypass", False, str(exc))
    else:
        add_case("F2_interface_and_contract_guards", "smoke_shape_interface", False, "Worker unavailable")
        add_case("F2_interface_and_contract_guards", "component_maps_and_antibypass", False, "Worker unavailable")

    # ---------------- F3-F7: 12 Regimes x 2 Subjects = 24 Scored Subjects ----------------
    regime_metric_means = []
    first_sub_cache = None
    all_24_ran = True
    n_exact_O = 0

    for ri, cfg in enumerate(REGIMES):
        rname = cfg["name"]
        sub_metrics = []
        sub_records = []
        for si in range(2):
            sid = f"{rname}_s{si}"
            seed = 510000 + ri * 31 + si * 7
            loc, scn, truth = generate_subject(cfg, seed=seed)
            C_true = frozen_model.condition(truth["X"], scn["context"])

            if worker is None:
                all_24_ran = False
                add_case("F3_hard_invariants_and_registration", f"hard_{sid}", False, "Worker unavailable")
                continue

            try:
                resp = worker.call({"cmd": "run_full", "localizer": loc, "scan": scn, "readonly": True}, timeout=PER_CALL_TIMEOUT_SEC)
            except Exception as exc:
                all_24_ran = False
                add_case("F3_hard_invariants_and_registration", f"hard_{sid}", False, f"Call error: {exc}")
                # Restart worker if it crashed/timed out so remaining checks still report cleanly
                worker.close()
                try:
                    worker = WorkerClient()
                except Exception:
                    worker = None
                continue

            if not resp.get("ok"):
                all_24_ran = False
                add_case("F3_hard_invariants_and_registration", f"hard_{sid}", False, resp.get("error", "error")[-400:])
                continue

            W, M, O, X, C = resp["result"]
            mutated = bool(resp["mutated"])

            # Hard checks
            shape_ok = (
                _is_native_ndarray(W, (384, 2), np.float64)
                and _is_native_ndarray(M, (25, 384, 128), np.float64)
                and _is_native_ndarray(O, (3, 2), np.int64)
                and _is_native_ndarray(X, (48, 128), np.float64)
                and _is_native_ndarray(C, (4, 48, 32), np.float64)
            )
            if not shape_ok:
                all_24_ran = False
                add_case("F3_hard_invariants_and_registration", f"hard_{sid}", False, "Invalid shape/dtype/contiguity/finiteness")
                continue

            w_bound = float(np.max(np.abs(W)))
            x_bound = float(np.max(np.abs(X)))
            M_exact = build_maps(scn["xy"], scn["sigma"], scn["gaze"], W)
            map_max_err = float(np.max(np.abs(M - M_exact)))
            C_ref = frozen_model.condition(X, scn["context"])
            c_max_err = float(np.max(np.abs(C - C_ref)))
            o_exact = bool(np.array_equal(O, truth["O"]))
            if o_exact:
                n_exact_O += 1

            hard_ok = (
                (not mutated)
                and (w_bound <= 2.0)
                and (x_bound <= 8.0)
                and (map_max_err <= 1e-9)
                and (c_max_err <= 1e-8)
                and o_exact
            )
            add_case(
                "F3_hard_invariants_and_registration",
                f"hard_{sid}",
                hard_ok,
                f"mut={mutated} |W|={w_bound:.3f} |X|={x_bound:.3f} map_err={map_max_err:.2e} c_err={c_max_err:.2e} O_exact={o_exact}",
            )

            # Quantitative metrics (only meaningful when shapes valid)
            # Clip O safely into [0, 4] for clean BOLD metric reporting if O was out of range
            O_safe = np.clip(O, 0, 4)
            B_hat = compute_clean_bold(scn, M, O_safe, X)
            m_dict = {
                "W": rel_l2(W, truth["W"]),
                "X": rel_l2(X, truth["X"]),
                "dX": rel_l2(spatial_diffs(X), spatial_diffs(truth["X"])),
                "BOLD": rel_l2(B_hat, truth["clean_bold"]),
                "C": rel_l2(C, C_true),
            }
            sub_metrics.append(m_dict)
            sub_records.append({"subject": sid, "O_exact": o_exact, **m_dict})

            if ri == 0 and si == 0:
                first_sub_cache = (cfg, seed, (W.copy(), M.copy(), O.copy(), X.copy(), C.copy()))

        if len(sub_metrics) == 2:
            rmean = {k: 0.5 * (sub_metrics[0][k] + sub_metrics[1][k]) for k in LIMITS_POOLED}
            regime_metric_means.append((rname, rmean))
            regimes_out[rname] = {"mean": rmean, "subjects": sub_records}
        else:
            all_24_ran = False
            regimes_out[rname] = {"mean": None, "subjects": sub_records}

    # Determinism & statelessness check: re-run first subject AFTER all 24 subjects in same worker!
    if worker is not None and first_sub_cache is not None:
        try:
            cfg0, seed0, prev_out = first_sub_cache
            loc0, scn0, _ = generate_subject(cfg0, seed=seed0)
            resp0 = worker.call({"cmd": "run_full", "localizer": loc0, "scan": scn0, "readonly": True}, timeout=PER_CALL_TIMEOUT_SEC)
            if not resp0.get("ok"):
                add_case("F2_interface_and_contract_guards", "determinism_and_statelessness", False, resp0.get("error", ""))
            else:
                diffs = [float(np.max(np.abs(a - b))) for a, b in zip(resp0["result"], prev_out)]
                max_d = max(diffs)
                det_ok = max_d <= 1e-12
                add_case(
                    "F2_interface_and_contract_guards",
                    "determinism_and_statelessness",
                    det_ok,
                    f"max_abs_diff={max_d:.2e}",
                )
        except Exception as exc:
            add_case("F2_interface_and_contract_guards", "determinism_and_statelessness", False, str(exc))
    else:
        add_case("F2_interface_and_contract_guards", "determinism_and_statelessness", False, "Skipped due to earlier failure")

    # Memory check
    worker_rss = worker.peak_rss_mib if worker is not None else 0.0
    if worker is not None:
        worker.close()
    total_rss = _parent_peak_rss_mib() + worker_rss
    add_case(
        "F2_interface_and_contract_guards",
        "memory_budget_3gib",
        total_rss <= MEMORY_LIMIT_MIB,
        f"parent+worker_peak_rss={total_rss:.1f} MiB (limit {MEMORY_LIMIT_MIB:.0f} MiB)",
    )

    # Quantitative SLA checks across all 12 regimes (F4, F5, F6, F7)
    metric_to_family = {
        "W": "F4_calibration_accuracy_W",
        "X": "F5_field_and_gradient_recovery_X_dX",
        "dX": "F5_field_and_gradient_recovery_X_dX",
        "BOLD": "F6_clean_test_bold_consistency",
        "C": "F7_frozen_probe_conditioning_C",
    }

    if len(regime_metric_means) == len(REGIMES) and all_24_ran:
        pooled_vals = {}
        maxreg_vals = {}
        headrooms = {}
        for k in ("W", "X", "dX", "BOLD", "C"):
            vals = [rm[k] for _, rm in regime_metric_means]
            p_val = float(np.mean(vals))
            m_val = float(np.max(vals))
            worst_r = regime_metric_means[int(np.argmax(vals))][0]
            pooled_vals[k] = p_val
            maxreg_vals[k] = m_val
            headrooms[k] = {
                "pooled_pct": (1.0 - p_val / LIMITS_POOLED[k]) * 100.0,
                "max_regime_pct": (1.0 - m_val / LIMITS_REGIME[k]) * 100.0,
                "worst_regime": worst_r,
            }
            fam = metric_to_family[k]
            add_case(
                fam,
                f"pooled_{k}",
                p_val <= LIMITS_POOLED[k],
                f"{p_val:.6f} <= {LIMITS_POOLED[k]} (headroom {headrooms[k]['pooled_pct']:+.1f}%)",
            )
            add_case(
                fam,
                f"max_regime_{k}",
                m_val <= LIMITS_REGIME[k],
                f"{m_val:.6f} <= {LIMITS_REGIME[k]} at {worst_r} (headroom {headrooms[k]['max_regime_pct']:+.1f}%)",
            )
        summary = {
            "exact_O_count": n_exact_O,
            "total_subjects": 2 * len(REGIMES),
            "pooled": pooled_vals,
            "max_regime": maxreg_vals,
            "headrooms": headrooms,
            "elapsed_sec": round(time.monotonic() - t_start, 2),
            "peak_rss_mib": round(total_rss, 1),
        }
    else:
        for k in ("W", "X", "dX", "BOLD", "C"):
            fam = metric_to_family[k]
            add_case(fam, f"pooled_{k}", False, "Incomplete subject evaluation")
            add_case(fam, f"max_regime_{k}", False, "Incomplete subject evaluation")
        summary = {
            "exact_O_count": n_exact_O,
            "total_subjects": 2 * len(REGIMES),
            "elapsed_sec": round(time.monotonic() - t_start, 2),
            "peak_rss_mib": round(total_rss, 1),
            "incomplete": True,
        }

    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    os.makedirs("/logs/verifier", exist_ok=True)
    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "summary": summary,
        "regimes": regimes_out,
        "cases": cases,
    }
    with open("/logs/verifier/results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as fh:
        fh.write(f"{reward:.1f}\n")

    print(f"Verifier complete: pass={passed}/{total} fail={failed} reward={reward:.1f} elapsed={summary['elapsed_sec']}s")
    if "pooled" in summary:
        for k in ("W", "X", "dX", "BOLD", "C"):
            hp = summary["headrooms"][k]["pooled_pct"]
            hm = summary["headrooms"][k]["max_regime_pct"]
            print(
                f"  {k:4s}: pooled={summary['pooled'][k]:.5f} (lim {LIMITS_POOLED[k]}, {hp:+5.1f}%) | "
                f"max_reg={summary['max_regime'][k]:.5f} (lim {LIMITS_REGIME[k]}, {hm:+5.1f}%)"
            )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        os.makedirs("/logs/verifier", exist_ok=True)
        err = traceback.format_exc()
        with open("/logs/verifier/results.json", "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "counts": {"total": 1, "pass": 0, "fail": 1},
                    "families": {"F0_verifier_runtime": {"total": 1, "pass": 0, "fail": 1}},
                    "cases": [{"id": "verifier_crash", "family": "F0_verifier_runtime", "passed": False, "detail": err}],
                },
                fh,
                indent=2,
            )
        with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as fh:
            fh.write("0.0\n")
        sys.stderr.write(err)
        sys.exit(0)
