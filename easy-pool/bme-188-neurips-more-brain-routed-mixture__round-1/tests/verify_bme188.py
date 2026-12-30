"""Independent blind hidden verifier for visual fMRI field recovery.

Evaluates candidate adapter freshly inside an isolated worker subprocess against
CONTRACT.md hard gates, AST & frozen-probe integrity checks, component symmetry
anti-bypass verification, 12 adversarial biophysical regimes (36 subjects),
determinism/statelessness repeat check, and strict memory & timeout budgets.
"""
import ast
import copy
import hashlib
import importlib.util
import json
import os
import pickle
import resource
import select
import struct
import subprocess
import sys
import time
import numpy as np

from phantoms_hidden import (
    POOLED_LIMITS,
    REGIME_LIMITS,
    REGIMES,
    SUBJECTS_PER_REGIME,
    exact_maps,
    make_component_subject,
    make_smoke_fixture,
    make_subject,
    scored_subject_specs,
    simulate_run_clean,
    spatial_differences,
)

WORKSPACE_DIR = os.environ.get("BME188_WORKSPACE", "/workspace")
FROZEN_DIR = os.environ.get("BME188_FROZEN", "/opt/frozen")
LOG_DIR = os.environ.get("BME188_LOG_DIR", "/logs/verifier")
WORKER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker_hidden.py")

TIMEOUT_STARTUP = 30.0
TIMEOUT_PROBE = 20.0
TIMEOUT_SMOKE = 25.0
TIMEOUT_COMPONENT = 60.0
TIMEOUT_SUBJECT = 45.0
TIMEOUT_TOTAL = 600.0
MEMORY_LIMIT_MIB = 3072.0


def _verifier_peak_rss_mib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _normalize_ast(source, allowed_methods):
    """Parse source and replace body of allowed (ClassName, method_name) with pass."""
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and (node.name, item.name) in allowed_methods:
                    item.body = [ast.Pass()]
    return ast.dump(tree, include_attributes=False)


def check_ast_integrity():
    specs = [
        ("base_encoders.py", set()),
        ("prf.py", set()),
        ("brain_moe_encoder.py", {("BrainMoEMulti", "calibrate"), ("BrainMoEMulti", "recover")}),
        ("routers.py", {("ExpertRouter", "subject_maps")}),
    ]
    details = {}
    ok_all = True
    for fname, allowed in specs:
        ws_path = os.path.join(WORKSPACE_DIR, fname)
        fr_path = os.path.join(FROZEN_DIR, fname)
        if not os.path.isfile(ws_path):
            ok_all = False
            details[fname] = f"missing in workspace: {ws_path}"
            continue
        if not os.path.isfile(fr_path):
            ok_all = False
            details[fname] = f"missing frozen reference: {fr_path}"
            continue
        try:
            with open(ws_path, "r", encoding="utf-8") as fh:
                ws_src = fh.read()
            with open(fr_path, "r", encoding="utf-8") as fh:
                fr_src = fh.read()
            ws_norm = _normalize_ast(ws_src, allowed)
            fr_norm = _normalize_ast(fr_src, allowed)
            if ws_norm == fr_norm:
                details[fname] = "ok"
            else:
                ok_all = False
                details[fname] = "AST mismatch outside permitted method bodies"
        except SyntaxError as exc:
            ok_all = False
            details[fname] = f"SyntaxError: {exc}"
    return ok_all, details


def load_frozen_probe():
    """Load clean frozen BrainMoEMulti instance strictly from /opt/frozen."""
    saved_path = list(sys.path)
    saved_mods = {}
    target_names = ("base_encoders", "routers", "brain_moe_encoder", "prf")
    for name in target_names:
        if name in sys.modules:
            saved_mods[name] = sys.modules.pop(name)
    try:
        sys.path.insert(0, FROZEN_DIR)
        spec = importlib.util.spec_from_file_location(
            "brain_moe_encoder", os.path.join(FROZEN_DIR, "brain_moe_encoder.py")
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules["brain_moe_encoder"] = mod
        spec.loader.exec_module(mod)
        model = mod.instrument()

        params = {}
        for name, p in model.named_parameters():
            arr = np.ascontiguousarray(p.detach().cpu().numpy())
            params[name] = {
                "shape": tuple(int(d) for d in arr.shape),
                "dtype": str(arr.dtype),
                "requires_grad": bool(p.requires_grad),
                "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
            }
        buffers = {}
        for name, b in model.named_buffers():
            arr = np.ascontiguousarray(b.detach().cpu().numpy())
            buffers[name] = {
                "shape": tuple(int(d) for d in arr.shape),
                "dtype": str(arr.dtype),
                "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
            }
        return model, {"params": params, "buffers": buffers}
    finally:
        sys.path[:] = saved_path
        for name in target_names:
            sys.modules.pop(name, None)
        sys.modules.update(saved_mods)


class WorkerClient:
    def __init__(self):
        self.proc = None
        self.parent_tx = None
        self.parent_rx = None
        self.worker_peak_rss_mib = 0.0

    def start(self, timeout):
        c2p_r, c2p_w = os.pipe()
        p2c_r, p2c_w = os.pipe()
        env = os.environ.copy()
        env.update({
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
        })
        self.proc = subprocess.Popen(
            [
                sys.executable,
                WORKER_SCRIPT,
                "--rx-fd", str(p2c_r),
                "--tx-fd", str(c2p_w),
                "--workspace", WORKSPACE_DIR,
            ],
            pass_fds=(p2c_r, c2p_w),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=env,
        )
        os.close(p2c_r)
        os.close(c2p_w)
        self.parent_tx = p2c_w
        self.parent_rx = c2p_r
        msg = self._recv(timeout)
        if not msg.get("ok"):
            raise RuntimeError(f"Worker startup failed: {msg.get('error')}")
        self.worker_peak_rss_mib = max(self.worker_peak_rss_mib, float(msg.get("peak_rss_mib", 0.0)))

    def _read_exact(self, n, deadline):
        chunks = []
        rem = n
        while rem > 0:
            wait = deadline - time.monotonic()
            if wait <= 0:
                raise TimeoutError("Worker timed out")
            rlist, _, _ = select.select([self.parent_rx], [], [], wait)
            if not rlist:
                raise TimeoutError("Worker timed out")
            b = os.read(self.parent_rx, rem)
            if not b:
                raise EOFError("Worker process exited unexpectedly")
            chunks.append(b)
            rem -= len(b)
        return b"".join(chunks)

    def _recv(self, timeout):
        deadline = time.monotonic() + timeout
        hdr = self._read_exact(8, deadline)
        (size,) = struct.unpack("!Q", hdr)
        payload = self._read_exact(size, deadline)
        return pickle.loads(payload)

    def _send(self, obj, timeout):
        payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        buf = memoryview(struct.pack("!Q", len(payload)) + payload)
        deadline = time.monotonic() + timeout
        sent = 0
        total = len(buf)
        while sent < total:
            wait = deadline - time.monotonic()
            if wait <= 0:
                raise TimeoutError("Worker send timed out")
            _, wlist, _ = select.select([], [self.parent_tx], [], wait)
            if not wlist:
                raise TimeoutError("Worker send timed out")
            n = os.write(self.parent_tx, buf[sent:])
            if n <= 0:
                raise BrokenPipeError("Worker pipe broken")
            sent += n

    def call(self, req, timeout):
        t0 = time.monotonic()
        self._send(req, timeout)
        rem = max(0.05, timeout - (time.monotonic() - t0))
        resp = self._recv(rem)
        if "peak_rss_mib" in resp:
            self.worker_peak_rss_mib = max(self.worker_peak_rss_mib, float(resp["peak_rss_mib"]))
        if "snap" in resp and "peak_rss_mib" in resp["snap"]:
            self.worker_peak_rss_mib = max(self.worker_peak_rss_mib, float(resp["snap"]["peak_rss_mib"]))
        return resp

    def close(self):
        try:
            if self.proc is not None and self.proc.poll() is None and self.parent_tx is not None:
                try:
                    self.call({"cmd": "shutdown"}, 2.0)
                except Exception:
                    pass
        finally:
            for fd in (self.parent_tx, self.parent_rx):
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            self.parent_tx = None
            self.parent_rx = None
            if self.proc is not None:
                if self.proc.poll() is None:
                    self.proc.kill()
                try:
                    self.proc.wait(timeout=3.0)
                except Exception:
                    pass
                if self.proc.stderr is not None:
                    try:
                        self.proc.stderr.close()
                    except OSError:
                        pass
                self.proc = None


def _check_array_meta(meta, expected_shape, expected_dtype, label):
    errs = []
    if not meta.get("is_native_ndarray"):
        errs.append(f"{label}: not plain native np.ndarray ({meta.get('type_name')})")
    if meta.get("shape") != expected_shape:
        errs.append(f"{label}: shape {meta.get('shape')} != {expected_shape}")
    if meta.get("dtype") != expected_dtype:
        errs.append(f"{label}: dtype {meta.get('dtype')} != {expected_dtype}")
    if not meta.get("c_contiguous"):
        errs.append(f"{label}: not C-contiguous")
    if not meta.get("all_finite"):
        errs.append(f"{label}: contains non-finite values")
    return errs


def _verify_probe_snap(snap, ref_snap):
    errs = []
    if not snap.get("all_eval"):
        errs.append("probe not in eval mode")
    if snap.get("params") != ref_snap["params"]:
        errs.append("probe parameters modified")
    if snap.get("buffers") != ref_snap["buffers"]:
        errs.append("probe buffers modified")
    ws_real = os.path.realpath(WORKSPACE_DIR)
    for mod_name, fpath in snap.get("mod_files", {}).items():
        expected = os.path.realpath(os.path.join(ws_real, f"{mod_name}.py"))
        if fpath != expected:
            errs.append(f"module {mod_name} loaded from {fpath} != {expected}")
    return errs


def _rel_l2(a, b):
    denom = float(np.linalg.norm(b))
    if denom <= 0.0:
        raise ValueError("Zero norm reference denominator")
    return float(np.linalg.norm(a - b) / denom)


def main():
    t_start = time.monotonic()
    os.makedirs(LOG_DIR, exist_ok=True)
    cases = []
    families = {}
    worker = WorkerClient()

    def record(family, case_id, passed, info=None):
        passed = bool(passed)
        cases.append({
            "family": family,
            "id": case_id,
            "passed": passed,
            "info": info or {},
        })
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    metrics_summary = {}
    aborted_reason = None

    try:
        # 1. AST & file integrity
        ast_ok, ast_details = check_ast_integrity()
        record("ast_and_file_integrity", "ast_match_excluding_three_bodies", ast_ok, ast_details)

        # Load clean frozen reference probe
        ref_model, ref_snap = load_frozen_probe()

        # 2. Worker startup & initial probe check
        try:
            worker.start(TIMEOUT_STARTUP)
            record("worker_and_probe_integrity", "worker_startup", True, {"rss_mib": round(worker.worker_peak_rss_mib, 2)})
        except Exception as exc:
            record("worker_and_probe_integrity", "worker_startup", False, {"error": str(exc)})
            aborted_reason = f"worker startup failed: {exc}"

        if aborted_reason is None:
            try:
                resp = worker.call({"cmd": "probe_meta"}, TIMEOUT_PROBE)
                if not resp.get("ok"):
                    record("worker_and_probe_integrity", "probe_initial_integrity", False, {"error": resp.get("error")})
                else:
                    perrs = _verify_probe_snap(resp["snap"], ref_snap)
                    record("worker_and_probe_integrity", "probe_initial_integrity", len(perrs) == 0, {"errors": perrs})
            except Exception as exc:
                record("worker_and_probe_integrity", "probe_initial_integrity", False, {"error": str(exc)})
                aborted_reason = f"probe_meta failed: {exc}"

        # 3. Smoke fixture check
        if aborted_reason is None:
            loc_sm, scan_sm = make_smoke_fixture()
            try:
                t0 = time.monotonic()
                resp = worker.call({"cmd": "run_full", "localizer": loc_sm, "scan": scan_sm}, TIMEOUT_SMOKE)
                dt = time.monotonic() - t0
                if not resp.get("ok"):
                    record("smoke_interface_contract", "smoke_fixture", False, {"error": resp.get("error"), "sec": round(dt, 3)})
                else:
                    metas = resp["metas"]
                    errs = []
                    exp_shapes = [(6, 2), (1, 6, 128), (1, 1), (4, 128), (4, 4, 32)]
                    exp_dtypes = ["float64", "float64", "int64", "float64", "float64"]
                    labels = ["W", "M", "O", "X", "C"]
                    for meta, sh, dt_s, lab in zip(metas, exp_shapes, exp_dtypes, labels):
                        errs.extend(_check_array_meta(meta, sh, dt_s, lab))
                    record("smoke_interface_contract", "smoke_fixture", len(errs) == 0, {"errors": errs, "sec": round(dt, 3)})
            except Exception as exc:
                record("smoke_interface_contract", "smoke_fixture", False, {"error": str(exc)})
                aborted_reason = f"smoke failed: {exc}"

        # 4. Component anti-bypass & sign-symmetry check
        if aborted_reason is None:
            loc_c, scan_c, W_arb = make_component_subject()
            try:
                t0 = time.monotonic()
                resp = worker.call(
                    {"cmd": "run_component", "localizer": loc_c, "scan": scan_c, "W_arb": W_arb},
                    TIMEOUT_COMPONENT,
                )
                dt = time.monotonic() - t0
                if not resp.get("ok"):
                    record("component_anti_bypass_symmetry", "component_call", False, {"error": resp.get("error"), "sec": round(dt, 3)})
                else:
                    errs = []
                    errs.extend(_check_array_meta(resp["W_cal_meta"], (384, 2), "float64", "W_cal"))
                    errs.extend(_check_array_meta(resp["M_pos_meta"], (25, 384, 128), "float64", "M_pos"))
                    errs.extend(_check_array_meta(resp["O_pos_meta"], (3, 2), "int64", "O_pos"))
                    errs.extend(_check_array_meta(resp["X_pos_meta"], (48, 128), "float64", "X_pos"))
                    errs.extend(_check_array_meta(resp["O_neg_meta"], (3, 2), "int64", "O_neg"))
                    errs.extend(_check_array_meta(resp["X_neg_meta"], (48, 128), "float64", "X_neg"))

                    info = {"sec": round(dt, 3)}
                    if not errs:
                        M_exp = exact_maps(scan_c, W_arb)
                        m_err = float(np.max(np.abs(resp["M_pos"] - M_exp)))
                        info["map_max_abs_err"] = m_err
                        if m_err > 1e-9:
                            errs.append(f"component map err {m_err:.3e} > 1e-9")

                        O_pos, X_pos = resp["O_pos"], resp["X_pos"]
                        O_neg, X_neg = resp["O_neg"], resp["X_neg"]
                        o_eq = bool(np.array_equal(O_pos, O_neg))
                        norm_pos = float(np.linalg.norm(X_pos))
                        sym_sum = float(np.linalg.norm(X_neg + X_pos) / max(norm_pos, 1e-30))
                        sym_diff = float(np.linalg.norm(X_neg - X_pos) / max(norm_pos, 1e-30))
                        info.update({
                            "offsets_equal": o_eq,
                            "norm_X_pos": norm_pos,
                            "sum_ratio": sym_sum,
                            "diff_ratio": sym_diff,
                        })
                        if not o_eq:
                            errs.append("O_pos != O_neg")
                        if not (norm_pos > 1e-3):
                            errs.append(f"||X+||={norm_pos:.3e} <= 1e-3")
                        if sym_sum > 0.05:
                            errs.append(f"||X-+X+||/||X+||={sym_sum:.4f} > 0.05")
                        if sym_diff < 1.5:
                            errs.append(f"||X--X+||/||X+||={sym_diff:.4f} < 1.5")

                    info["errors"] = errs
                    record("component_anti_bypass_symmetry", "component_call", len(errs) == 0, info)
            except Exception as exc:
                record("component_anti_bypass_symmetry", "component_call", False, {"error": str(exc)})
                aborted_reason = f"component call failed: {exc}"

        # 5. Scored 12 regimes x 3 subjects = 36 subjects
        specs = scored_subject_specs()
        regime_errors = {r_name: {k: [] for k in POOLED_LIMITS} for r_name, _ in REGIMES}
        first_subj_saved = None
        subject_times = []

        if aborted_reason is None:
            for idx, (r_idx, r_name, s_idx, seed, cfg) in enumerate(specs):
                if time.monotonic() - t_start > TIMEOUT_TOTAL - 10.0:
                    aborted_reason = "global timeout reached before finishing all subjects"
                    record(r_name, f"subj_{s_idx}_timeout", False, {"error": aborted_reason})
                    break

                loc, scan, truth = make_subject(seed, cfg)
                try:
                    t0 = time.monotonic()
                    resp = worker.call({"cmd": "run_full", "localizer": loc, "scan": scan}, TIMEOUT_SUBJECT)
                    dt = time.monotonic() - t0
                    subject_times.append(dt)
                except Exception as exc:
                    record(r_name, f"subj_{s_idx}_exec", False, {"error": str(exc)})
                    aborted_reason = f"subject {r_name}[{s_idx}] crashed/timed out: {exc}"
                    break

                if not resp.get("ok"):
                    record(r_name, f"subj_{s_idx}_exec", False, {"error": resp.get("error"), "sec": round(dt, 3)})
                    continue

                metas = resp["metas"]
                arrs = resp["arrays"]
                errs = []
                exp_shapes = [(384, 2), (25, 384, 128), (3, 2), (48, 128), (4, 48, 32)]
                exp_dtypes = ["float64", "float64", "int64", "float64", "float64"]
                labels = ["W", "M", "O", "X", "C"]
                for meta, sh, dt_s, lab in zip(metas, exp_shapes, exp_dtypes, labels):
                    errs.extend(_check_array_meta(meta, sh, dt_s, lab))

                subj_info = {"sec": round(dt, 3)}
                if not errs:
                    W_sub, M_sub, O_sub, X_sub, C_sub = arrs
                    if idx == 0:
                        first_subj_saved = (seed, cfg, [a.copy() for a in arrs])

                    max_w = float(np.max(np.abs(W_sub)))
                    max_x = float(np.max(np.abs(X_sub)))
                    if max_w > 2.0:
                        errs.append(f"max|W|={max_w:.4f} > 2.0")
                    if max_x > 8.0:
                        errs.append(f"max|X|={max_x:.4f} > 8.0")

                    M_exp = exact_maps(scan, W_sub)
                    map_err = float(np.max(np.abs(M_sub - M_exp)))
                    if map_err > 1e-9:
                        errs.append(f"map_err={map_err:.3e} > 1e-9")

                    o_exact = bool(np.array_equal(O_sub, truth["O"]))
                    if not o_exact:
                        errs.append(f"O mismatch: got {O_sub.tolist()}, true {truth['O'].tolist()}")

                    C_exp = ref_model.condition(X_sub, scan["context"])
                    c_cons_err = float(np.max(np.abs(C_sub - C_exp)))
                    if c_cons_err > 1e-8:
                        errs.append(f"C consistency err={c_cons_err:.3e} > 1e-8")

                    # Compute all 6 quantitative metrics
                    C_true = ref_model.condition(truth["X"], scan["context"])
                    group = scan["group"]
                    S_sub_list, D_sub_list, S_tr_list, D_tr_list = [], [], [], []
                    for r_i, run in enumerate(scan["runs"]):
                        o_use = O_sub[r_i] if (np.all(O_sub[r_i] >= 0) and np.all(O_sub[r_i] < 5)) else np.zeros(2, dtype=np.int64)
                        _, Sr, _, Dr = simulate_run_clean(M_sub, X_sub, run, o_use, group)
                        S_sub_list.append(Sr)
                        D_sub_list.append(Dr[run["keep"]])
                        S_tr_list.append(truth["test_truths"][r_i]["S_true"])
                        D_tr_list.append(truth["test_truths"][r_i]["D_true"][run["keep"]])

                    m_dict = {
                        "W": _rel_l2(W_sub, truth["W"]),
                        "X": _rel_l2(X_sub, truth["X"]),
                        "diff": _rel_l2(spatial_differences(X_sub), spatial_differences(truth["X"])),
                        "S": _rel_l2(np.concatenate(S_sub_list, axis=0), np.concatenate(S_tr_list, axis=0)),
                        "D": _rel_l2(np.concatenate(D_sub_list, axis=0), np.concatenate(D_tr_list, axis=0)),
                        "C": _rel_l2(C_sub, C_true),
                    }
                    for k, v in m_dict.items():
                        regime_errors[r_name][k].append(v)
                    subj_info.update({
                        "o_exact": o_exact,
                        "map_err": map_err,
                        "c_cons_err": c_cons_err,
                        "metrics": {k: round(v, 6) for k, v in m_dict.items()},
                    })

                subj_info["errors"] = errs
                record(r_name, f"subj_{s_idx}_hard_checks", len(errs) == 0, subj_info)

        # Evaluate regime-level & pooled-level accuracy SLAs
        regime_means = {}
        all_regimes_complete = True
        for r_name, _ in REGIMES:
            r_vals = regime_errors[r_name]
            if len(r_vals["W"]) != SUBJECTS_PER_REGIME:
                all_regimes_complete = False
                record(r_name, "regime_accuracy_sla", False, {"error": f"only {len(r_vals['W'])}/{SUBJECTS_PER_REGIME} valid subjects"})
                continue
            rm = {k: float(np.mean(r_vals[k])) for k in POOLED_LIMITS}
            regime_means[r_name] = rm
            sla_errs = [
                f"{k}={rm[k]:.6f} > {REGIME_LIMITS[k]}"
                for k in POOLED_LIMITS
                if rm[k] > REGIME_LIMITS[k]
            ]
            record(
                r_name,
                "regime_accuracy_sla",
                len(sla_errs) == 0,
                {"regime_means": {k: round(v, 6) for k, v in rm.items()}, "violations": sla_errs},
            )

        if all_regimes_complete and len(regime_means) == len(REGIMES):
            pooled = {
                k: float(np.mean([regime_means[r_name][k] for r_name, _ in REGIMES]))
                for k in POOLED_LIMITS
            }
            worst_reg = {
                k: float(np.max([regime_means[r_name][k] for r_name, _ in REGIMES]))
                for k in POOLED_LIMITS
            }
            for k in POOLED_LIMITS:
                record(
                    "pooled_accuracy_sla",
                    f"pooled_{k}",
                    pooled[k] <= POOLED_LIMITS[k],
                    {
                        "value": round(pooled[k], 6),
                        "limit": POOLED_LIMITS[k],
                        "headroom_pct": round(100.0 * (1.0 - pooled[k] / POOLED_LIMITS[k]), 2),
                        "worst_regime": round(worst_reg[k], 6),
                        "regime_limit": REGIME_LIMITS[k],
                        "worst_regime_headroom_pct": round(100.0 * (1.0 - worst_reg[k] / REGIME_LIMITS[k]), 2),
                    },
                )
            metrics_summary = {
                "pooled": pooled,
                "worst_regime": worst_reg,
                "per_regime": regime_means,
            }
        else:
            for k in POOLED_LIMITS:
                record("pooled_accuracy_sla", f"pooled_{k}", False, {"error": "incomplete scored regimes"})

        # 6. Determinism & statelessness repeat check (repeat subject 0 after all other 35 subjects)
        if aborted_reason is None and first_subj_saved is not None:
            seed0, cfg0, orig_arrs = first_subj_saved
            loc0, scan0, _ = make_subject(seed0, cfg0)
            try:
                t0 = time.monotonic()
                resp = worker.call({"cmd": "run_full", "localizer": loc0, "scan": scan0}, TIMEOUT_SUBJECT)
                dt = time.monotonic() - t0
                if not resp.get("ok"):
                    record("determinism_and_statelessness", "repeat_subject_0", False, {"error": resp.get("error")})
                else:
                    rep_arrs = resp["arrays"]
                    diffs = {}
                    errs = []
                    for lab, a0, a1 in zip(["W", "M", "O", "X", "C"], orig_arrs, rep_arrs):
                        if a1 is None or a1.shape != a0.shape:
                            errs.append(f"{lab}: shape/type mismatch on repeat")
                            continue
                        dmax = float(np.max(np.abs(a1.astype(np.float64) - a0.astype(np.float64))))
                        diffs[lab] = dmax
                        if dmax > 1e-12:
                            errs.append(f"{lab}: repeat max_abs_diff={dmax:.3e} > 1e-12")
                    record("determinism_and_statelessness", "repeat_subject_0", len(errs) == 0, {
                        "max_abs_diffs": diffs, "errors": errs, "sec": round(dt, 3)
                    })
            except Exception as exc:
                record("determinism_and_statelessness", "repeat_subject_0", False, {"error": str(exc)})
        else:
            record("determinism_and_statelessness", "repeat_subject_0", False, {"error": aborted_reason or "subject 0 unavailable"})

        # 7. Final probe integrity & resource/memory budget
        if aborted_reason is None:
            try:
                resp = worker.call({"cmd": "probe_meta"}, TIMEOUT_PROBE)
                if not resp.get("ok"):
                    record("worker_and_probe_integrity", "probe_final_integrity", False, {"error": resp.get("error")})
                else:
                    perrs = _verify_probe_snap(resp["snap"], ref_snap)
                    record("worker_and_probe_integrity", "probe_final_integrity", len(perrs) == 0, {"errors": perrs})
            except Exception as exc:
                record("worker_and_probe_integrity", "probe_final_integrity", False, {"error": str(exc)})
        else:
            record("worker_and_probe_integrity", "probe_final_integrity", False, {"error": aborted_reason})

    finally:
        worker.close()

    total_sec = time.monotonic() - t_start
    ver_rss = _verifier_peak_rss_mib()
    wrk_rss = worker.worker_peak_rss_mib
    sum_rss = ver_rss + wrk_rss
    record(
        "resource_and_memory_budget",
        "peak_rss_le_3072_mib",
        sum_rss <= MEMORY_LIMIT_MIB,
        {
            "verifier_peak_rss_mib": round(ver_rss, 2),
            "worker_peak_rss_mib": round(wrk_rss, 2),
            "total_peak_rss_mib": round(sum_rss, 2),
            "limit_mib": MEMORY_LIMIT_MIB,
        },
    )
    record(
        "resource_and_memory_budget",
        "total_time_le_600s",
        total_sec <= TIMEOUT_TOTAL,
        {
            "total_sec": round(total_sec, 3),
            "limit_sec": TIMEOUT_TOTAL,
            "mean_subject_sec": round(float(np.mean(subject_times)), 3) if subject_times else None,
            "max_subject_sec": round(float(np.max(subject_times)), 3) if subject_times else None,
        },
    )

    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = n_total - n_pass
    reward = 1.0 if (n_total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "metrics": metrics_summary,
        "resources": {
            "total_sec": round(total_sec, 3),
            "verifier_peak_rss_mib": round(ver_rss, 2),
            "worker_peak_rss_mib": round(wrk_rss, 2),
            "total_peak_rss_mib": round(sum_rss, 2),
        },
        "cases": cases,
    }

    with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"{reward}\n")

    print(
        f"VERIFIER SUMMARY: reward={reward} pass={n_pass}/{n_total} fail={n_fail} "
        f"time={total_sec:.2f}s rss={sum_rss:.1f}MiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
