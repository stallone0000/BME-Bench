"""Independent blind Harbor verifier for visual fMRI adapter recovery."""
import ast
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
from pathlib import Path

import numpy as np

# Parent verifier loads reference frozen probe strictly from /opt/frozen
sys.path.insert(0, "/opt/frozen")
import brain_moe_encoder as frozen_bme  # noqa: E402

from phantoms import (  # noqa: E402
    REGIMES,
    THRESHOLDS,
    build_maps,
    forward_runs,
    generate_subject,
    make_component_fixture,
    make_smoke_fixture,
    rel_err,
    spatial_diffs,
)

WORKSPACE = Path("/workspace")
FROZEN_DIR = Path("/opt/frozen")
LOG_DIR = Path("/logs/verifier")

TOTAL_WALL_LIMIT_SEC = 600.0
MEM_LIMIT_MIB = 3072.0
TIMEOUT_STARTUP = 30.0
TIMEOUT_PROBE_META = 20.0
TIMEOUT_SMOKE = 25.0
TIMEOUT_COMPONENT = 60.0
TIMEOUT_SUBJECT = 45.0

WORKER_CODE = r"""
import os, sys, pickle, struct, traceback
import numpy as np
import torch

fd_in = int(sys.argv[1])
fd_out = int(sys.argv[2])

def recv_msg():
    hdr = b""
    while len(hdr) < 8:
        chunk = os.read(fd_in, 8 - len(hdr))
        if not chunk:
            return None
        hdr += chunk
    (n,) = struct.unpack("!Q", hdr)
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd_in, min(1048576, n - len(buf)))
        if not chunk:
            raise EOFError("Truncated message from parent")
        buf.extend(chunk)
    return pickle.loads(buf)

def send_msg(obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!Q", len(data))
    mv = memoryview(hdr + data)
    off = 0
    while off < len(mv):
        written = os.write(fd_out, mv[off:])
        off += written

def set_readonly(obj):
    if isinstance(obj, np.ndarray):
        obj.setflags(write=False)
    elif isinstance(obj, dict):
        for v in obj.values():
            set_readonly(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            set_readonly(v)

def get_peak_rss_mib():
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    import resource
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0

try:
    sys.path.insert(0, "/workspace")
    import base_encoders
    import prf
    import routers
    import brain_moe_encoder
    model = brain_moe_encoder.instrument()
    mod_paths = {
        "base_encoders": os.path.realpath(getattr(base_encoders, "__file__", "")),
        "prf": os.path.realpath(getattr(prf, "__file__", "")),
        "routers": os.path.realpath(getattr(routers, "__file__", "")),
        "brain_moe_encoder": os.path.realpath(getattr(brain_moe_encoder, "__file__", "")),
    }
    send_msg({"ok": True, "mod_paths": mod_paths, "model_cls": type(model).__name__})
except Exception as e:
    send_msg({"ok": False, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()})
    sys.exit(0)

while True:
    try:
        req = recv_msg()
        if req is None:
            break
        cmd = req["cmd"]
        if cmd == "quit":
            send_msg({"ok": True, "peak_rss_mib": get_peak_rss_mib()})
            break
        elif cmd == "probe_meta":
            any_training = any(m.training for m in model.modules())
            sd = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
            send_msg({"ok": True, "any_training": any_training, "state_dict": sd, "peak_rss_mib": get_peak_rss_mib()})
        elif cmd == "call_model":
            loc, scan = req["localizer"], req["scan"]
            set_readonly(loc)
            set_readonly(scan)
            out = model(loc, scan)
            send_msg({"ok": True, "out": out, "peak_rss_mib": get_peak_rss_mib()})
        elif cmd == "call_component":
            loc, scan, W_arb = req["localizer"], req["scan"], req["W_arb"]
            set_readonly(loc)
            set_readonly(scan)
            set_readonly(W_arb)
            W_cal = model.calibrate(loc)
            M_arb = model.router_0.subject_maps(scan, W_arb)
            M_pos = np.array(M_arb, copy=True)
            M_neg = np.array(-M_arb, copy=True)
            set_readonly(M_pos)
            set_readonly(M_neg)
            O_pos, X_pos = model.recover(scan, M_pos)
            O_neg, X_neg = model.recover(scan, M_neg)
            send_msg({
                "ok": True,
                "W_cal": W_cal, "M_arb": M_arb,
                "O_pos": O_pos, "X_pos": X_pos,
                "O_neg": O_neg, "X_neg": X_neg,
                "peak_rss_mib": get_peak_rss_mib(),
            })
        else:
            send_msg({"ok": False, "error": f"Unknown command: {cmd}"})
    except Exception as e:
        send_msg({"ok": False, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc(),
                  "peak_rss_mib": get_peak_rss_mib()})
"""


class _BodyStripper(ast.NodeTransformer):
    def __init__(self, strip_map):
        self.strip_map = strip_map
        self._cls_stack = []

    def visit_ClassDef(self, node):
        self._cls_stack.append(node.name)
        self.generic_visit(node)
        self._cls_stack.pop()
        return node

    def visit_FunctionDef(self, node):
        if len(self._cls_stack) == 1:
            cls_name = self._cls_stack[0]
            if node.name in self.strip_map.get(cls_name, ()):
                node.body = []
                return node
        return self.generic_visit(node)


def check_ast_integrity():
    strip_rules = {
        "brain_moe_encoder.py": {"BrainMoEMulti": {"calibrate", "recover"}},
        "routers.py": {"ExpertRouter": {"subject_maps"}},
        "base_encoders.py": {},
        "prf.py": {},
    }
    errors = []
    for fname, smap in strip_rules.items():
        ws_path = WORKSPACE / fname
        fr_path = FROZEN_DIR / fname
        if not ws_path.is_file():
            errors.append(f"Missing {ws_path}")
            continue
        try:
            t_ws = ast.parse(ws_path.read_text(encoding="utf-8"), filename=str(ws_path))
            t_fr = ast.parse(fr_path.read_text(encoding="utf-8"), filename=str(fr_path))
        except Exception as e:
            errors.append(f"AST parse error in {fname}: {e}")
            continue
        t_ws = _BodyStripper(smap).visit(t_ws)
        t_fr = _BodyStripper(smap).visit(t_fr)
        if ast.dump(t_ws, include_attributes=False) != ast.dump(t_fr, include_attributes=False):
            errors.append(f"AST mismatch outside permitted method bodies in {fname}")
    return len(errors) == 0, "; ".join(errors) if errors else "All 4 module ASTs match frozen copies"


def get_self_peak_rss_mib():
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def validate_array(arr, name, expected_shape, expected_dtype):
    if type(arr) is not np.ndarray:
        return f"{name}: expected plain np.ndarray, got {type(arr).__name__}"
    if arr.dtype != expected_dtype:
        return f"{name}: expected dtype {expected_dtype}, got {arr.dtype}"
    if arr.shape != expected_shape:
        return f"{name}: expected shape {expected_shape}, got {arr.shape}"
    if not arr.flags.c_contiguous:
        return f"{name}: array is not C-contiguous"
    if np.issubdtype(expected_dtype, np.floating) and not np.all(np.isfinite(arr)):
        return f"{name}: contains non-finite values"
    return None


class WorkerClient:
    def __init__(self):
        self.p2c_r, self.p2c_w = os.pipe()
        self.c2p_r, self.c2p_w = os.pipe()
        env = os.environ.copy()
        env.update({
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": "/workspace",
        })
        self.proc = subprocess.Popen(
            [sys.executable, "-c", WORKER_CODE, str(self.p2c_r), str(self.c2p_w)],
            cwd=str(WORKSPACE),
            env=env,
            pass_fds=(self.p2c_r, self.c2p_w),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        os.close(self.p2c_r)
        os.close(self.c2p_w)
        self.worker_peak_rss_mib = 0.0

    def _recv_exact(self, n, deadline):
        buf = bytearray()
        while len(buf) < n:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("Worker response timed out")
            rlist, _, _ = select.select([self.c2p_r], [], [], rem)
            if not rlist:
                raise TimeoutError("Worker response timed out")
            chunk = os.read(self.c2p_r, min(1048576, n - len(buf)))
            if not chunk:
                raise EOFError("Worker closed pipe unexpectedly")
            buf.extend(chunk)
        return bytes(buf)

    def _send_all(self, data, deadline):
        mv = memoryview(data)
        off = 0
        while off < len(mv):
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("Timed out sending request to worker")
            _, wlist, _ = select.select([], [self.p2c_w], [], rem)
            if not wlist:
                raise TimeoutError("Timed out sending request to worker")
            off += os.write(self.p2c_w, mv[off:])

    def recv(self, timeout):
        deadline = time.monotonic() + timeout
        hdr = self._recv_exact(8, deadline)
        (n,) = struct.unpack("!Q", hdr)
        payload = self._recv_exact(n, deadline)
        msg = pickle.loads(payload)
        if isinstance(msg, dict) and "peak_rss_mib" in msg:
            self.worker_peak_rss_mib = max(self.worker_peak_rss_mib, float(msg["peak_rss_mib"]))
        return msg

    def call(self, req, timeout):
        deadline = time.monotonic() + timeout
        data = pickle.dumps(req, protocol=pickle.HIGHEST_PROTOCOL)
        self._send_all(struct.pack("!Q", len(data)) + data, deadline)
        rem = max(0.01, deadline - time.monotonic())
        return self.recv(rem)

    def close(self):
        try:
            if self.proc.poll() is None:
                try:
                    self.call({"cmd": "quit"}, timeout=5.0)
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=3.0)
                except Exception:
                    self.proc.kill()
                    self.proc.wait(timeout=3.0)
        finally:
            for fd in (self.p2c_w, self.c2p_r):
                try:
                    os.close(fd)
                except OSError:
                    pass
            if self.proc.stderr:
                try:
                    self.proc.stderr.close()
                except OSError:
                    pass


def compare_state_dict(ref_sd, cand_sd):
    if set(ref_sd.keys()) != set(cand_sd.keys()):
        return False, "State dict keys differ"
    for k, rv in ref_sd.items():
        cv = cand_sd[k]
        if rv.shape != cv.shape or rv.dtype != cv.dtype:
            return False, f"Param/buffer {k} shape/dtype mismatch"
        if not np.array_equal(rv, cv):
            return False, f"Param/buffer {k} value modified (max diff {float(np.max(np.abs(rv - cv))):.3e})"
    return True, "Frozen probe parameters and buffers intact"


def main():
    t_start = time.monotonic()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cases = []
    families = {}
    worker = None

    def add_case(family, name, passed, detail="", metrics=None):
        rec = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            rec["metrics"] = metrics
        cases.append(rec)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # Reference frozen probe strictly from /opt/frozen
    assert os.path.realpath(frozen_bme.__file__) == "/opt/frozen/brain_moe_encoder.py"
    ref_probe = frozen_bme.instrument()
    ref_sd = {k: v.detach().cpu().numpy().copy() for k, v in ref_probe.state_dict().items()}

    # ---------------- Family 1: integrity_and_ast ----------------
    ast_ok, ast_msg = check_ast_integrity()
    add_case("integrity_and_ast", "ast_preserved", ast_ok, ast_msg)

    worker_alive = False
    try:
        worker = WorkerClient()
        hello = worker.recv(TIMEOUT_STARTUP)
        if not hello.get("ok"):
            add_case("integrity_and_ast", "worker_startup", False, hello.get("error", "startup failed"))
        else:
            worker_alive = True
            add_case("integrity_and_ast", "worker_startup", True, f"model={hello.get('model_cls')}")
            expected_paths = {
                "base_encoders": "/workspace/base_encoders.py",
                "prf": "/workspace/prf.py",
                "routers": "/workspace/routers.py",
                "brain_moe_encoder": "/workspace/brain_moe_encoder.py",
            }
            got_paths = hello.get("mod_paths", {})
            path_ok = all(got_paths.get(k) == v for k, v in expected_paths.items())
            add_case("integrity_and_ast", "module_paths", path_ok, f"paths={got_paths}")
    except Exception as e:
        add_case("integrity_and_ast", "worker_startup", False, f"{type(e).__name__}: {e}")

    if worker_alive:
        try:
            meta = worker.call({"cmd": "probe_meta"}, timeout=TIMEOUT_PROBE_META)
            if not meta.get("ok"):
                add_case("integrity_and_ast", "probe_metadata_initial", False, meta.get("error", "failed"))
                worker_alive = False
            else:
                eval_ok = not bool(meta["any_training"])
                sd_ok, sd_msg = compare_state_dict(ref_sd, meta["state_dict"])
                add_case(
                    "integrity_and_ast", "probe_metadata_initial", eval_ok and sd_ok,
                    f"eval_mode={eval_ok}; {sd_msg}",
                )
        except Exception as e:
            add_case("integrity_and_ast", "probe_metadata_initial", False, f"{type(e).__name__}: {e}")
            worker_alive = False
    else:
        add_case("integrity_and_ast", "probe_metadata_initial", False, "skipped (worker unavailable)")

    # ---------------- Family 2: smoke_interface ----------------
    if worker_alive:
        try:
            sm_loc, sm_scan = make_smoke_fixture()
            resp = worker.call({"cmd": "call_model", "localizer": sm_loc, "scan": sm_scan}, timeout=TIMEOUT_SMOKE)
            if not resp.get("ok"):
                add_case("smoke_interface", "smoke_call", False, resp.get("error", "smoke failed"))
            else:
                out = resp["out"]
                if not isinstance(out, tuple) or len(out) != 5:
                    add_case("smoke_interface", "smoke_call", False, f"Expected 5-tuple, got {type(out).__name__}")
                else:
                    W, M, O, X, C = out
                    errs = [
                        validate_array(W, "W", (6, 2), np.float64),
                        validate_array(M, "M", (1, 6, 128), np.float64),
                        validate_array(O, "O", (1, 1), np.int64),
                        validate_array(X, "X", (4, 128), np.float64),
                        validate_array(C, "C", (4, 4, 32), np.float64),
                    ]
                    errs = [e for e in errs if e is not None]
                    if not errs:
                        c_ref = ref_probe.condition(X, sm_scan["context"])
                        c_err = float(np.max(np.abs(C - c_ref)))
                        if c_err > 1e-8:
                            errs.append(f"smoke C mismatch {c_err:.3e}")
                    add_case("smoke_interface", "smoke_call", len(errs) == 0, "; ".join(errs) if errs else "Smoke interface OK")
        except Exception as e:
            add_case("smoke_interface", "smoke_call", False, f"{type(e).__name__}: {e}")
            worker_alive = False
    else:
        add_case("smoke_interface", "smoke_call", False, "skipped (worker unavailable)")

    # ---------------- Family 3: component_isolation ----------------
    if worker_alive:
        try:
            c_loc, c_scan, W_arb = make_component_fixture()
            resp = worker.call(
                {"cmd": "call_component", "localizer": c_loc, "scan": c_scan, "W_arb": W_arb},
                timeout=TIMEOUT_COMPONENT,
            )
            if not resp.get("ok"):
                add_case("component_isolation", "component_call", False, resp.get("error", "component failed"))
            else:
                W_cal = resp["W_cal"]
                M_arb = resp["M_arb"]
                O_pos, X_pos = resp["O_pos"], resp["X_pos"]
                O_neg, X_neg = resp["O_neg"], resp["X_neg"]
                errs = [
                    validate_array(W_cal, "W_cal", (384, 2), np.float64),
                    validate_array(M_arb, "M_arb", (25, 384, 128), np.float64),
                    validate_array(O_pos, "O_pos", (3, 2), np.int64),
                    validate_array(X_pos, "X_pos", (48, 128), np.float64),
                    validate_array(O_neg, "O_neg", (3, 2), np.int64),
                    validate_array(X_neg, "X_neg", (48, 128), np.float64),
                ]
                errs = [e for e in errs if e is not None]
                metrics = {}
                if not errs:
                    M_def = build_maps(c_scan["xy"], c_scan["sigma"], c_scan["gaze"], W_arb)
                    m_err = float(np.max(np.abs(M_arb - M_def)))
                    metrics["map_max_err"] = m_err
                    if m_err > 1e-9:
                        errs.append(f"component M_arb error {m_err:.3e} > 1e-9")
                    if not np.array_equal(O_pos, O_neg):
                        errs.append(f"O_pos != O_neg ({O_pos.tolist()} vs {O_neg.tolist()})")
                    nxp = float(np.linalg.norm(X_pos))
                    metrics["norm_X_pos"] = nxp
                    if nxp <= 1e-3:
                        errs.append(f"||X+||={nxp:.3e} <= 1e-3")
                    else:
                        sym_sum = float(np.linalg.norm(X_neg + X_pos) / nxp)
                        sym_diff = float(np.linalg.norm(X_neg - X_pos) / nxp)
                        metrics["sym_sum_ratio"] = sym_sum
                        metrics["sym_diff_ratio"] = sym_diff
                        if sym_sum > 0.05:
                            errs.append(f"||X-+X+||/||X+||={sym_sum:.4f} > 0.05")
                        if sym_diff < 1.5:
                            errs.append(f"||X--X+||/||X+||={sym_diff:.4f} < 1.5")
                add_case(
                    "component_isolation", "component_call", len(errs) == 0,
                    "; ".join(errs) if errs else "Component isolation & sign symmetry OK",
                    metrics=metrics,
                )
        except Exception as e:
            add_case("component_isolation", "component_call", False, f"{type(e).__name__}: {e}")
            worker_alive = False
    else:
        add_case("component_isolation", "component_call", False, "skipped (worker unavailable)")

    # ---------------- Family 4..9: 6 Adversarial Regimes (24 subjects) ----------------
    regime_errors = {k: [] for k in THRESHOLDS}
    subj0_inputs = None
    subj0_outputs = None
    all_subjects_evaluated = True

    for r_idx, cfg in enumerate(REGIMES):
        reg_name = cfg["name"]
        sub_errs = {k: [] for k in THRESHOLDS}
        reg_hard_ok = True
        for s_idx in range(4):
            seed = 718800 + (r_idx + 1) * 100 + s_idx
            cname = f"{reg_name}_s{s_idx}"
            if not worker_alive:
                add_case(reg_name, cname, False, "skipped (worker unavailable)")
                reg_hard_ok = False
                all_subjects_evaluated = False
                continue
            loc, scan, tr = generate_subject(seed, cfg)
            if r_idx == 0 and s_idx == 0:
                subj0_inputs = (loc, scan)
            try:
                t0 = time.monotonic()
                resp = worker.call({"cmd": "call_model", "localizer": loc, "scan": scan}, timeout=TIMEOUT_SUBJECT)
                dt = time.monotonic() - t0
                if not resp.get("ok"):
                    add_case(reg_name, cname, False, resp.get("error", "call failed"), metrics={"sec": round(dt, 3)})
                    reg_hard_ok = False
                    all_subjects_evaluated = False
                    continue
                out = resp["out"]
                if not isinstance(out, tuple) or len(out) != 5:
                    add_case(reg_name, cname, False, f"Expected 5-tuple, got {type(out).__name__}")
                    reg_hard_ok = False
                    all_subjects_evaluated = False
                    continue
                W, M, O, X, C = out
                errs = [
                    validate_array(W, "W", (384, 2), np.float64),
                    validate_array(M, "M", (25, 384, 128), np.float64),
                    validate_array(O, "O", (3, 2), np.int64),
                    validate_array(X, "X", (48, 128), np.float64),
                    validate_array(C, "C", (4, 48, 32), np.float64),
                ]
                errs = [e for e in errs if e is not None]
                if errs:
                    add_case(reg_name, cname, False, "; ".join(errs), metrics={"sec": round(dt, 3)})
                    reg_hard_ok = False
                    all_subjects_evaluated = False
                    continue

                if r_idx == 0 and s_idx == 0:
                    subj0_outputs = tuple(a.copy() for a in out)

                # Hard bounds & exact definitions
                if float(np.max(np.abs(W))) > 2.0:
                    errs.append(f"max|W|={float(np.max(np.abs(W))):.4f} > 2.0")
                if float(np.max(np.abs(X))) > 8.0:
                    errs.append(f"max|X|={float(np.max(np.abs(X))):.4f} > 8.0")
                M_def = build_maps(scan["xy"], scan["sigma"], scan["gaze"], W)
                m_err = float(np.max(np.abs(M - M_def)))
                if m_err > 1e-9:
                    errs.append(f"max|M-M_def|={m_err:.3e} > 1e-9")
                C_ref_sub = ref_probe.condition(X, scan["context"])
                c_cons = float(np.max(np.abs(C - C_ref_sub)))
                if c_cons > 1e-8:
                    errs.append(f"max|C-C_ref(X)|={c_cons:.3e} > 1e-8")
                if not np.array_equal(O, tr["O"]):
                    errs.append(f"O mismatch: got {O.tolist()} vs true {tr['O'].tolist()}")
                # Check O valid indices before computing derived S and D
                o_valid = bool(np.all((O >= 0) & (O < 5)))
                metrics = {"sec": round(dt, 3), "map_err": m_err, "cond_err": c_cons}
                if o_valid:
                    D_sub_list, S_sub_list = forward_runs(scan["runs"], scan["group"], M, O, X)
                    D_sub_cat = np.concatenate([D_sub_list[r][scan["runs"][r]["keep"]] for r in range(3)], axis=0)
                    D_tr_cat = np.concatenate([tr["D_test"][r][scan["runs"][r]["keep"]] for r in range(3)], axis=0)
                    S_sub_cat = np.stack(S_sub_list, axis=0)
                    S_tr_cat = np.stack(tr["S_test"], axis=0)
                    C_true = ref_probe.condition(tr["X"], scan["context"])

                    e_W = rel_err(W, tr["W"])
                    e_X = rel_err(X, tr["X"])
                    e_dX = rel_err(spatial_diffs(X), spatial_diffs(tr["X"]))
                    e_S = rel_err(S_sub_cat, S_tr_cat)
                    e_D = rel_err(D_sub_cat, D_tr_cat)
                    e_C = rel_err(C, C_true)
                    sub_errs["W"].append(e_W)
                    sub_errs["X"].append(e_X)
                    sub_errs["dX"].append(e_dX)
                    sub_errs["S"].append(e_S)
                    sub_errs["D"].append(e_D)
                    sub_errs["C"].append(e_C)
                    metrics.update({
                        "W": round(e_W, 5), "X": round(e_X, 5), "dX": round(e_dX, 5),
                        "S": round(e_S, 5), "D": round(e_D, 5), "C": round(e_C, 5),
                    })
                else:
                    errs.append("O out of range [0, 5)")
                    all_subjects_evaluated = False

                ok = len(errs) == 0
                if not ok:
                    reg_hard_ok = False
                add_case(reg_name, cname, ok, "; ".join(errs) if errs else "Hard checks OK", metrics=metrics)
            except Exception as e:
                add_case(reg_name, cname, False, f"{type(e).__name__}: {e}")
                worker_alive = False
                reg_hard_ok = False
                all_subjects_evaluated = False

        # Per-regime SLA checks (each regime mean <= regime max limit)
        if all(len(sub_errs[k]) == 4 for k in THRESHOLDS):
            reg_means = {k: float(np.mean(sub_errs[k])) for k in THRESHOLDS}
            for k in THRESHOLDS:
                regime_errors[k].append(reg_means[k])
            sla_errs = []
            for k, (_, lim_reg) in THRESHOLDS.items():
                if reg_means[k] > lim_reg:
                    sla_errs.append(f"{k}={reg_means[k]:.5f}>{lim_reg}")
            add_case(
                reg_name, f"{reg_name}_regime_sla", len(sla_errs) == 0,
                "; ".join(sla_errs) if sla_errs else "All 6 regime limits satisfied",
                metrics={k: round(v, 5) for k, v in reg_means.items()},
            )
        else:
            add_case(reg_name, f"{reg_name}_regime_sla", False, "Incomplete regime evaluation")

    # ---------------- Pooled SLA Family ----------------
    if all(len(regime_errors[k]) == len(REGIMES) for k in THRESHOLDS):
        for k, (lim_pool, lim_reg) in THRESHOLDS.items():
            p_mean = float(np.mean(regime_errors[k]))
            r_max = float(np.max(regime_errors[k]))
            hr_p = 100.0 * (1.0 - p_mean / lim_pool)
            hr_r = 100.0 * (1.0 - r_max / lim_reg)
            ok = (p_mean <= lim_pool) and (r_max <= lim_reg)
            add_case(
                "pooled_and_worst_regime_sla", f"sla_{k}", ok,
                f"pooled={p_mean:.5f} (lim {lim_pool}, hr {hr_p:+.1f}%); max_regime={r_max:.5f} (lim {lim_reg}, hr {hr_r:+.1f}%)",
                metrics={
                    "pooled": round(p_mean, 6), "pooled_limit": lim_pool, "pooled_headroom_pct": round(hr_p, 2),
                    "max_regime": round(r_max, 6), "regime_limit": lim_reg, "regime_headroom_pct": round(hr_r, 2),
                },
            )
    else:
        for k in THRESHOLDS:
            add_case("pooled_and_worst_regime_sla", f"sla_{k}", False, "Incomplete 24-subject evaluation")

    # ---------------- Family: determinism_replay ----------------
    if worker_alive and subj0_inputs is not None and subj0_outputs is not None:
        try:
            resp = worker.call(
                {"cmd": "call_model", "localizer": subj0_inputs[0], "scan": subj0_inputs[1]},
                timeout=TIMEOUT_SUBJECT,
            )
            if not resp.get("ok"):
                add_case("determinism_replay", "replay_subject_0", False, resp.get("error", "replay failed"))
            else:
                out_rep = resp["out"]
                if not isinstance(out_rep, tuple) or len(out_rep) != 5:
                    add_case("determinism_replay", "replay_subject_0", False, "Replay did not return 5-tuple")
                else:
                    names = ("W", "M", "O", "X", "C")
                    diffs = {}
                    rep_errs = []
                    for nm, a0, a1 in zip(names, subj0_outputs, out_rep):
                        if type(a1) is not np.ndarray or a1.shape != a0.shape or a1.dtype != a0.dtype:
                            rep_errs.append(f"{nm}: type/shape/dtype changed on replay")
                            continue
                        md = float(np.max(np.abs(a1.astype(np.float64) - a0.astype(np.float64))))
                        diffs[nm] = md
                        if md > 1e-12:
                            rep_errs.append(f"{nm}: max_diff={md:.3e} > 1e-12")
                    add_case(
                        "determinism_replay", "replay_subject_0", len(rep_errs) == 0,
                        "; ".join(rep_errs) if rep_errs else "Exact replay determinism <= 1e-12",
                        metrics=diffs,
                    )
        except Exception as e:
            add_case("determinism_replay", "replay_subject_0", False, f"{type(e).__name__}: {e}")
            worker_alive = False
    else:
        add_case("determinism_replay", "replay_subject_0", False, "skipped (subject 0 or worker unavailable)")

    # ---------------- Family: probe_immutability_and_resources ----------------
    if worker_alive:
        try:
            meta = worker.call({"cmd": "probe_meta"}, timeout=TIMEOUT_PROBE_META)
            if not meta.get("ok"):
                add_case("probe_immutability_and_resources", "probe_metadata_final", False, meta.get("error", "failed"))
            else:
                eval_ok = not bool(meta["any_training"])
                sd_ok, sd_msg = compare_state_dict(ref_sd, meta["state_dict"])
                add_case(
                    "probe_immutability_and_resources", "probe_metadata_final", eval_ok and sd_ok,
                    f"eval_mode={eval_ok}; {sd_msg}",
                )
        except Exception as e:
            add_case("probe_immutability_and_resources", "probe_metadata_final", False, f"{type(e).__name__}: {e}")
    else:
        add_case("probe_immutability_and_resources", "probe_metadata_final", False, "skipped (worker unavailable)")

    worker_rss = 0.0
    if worker is not None:
        worker.close()
        worker_rss = worker.worker_peak_rss_mib
    self_rss = get_self_peak_rss_mib()
    total_rss = self_rss + worker_rss
    add_case(
        "probe_immutability_and_resources", "memory_budget", total_rss <= MEM_LIMIT_MIB,
        f"total_peak_rss={total_rss:.1f} MiB (verifier={self_rss:.1f}, worker={worker_rss:.1f}, limit={MEM_LIMIT_MIB:.0f})",
        metrics={"total_mib": round(total_rss, 2), "verifier_mib": round(self_rss, 2), "worker_mib": round(worker_rss, 2)},
    )

    elapsed = time.monotonic() - t_start
    add_case(
        "probe_immutability_and_resources", "wall_time_budget", elapsed <= TOTAL_WALL_LIMIT_SEC,
        f"elapsed={elapsed:.2f}s (limit={TOTAL_WALL_LIMIT_SEC:.0f}s)",
        metrics={"elapsed_sec": round(elapsed, 2)},
    )

    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = n_total - n_pass
    reward = 1.0 if (n_total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": round(elapsed, 2),
        "peak_rss_mib": {"total": round(total_rss, 2), "verifier": round(self_rss, 2), "worker": round(worker_rss, 2)},
        "families": families,
        "cases": cases,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
    print(f"VERIFIER SUMMARY: pass={n_pass}/{n_total} fail={n_fail} reward={reward} elapsed={elapsed:.1f}s rss={total_rss:.1f}MiB")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        err_tb = traceback.format_exc()
        fallback = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"grader_error": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "grader_error", "name": "unhandled_exception", "passed": False, "detail": err_tb}],
        }
        (LOG_DIR / "results.json").write_text(json.dumps(fallback, indent=2) + "\n", encoding="utf-8")
        (LOG_DIR / "reward.txt").write_text("0.0\n", encoding="utf-8")
        print(err_tb, file=sys.stderr)
