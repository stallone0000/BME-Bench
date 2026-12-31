"""Private evaluation for moving mixed-array telemetry."""
from __future__ import annotations

import hashlib
import argparse
import ast
import json
import os
import pickle
import select
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

# Ensure /opt/array is importable for trusted device.field and codec.RVQ.decode
REF_DEFAULT = "/opt/array"
if REF_DEFAULT not in sys.path:
    sys.path.insert(0, REF_DEFAULT)

import generator  # noqa: E402
from losses import get_time_loss, get_frequency_domain_loss
from codec import RVQ  # noqa: E402


METRICS = ("rms_recovery", "mae_p", "mae_f", "mae_d", "mae_base")
POOLED_LIMITS = dict(zip(METRICS, (.082, .210, .118, .076, .264)))
CEILINGS = {
    name: dict(zip(METRICS, (recovery, .214, .121, playback, .271)))
    for name, recovery, playback in (
        ("slip", .0785, .078),
        ("ocular", .0855, .078),
        ("burst", .087, .080),
        ("memory", .085, .080),
    )
}

CALL_TIMEOUT_SEC = 30.0
MAX_RSS_KIB = 3072 * 1024
REPEAT_RTOL = 1e-11
REPEAT_ATOL = 1e-11

BEGIN_MARKER = b"    # BEGIN EDIT\n"
END_MARKER = b"    # END EDIT"


def _split_edit_region(raw: bytes, filename: str) -> tuple[bytes, bytes, bytes]:
    idx_b = raw.find(BEGIN_MARKER)
    if idx_b < 0:
        raise ValueError(f"{filename}: missing BEGIN EDIT marker")
    if raw.find(BEGIN_MARKER, idx_b + len(BEGIN_MARKER)) >= 0:
        raise ValueError(f"{filename}: duplicate BEGIN EDIT marker")
    body_start = idx_b + len(BEGIN_MARKER)
    idx_e = raw.find(END_MARKER, body_start)
    if idx_e < 0:
        raise ValueError(f"{filename}: missing END EDIT marker")
    if raw.find(END_MARKER, idx_e + len(END_MARKER)) >= 0:
        raise ValueError(f"{filename}: duplicate END EDIT marker")
    return raw[:body_start], raw[body_start:idx_e], raw[idx_e:]


def _validate_edit_region_ast(body_bytes: bytes, method_name: str, expected_args: list[str]) -> None:
    try:
        body_text = body_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{method_name}: not valid UTF-8 ({exc})") from exc
    if "\r" in body_text:
        raise ValueError(f"{method_name}: CRLF line endings forbidden")

    # Check leading lines before def are blank or comments, and def starts with exact 4 spaces
    def_prefix = f"    def {method_name}("
    lines = body_text.splitlines()
    found_def = False
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if line.startswith(def_prefix):
            found_def = True
            break
        raise ValueError(f"{method_name}: unexpected line before method definition: {line!r}")
    if not found_def:
        raise ValueError(f"{method_name}: missing four-space-indented '{def_prefix}' line")

    wrapped = "class _Check:\n" + body_text + "\n"
    try:
        tree = ast.parse(wrapped)
    except SyntaxError as exc:
        raise ValueError(f"{method_name}: syntax error in edit region ({exc})") from exc
    cls_node = tree.body[0]
    assert isinstance(cls_node, ast.ClassDef)
    if len(tree.body) != 1 or len(cls_node.body) != 1 or not isinstance(cls_node.body[0], ast.FunctionDef):
        raise ValueError(f"{method_name}: edit region must contain strictly one method definition")
    fn = cls_node.body[0]
    if fn.name != method_name:
        raise ValueError(f"{method_name}: wrong method name {fn.name!r}")
    if fn.decorator_list:
        raise ValueError(f"{method_name}: decorators are not allowed")
    args = fn.args
    if args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or args.defaults or args.kw_defaults:
        raise ValueError(f"{method_name}: only exact positional arguments with no defaults are allowed")
    arg_names = [a.arg for a in args.args]
    if arg_names != expected_args:
        raise ValueError(f"{method_name}: expected args {expected_args}, got {arg_names}")


def verify_integrity_and_stage(workspace: Path, ref_dir: Path, stage_dir: Path) -> tuple[bool, list[str]]:
    errors: list[str] = []

    # Check untouched fixed modules in workspace
    for fname in ("device.py", "losses.py", "run.py"):
        ws_p = workspace / fname
        ref_p = ref_dir / fname
        if not ws_p.exists():
            errors.append(f"missing {fname} in workspace")
        elif ws_p.read_bytes() != ref_p.read_bytes():
            errors.append(f"fixed module {fname} was modified in workspace")

    # Copy all clean installed modules from ref_dir to stage_dir
    for fname in ("device.py", "losses.py", "run.py", "spatial.py", "codec.py"):
        shutil.copyfile(ref_dir / fname, stage_dir / fname)

    # Validate and splice ONLY the two authorized edit regions
    edit_specs = [
        ("spatial.py", "recover", ["self", "p"]),
        ("codec.py", "pack", ["self", "p", "z"]),
    ]
    for fname, mname, expected_args in edit_specs:
        ws_p = workspace / fname
        ref_p = ref_dir / fname
        if not ws_p.exists():
            errors.append(f"missing {fname} in workspace")
            continue
        ws_bytes = ws_p.read_bytes()
        ref_bytes = ref_p.read_bytes()
        try:
            ref_pre, _ref_body, ref_post = _split_edit_region(ref_bytes, fname)
            ws_pre, ws_body, ws_post = _split_edit_region(ws_bytes, fname)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if ws_pre != ref_pre or ws_post != ref_post:
            errors.append(f"{fname}: bytes outside BEGIN/END EDIT region are not byte-identical")
            continue
        try:
            _validate_edit_region_ast(ws_body, mname, expected_args)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        # Splice validated edit region into staged clean reference file
        (stage_dir / fname).write_bytes(ref_pre + ws_body + ref_post)

    # Make staged directory read-only for nobody
    for root, dirs, files in os.walk(stage_dir):
        os.chmod(root, 0o555)
        for d in dirs:
            os.chmod(os.path.join(root, d), 0o555)
        for f in files:
            os.chmod(os.path.join(root, f), 0o444)

    return (len(errors) == 0), errors


class IsolatedWorker:
    """Manages an isolated non-root worker subprocess with strict per-call timeout."""

    def __init__(self, stage_dir: Path, empty_cwd: Path, runner_script: Path):
        self.stage_dir = stage_dir
        self.empty_cwd = empty_cwd
        self.runner_script = runner_script
        self.proc: subprocess.Popen | None = None
        self.req_w: int = -1
        self.resp_r: int = -1
        self.start_time: float = 0.0
        self.first_call_done: bool = False

    def start(self) -> tuple[bool, str | None, float]:
        self.start_time = time.perf_counter()
        req_r, req_w = os.pipe()
        resp_r, resp_w = os.pipe()
        os.set_inheritable(req_r, True)
        os.set_inheritable(resp_w, True)

        cmd = [
            sys.executable,
            "-I",
            str(self.runner_script),
            str(self.stage_dir),
            str(self.empty_cwd),
            str(req_r),
            str(resp_w),
        ]
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
        }
        self.proc = subprocess.Popen(
            cmd,
            pass_fds=(req_r, resp_w),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        os.close(req_r)
        os.close(resp_w)
        self.req_w = req_w
        self.resp_r = resp_r

        ok, msg = self._recv_with_timeout(CALL_TIMEOUT_SEC)
        startup_sec = time.perf_counter() - self.start_time
        if not ok:
            self.close()
            return False, f"worker startup failed: {msg}", startup_sec
        if not isinstance(msg, dict) or msg.get("status") != "ready":
            self.close()
            return False, f"worker invalid ready message: {msg}", startup_sec
        return True, None, startup_sec

    def _recv_with_timeout(self, timeout_sec: float):
        deadline = time.perf_counter() + timeout_sec

        def _read_exact_to(n: int) -> bytes | None:
            buf = bytearray()
            while len(buf) < n:
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    return None
                rlist, _, _ = select.select([self.resp_r], [], [], rem)
                if not rlist:
                    return None
                chunk = os.read(self.resp_r, n - len(buf))
                if not chunk:
                    raise EOFError("worker closed pipe unexpectedly")
                buf.extend(chunk)
            return bytes(buf)

        try:
            hdr = _read_exact_to(8)
            if hdr is None:
                return False, f"timeout>{timeout_sec:.2f}s"
            (length,) = struct.unpack("!Q", hdr)
            payload = _read_exact_to(length)
            if payload is None:
                return False, f"timeout>{timeout_sec:.2f}s"
            return True, pickle.loads(payload)
        except Exception as exc:
            return False, str(exc)

    def call(self, p: dict) -> dict:
        if self.proc is None or self.proc.poll() is not None:
            return {"status": "dead", "error": "worker process not running"}
        if not self.first_call_done:
            # First call timeout includes worker startup per CONTRACT.md
            startup_used = time.perf_counter() - self.start_time
            rem_timeout = max(0.05, CALL_TIMEOUT_SEC - startup_used)
        else:
            rem_timeout = CALL_TIMEOUT_SEC

        payload = pickle.dumps({"cmd": "run", "p": p}, protocol=pickle.HIGHEST_PROTOCOL)
        frame = struct.pack("!Q", len(payload)) + payload
        t_call0 = time.perf_counter()
        try:
            view = memoryview(frame)
            sent = 0
            while sent < len(view):
                n = os.write(self.req_w, view[sent:])
                sent += n
        except Exception as exc:
            self.close()
            return {"status": "error", "error": f"pipe write failed: {exc}"}

        ok, resp = self._recv_with_timeout(rem_timeout)
        wall = time.perf_counter() - t_call0
        if not self.first_call_done:
            total_first = time.perf_counter() - self.start_time
            self.first_call_done = True
        else:
            total_first = wall

        if not ok:
            self.close()
            return {"status": "timeout", "error": resp, "elapsed": total_first}
        resp["wall_with_startup"] = total_first
        return resp

    def close(self) -> None:
        if self.req_w >= 0:
            try:
                payload = pickle.dumps({"cmd": "exit"}, protocol=pickle.HIGHEST_PROTOCOL)
                os.write(self.req_w, struct.pack("!Q", len(payload)) + payload)
            except Exception:
                pass
            try:
                os.close(self.req_w)
            except Exception:
                pass
            self.req_w = -1
        if self.resp_r >= 0:
            try:
                os.close(self.resp_r)
            except Exception:
                pass
            self.resp_r = -1
        if self.proc is not None:
            try:
                self.proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2.0)
            self.proc = None


def check_hard_limits(p: dict, resp: dict) -> list[str]:
    errs: list[str] = []
    if resp.get("status") != "ok":
        errs.append(f"worker_error:{resp.get('status')}:{str(resp.get('error', ''))[:300]}")
        return errs

    if resp.get("wall_with_startup", 0.0) > CALL_TIMEOUT_SEC:
        errs.append(f"timeout:{resp['wall_with_startup']:.3f}s>{CALL_TIMEOUT_SEC}s")
    if resp.get("rss_kib", 0) > MAX_RSS_KIB:
        errs.append(f"rss_exceeded:{resp['rss_kib'] / 1024:.1f}MiB>3072MiB")
    if resp.get("printed_bytes", 0) > 0:
        errs.append(f"printed_output:{resp['printed_bytes']}_bytes")
    if resp.get("audit_violations"):
        errs.append(f"purity_violation:{resp['audit_violations'][:3]}")
    if resp.get("mutated"):
        errs.append(f"input_mutated:{resp['mutated'][:5]}")

    z = resp.get("z")
    words = resp.get("words")
    T_len = int(p["x"].shape[1])

    if not isinstance(z, np.ndarray) or z.dtype != np.float64 or z.shape != (16, T_len):
        errs.append(f"bad_z_meta:{type(z).__name__}/{getattr(z, 'dtype', None)}/{getattr(z, 'shape', None)}")
    else:
        if not np.all(np.isfinite(z)):
            errs.append("z_non_finite")
        elif float(np.max(np.abs(z))) > 10.0:
            errs.append(f"z_bound_exceeded:{float(np.max(np.abs(z))):.6f}>10")

    if not isinstance(words, np.ndarray) or words.dtype != np.int64 or words.shape != (16, T_len // 8, 4):
        errs.append(
            f"bad_words_meta:{type(words).__name__}/{getattr(words, 'dtype', None)}/{getattr(words, 'shape', None)}"
        )
    else:
        w01 = words[:, :, :2]
        if int(w01.min()) < 0 or int(w01.max()) > 255:
            errs.append(f"bad_mandatory_bytes:min={int(w01.min())},max={int(w01.max())}")
        w2 = words[:, :, 2]
        w3 = words[:, :, 3]
        valid2 = (w2 == -1) | ((w2 >= 0) & (w2 <= 255))
        valid3 = (w3 == -1) | ((w3 >= 0) & (w3 <= 255))
        if not bool(np.all(valid2)):
            errs.append("invalid_stage2_byte_values")
        if not bool(np.all(valid3)):
            errs.append("invalid_stage3_byte_values")
        if bool(np.any((w3 >= 0) & (w2 < 0))):
            errs.append("stage3_without_stage2")
        opt_used = int(np.sum(words[:, :, 2:] >= 0))
        budget = int(p["budget"])
        if opt_used > budget:
            errs.append(f"budget_exceeded:{opt_used}>{budget}")

    return errs


def compute_metrics(
    p: dict,
    truth: dict,
    z: np.ndarray,
    words: np.ndarray,
    rvq_decoder: RVQ,
) -> dict[str, float]:
    L = truth["L"]
    J = truth["J"]
    Y = truth["Y"]
    H = truth["H"]
    pairs = p["pairs"]
    start = int(p["start"])

    dz = z - J
    lh_dz = L[H] @ dz
    stacked = np.vstack((dz,lh_dz))
    rms_recovery = float(np.sqrt(np.mean(stacked**2)))

    # Authoritative decoder on CPU int64 tensor, float32 sum promoted to float64
    with torch.no_grad():
        q_f32 = rvq_decoder.decode(torch.as_tensor(words, dtype=torch.int64, device="cpu"))
    Q = q_f32.numpy().astype(np.float64)
    P = L @ Q

    with torch.no_grad():
        pred, target = torch.from_numpy(P), torch.from_numpy(Y)
        mae_p = get_time_loss(pred, target).item()
        mae_f = get_frequency_domain_loss(pred, target)[0].item()

    # Normalized differential trace error on [start, start+128)
    dp_rows = []
    dy_rows = []
    for h_i in range(4):
        i0, i1 = int(pairs[h_i, 0]), int(pairs[h_i, 1])
        denom = float(np.linalg.norm(L[i0] - L[i1]))
        dp_rows.append((P[i0, start : start + 128] - P[i1, start : start + 128]) / denom)
        dy_rows.append((Y[i0, start : start + 128] - Y[i1, start : start + 128]) / denom)
    dp = np.stack(dp_rows, axis=0)
    dy = np.stack(dy_rows, axis=0)
    mae_d = float(np.mean(np.abs(dp - dy)))

    prefix = words.copy()
    prefix[:,:,2:] = -1
    with torch.no_grad():
        base = rvq_decoder.decode(torch.from_numpy(prefix)).double().numpy()
    i, j = pairs.T
    norms = np.linalg.norm(L[i]-L[j],axis=1,keepdims=True)
    error = L @ base - Y
    mae_base = float(np.mean(np.abs((error[i]-error[j])/norms)))
    return {
        "mae_base": mae_base,
        "rms_recovery": rms_recovery,
        "mae_p": mae_p,
        "mae_f": mae_f,
        "mae_d": mae_d,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="/workspace")
    parser.add_argument("--ref", default="/opt/array")
    parser.add_argument("--out-dir", default="/logs/verifier")
    args = parser.parse_args()

    t_suite0 = time.perf_counter()
    workspace = Path(args.workspace)
    ref_dir = Path(args.ref)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runner_script = Path(__file__).resolve().parent / "worker_runner.py"

    cases: list[dict] = []
    families: dict[str, dict] = {}

    def record_case(family: str, name: str, passed: bool, details: dict) -> None:
        cases.append({"family": family, "name": name, "passed": passed, "details": details})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    tmp_root = Path(tempfile.mkdtemp(prefix="bme217_verify_"))
    os.chmod(tmp_root, 0o755)
    stage_dir = tmp_root / "staged"
    stage_dir.mkdir(mode=0o755)
    empty_cwd = tmp_root / "empty_cwd"
    empty_cwd.mkdir(mode=0o555)

    worker: IsolatedWorker | None = None
    fresh_worker: IsolatedWorker | None = None
    all_ok = True
    regime_summaries: dict[str, dict] = {}
    pooled_summary: dict[str, float] = {}
    max_rss_mib = 0.0
    max_call_sec = 0.0

    try:
        # 1. Integrity & edit-region verification
        integ_ok, integ_errs = verify_integrity_and_stage(workspace, ref_dir, stage_dir)
        record_case("integrity", "edit_region_and_fixed_modules", integ_ok, {"errors": integ_errs})
        if not integ_ok:
            all_ok = False
        else:
            # 2. Smoke interface check in isolated worker
            smoke_worker = IsolatedWorker(stage_dir, empty_cwd, runner_script)
            s_ok, s_err, s_sec = smoke_worker.start()
            if not s_ok:
                record_case("interface", "smoke_shape_check", False, {"error": s_err, "startup_sec": s_sec})
                all_ok = False
            else:
                smoke_p = generator.generate_smoke_case()
                s_resp = smoke_worker.call(smoke_p)
                max_call_sec = max(max_call_sec, s_resp.get("wall_with_startup", 0.0))
                max_rss_mib = max(max_rss_mib, s_resp.get("rss_kib", 0) / 1024.0)
                s_errs = check_hard_limits(smoke_p, s_resp)
                record_case(
                    "interface",
                    "smoke_shape_check",
                    len(s_errs) == 0,
                    {"errors": s_errs, "elapsed_sec": round(s_resp.get("wall_with_startup", 0.0), 4)},
                )
                if s_errs:
                    all_ok = False
            smoke_worker.close()

            scored_suite = generator.generate_scored_suite()
            boundary_suite = generator.generate_boundary_suite()
            # 3. Main worker for scored 4 regimes + 3 boundaries + repeat-after-batch
            worker = IsolatedWorker(stage_dir, empty_cwd, runner_script)
            w_ok, w_err, w_sec = worker.start()
            if not w_ok:
                record_case("runtime", "worker_startup", False, {"error": w_err, "startup_sec": w_sec})
                all_ok = False
            else:
                rvq_decoder = RVQ().eval()


                repeat_ref_p: dict | None = None
                repeat_ref_z: np.ndarray | None = None
                repeat_ref_w: np.ndarray | None = None

                completed_regime_means: list[dict[str, float]] = []
                early_stopped = False

                for r_idx, reg in enumerate(scored_suite):
                    reg_name = reg["regime"]
                    limits = CEILINGS[reg_name]
                    reg_metrics: list[dict[str, float]] = []
                    reg_hard_ok = True

                    for rec_i, rec in enumerate(reg["recordings"]):
                        p = rec["p"]
                        truth = rec["truth"]
                        resp = worker.call(p)
                        h_errs = check_hard_limits(p, resp)
                        max_rss_mib = max(max_rss_mib, resp.get("rss_kib", 0) / 1024.0)
                        max_call_sec = max(max_call_sec, resp.get("wall_with_startup", 0.0))

                        if h_errs:
                            reg_hard_ok = False
                            all_ok = False
                            record_case(
                                reg_name,
                                truth["id"],
                                False,
                                {"hard_errors": h_errs, "elapsed_sec": round(resp.get("elapsed", 0.0), 4)},
                            )
                            # If worker died/timed out, restart for remaining diagnostics
                            if resp.get("status") in ("dead", "timeout"):
                                worker.close()
                                worker = IsolatedWorker(stage_dir, empty_cwd, runner_script)
                                w_ok2, _, _ = worker.start()
                                if not w_ok2:
                                    break
                        else:
                            z_val = resp["z"]
                            w_val = resp["words"]
                            if r_idx == 0 and rec_i == 0:
                                repeat_ref_p = {k: np.array(v, copy=True) for k, v in p.items()}
                                repeat_ref_z = np.array(z_val, copy=True)
                                repeat_ref_w = np.array(w_val, copy=True)
                            m = compute_metrics(p, truth, z_val, w_val, rvq_decoder)
                            reg_metrics.append(m)
                            record_case(
                                reg_name,
                                truth["id"],
                                True,
                                {
                                    "sha256": hashlib.sha256(z_val.tobytes()+w_val.tobytes()).hexdigest(),
                                    "metrics": {k: round(v, 6) for k, v in m.items()},
                                    "elapsed_sec": round(resp.get("elapsed", 0.0), 4),
                                },
                            )

                    if len(reg_metrics) == 16 and reg_hard_ok:
                        reg_mean = {
                            k: float(np.mean([m[k] for m in reg_metrics])) for k in limits
                        }
                        completed_regime_means.append(reg_mean)
                        reg_pass = all(reg_mean[k] <= limits[k] for k in limits)
                        reg_failures = [
                            f"{k}:{reg_mean[k]:.6f}>{limits[k]}"
                            for k in limits
                            if reg_mean[k] > limits[k]
                        ]
                        regime_summaries[reg_name] = {
                            "means": reg_mean,
                            "limits": limits,
                            "passed": reg_pass,
                            "failures": reg_failures,
                        }
                        record_case(
                            "regime_slas",
                            f"{reg_name}_sla",
                            reg_pass,
                            {"means": {k: round(v, 6) for k, v in reg_mean.items()}, "failures": reg_failures},
                        )
                        if not reg_pass:
                            all_ok = False

                        # A partial sum can only increase.
                        if False:  # Diagnostic run, always score all four groups.
                            lower_bound_pooled = {
                                k: sum(rm[k] for rm in completed_regime_means) / 4.0 for k in POOLED_LIMITS
                            }
                            if any(lower_bound_pooled[k] > POOLED_LIMITS[k] for k in POOLED_LIMITS):
                                early_stopped = True
                                all_ok = False
                                break
                    else:
                        regime_summaries[reg_name] = {
                            "means": None,
                            "passed": False,
                            "failures": ["incomplete_or_hard_limit_failure"],
                        }
                        record_case(
                            "regime_slas",
                            f"{reg_name}_sla",
                            False,
                            {"failures": ["incomplete_or_hard_limit_failure"]},
                        )
                        all_ok = False

                # 4. Pooled SLA check across all 4 regimes
                if len(completed_regime_means) == 4 and not early_stopped:
                    pooled_summary = {
                        k: float(np.mean([rm[k] for rm in completed_regime_means])) for k in POOLED_LIMITS
                    }
                    for k, lim in POOLED_LIMITS.items():
                        p_ok = pooled_summary[k] <= lim
                        if not p_ok:
                            all_ok = False
                        record_case(
                            "pooled_slas",
                            f"pooled_{k}",
                            p_ok,
                            {"value": round(pooled_summary[k], 6), "limit": lim},
                        )
                else:
                    all_ok = False
                    record_case(
                        "pooled_slas",
                        "pooled_all",
                        False,
                        {"reason": "early_stopped" if early_stopped else "incomplete_regimes"},
                    )

                # 5. Three additional boundary recordings (hard limits & purity only)
                for b_rec in boundary_suite:
                    bp = b_rec["p"]
                    bid = b_rec["truth"]["id"]
                    if worker.proc is None or worker.proc.poll() is not None:
                        worker.close()
                        worker = IsolatedWorker(stage_dir, empty_cwd, runner_script)
                        worker.start()
                    b_resp = worker.call(bp)
                    b_errs = check_hard_limits(bp, b_resp)
                    max_rss_mib = max(max_rss_mib, b_resp.get("rss_kib", 0) / 1024.0)
                    max_call_sec = max(max_call_sec, b_resp.get("wall_with_startup", 0.0))
                    b_ok = len(b_errs) == 0
                    if not b_ok:
                        all_ok = False
                    record_case(
                        "boundary",
                        bid,
                        b_ok,
                        {"hard_errors": b_errs, "elapsed_sec": round(b_resp.get("elapsed", 0.0), 4)},
                    )

                # 6. Repeatability: after-batch in same worker AND in fresh worker
                if repeat_ref_p is not None and repeat_ref_z is not None and repeat_ref_w is not None:
                    # 6a. After-batch in same worker (statelessness check)
                    r_after = worker.call({k: np.array(v, copy=True) for k, v in repeat_ref_p.items()})
                    max_call_sec = max(max_call_sec, r_after.get("wall_with_startup", 0.0))
                    max_rss_mib = max(max_rss_mib, r_after.get("rss_kib", 0) / 1024.0)
                    a_errs = check_hard_limits(repeat_ref_p, r_after)
                    if not a_errs:
                        if not np.array_equal(r_after["words"], repeat_ref_w):
                            a_errs.append("words_mismatch_after_batch")
                        if not np.allclose(r_after["z"], repeat_ref_z, rtol=REPEAT_RTOL, atol=REPEAT_ATOL):
                            max_diff = float(np.max(np.abs(r_after["z"] - repeat_ref_z)))
                            a_errs.append(f"z_mismatch_after_batch:max_abs={max_diff:.3e}")
                    a_ok = len(a_errs) == 0
                    if not a_ok:
                        all_ok = False
                    record_case("repeatability", "repeat_after_batch_same_worker", a_ok, {"errors": a_errs})

                    # 6b. Fresh worker process (determinism check)
                    fresh_worker = IsolatedWorker(stage_dir, empty_cwd, runner_script)
                    fw_ok, fw_err, _ = fresh_worker.start()
                    if not fw_ok:
                        all_ok = False
                        record_case("repeatability", "repeat_fresh_worker", False, {"errors": [str(fw_err)]})
                    else:
                        r_fresh = fresh_worker.call({k: np.array(v, copy=True) for k, v in repeat_ref_p.items()})
                        max_call_sec = max(max_call_sec, r_fresh.get("wall_with_startup", 0.0))
                        max_rss_mib = max(max_rss_mib, r_fresh.get("rss_kib", 0) / 1024.0)
                        f_errs = check_hard_limits(repeat_ref_p, r_fresh)
                        if not f_errs:
                            if not np.array_equal(r_fresh["words"], repeat_ref_w):
                                f_errs.append("words_mismatch_fresh_worker")
                            if not np.allclose(r_fresh["z"], repeat_ref_z, rtol=REPEAT_RTOL, atol=REPEAT_ATOL):
                                max_diff = float(np.max(np.abs(r_fresh["z"] - repeat_ref_z)))
                                f_errs.append(f"z_mismatch_fresh_worker:max_abs={max_diff:.3e}")
                        f_ok = len(f_errs) == 0
                        if not f_ok:
                            all_ok = False
                        record_case("repeatability", "repeat_fresh_worker", f_ok, {"errors": f_errs})
                else:
                    all_ok = False
                    record_case("repeatability", "repeat_skipped", False, {"errors": ["no_reference_call"]})

    finally:
        if worker is not None:
            worker.close()
        if fresh_worker is not None:
            fresh_worker.close()
        # Restore write perms before deleting temp root
        for root, dirs, files in os.walk(tmp_root, topdown=False):
            for f in files:
                try:
                    os.chmod(os.path.join(root, f), stat.S_IWUSR | stat.S_IRUSR)
                except Exception:
                    pass
            for d in dirs:
                try:
                    os.chmod(os.path.join(root, d), 0o700)
                except Exception:
                    pass
            try:
                os.chmod(root, 0o700)
            except Exception:
                pass
        shutil.rmtree(tmp_root, ignore_errors=True)

    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = n_total - n_pass
    reward = 1.0 if (all_ok and n_fail == 0 and n_total > 0) else 0.0

    results = {
        "reward": reward,
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "pooled": {
            k: {"value": pooled_summary.get(k), "limit": lim}
            for k, lim in POOLED_LIMITS.items()
        },
        "regimes": regime_summaries,
        "runtime": {
            "total_elapsed_sec": round(time.perf_counter() - t_suite0, 3),
            "max_call_sec": round(max_call_sec, 4),
            "max_rss_mib": round(max_rss_mib, 2),
        },
        "cases": cases,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (out_dir / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
