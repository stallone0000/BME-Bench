"""Independent adversarial hidden grader for mixed-array reconstruction & telemetry."""
import ast
import io
import json
import os
import pwd
import select
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import textwrap
import time
import numpy as np
import torch

# Ensure /opt/array and /tests are importable for the trusted grader process
sys.path.insert(0, "/opt/array")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import codec as ref_codec
import device as ref_device
import generator as gen


WORKSPACE = "/workspace"
OPT_ARRAY = "/opt/array"
LOG_DIR = "/logs/verifier"
RESULTS_JSON = os.path.join(LOG_DIR, "results.json")
REWARD_TXT = os.path.join(LOG_DIR, "reward.txt")

PER_CALL_TIMEOUT_SEC = 30.0
PEAK_RSS_LIMIT_MIB = 3072.0

POOLED_LIMITS = {
    "rec_rms": 0.082,
    "mae_p": 0.210,
    "mae_f": 0.118,
    "mae_d": 0.076,
    "mae_d0": 0.264,
}

REGIME_LIMITS = {
    "slip":   {"rec_rms": 0.0785, "mae_p": 0.214, "mae_f": 0.121, "mae_d": 0.078, "mae_d0": 0.271},
    "ocular": {"rec_rms": 0.0855, "mae_p": 0.214, "mae_f": 0.121, "mae_d": 0.078, "mae_d0": 0.271},
    "burst":  {"rec_rms": 0.0870, "mae_p": 0.214, "mae_f": 0.121, "mae_d": 0.080, "mae_d0": 0.271},
    "memory": {"rec_rms": 0.0850, "mae_p": 0.214, "mae_f": 0.121, "mae_d": 0.080, "mae_d0": 0.271},
}


def _check_edit_region(filename: str, expected_func: str, expected_args: list):
    """Verify byte-identity outside markers, UTF-8/LF, and exact method AST inside markers."""
    ws_path = os.path.join(WORKSPACE, filename)
    ref_path = os.path.join(OPT_ARRAY, filename)
    if not os.path.isfile(ws_path):
        return False, f"Missing {ws_path}", None
    if not os.path.isfile(ref_path):
        return False, f"Missing reference {ref_path}", None

    ws_bytes = open(ws_path, "rb").read()
    ref_bytes = open(ref_path, "rb").read()

    if b"\r\n" in ws_bytes or b"\r" in ws_bytes:
        return False, f"{filename} must preserve original LF line endings", None
    try:
        ws_text = ws_bytes.decode("utf-8")
        ref_text = ref_bytes.decode("utf-8")
    except UnicodeDecodeError as e:
        return False, f"{filename} is not valid UTF-8: {e}", None

    begin_marker = "# BEGIN EDIT"
    end_marker = "# END EDIT"
    if ws_text.count(begin_marker) != 1 or ws_text.count(end_marker) != 1:
        return False, f"{filename} must contain each marker string exactly once", None

    # Split reference and submission around exact marker lines
    ref_b = ref_text.index(begin_marker)
    ref_b_end = ref_text.index("\n", ref_b) + 1
    ref_e_line_start = ref_text.rindex("\n", 0, ref_text.index(end_marker)) + 1

    ws_b = ws_text.index(begin_marker)
    ws_b_end = ws_text.index("\n", ws_b) + 1
    ws_e = ws_text.index(end_marker)
    ws_e_line_start = ws_text.rindex("\n", 0, ws_e) + 1

    if ws_b >= ws_e:
        return False, f"{filename} markers out of order", None

    ref_prefix = ref_text[:ref_b_end]
    ref_suffix = ref_text[ref_e_line_start:]
    ws_prefix = ws_text[:ws_b_end]
    ws_suffix = ws_text[ws_e_line_start:]

    if ws_prefix != ref_prefix:
        return False, f"{filename} modified before # BEGIN EDIT", None
    if ws_suffix != ref_suffix:
        return False, f"{filename} modified after # END EDIT", None

    region = ws_text[ws_b_end:ws_e_line_start]
    lines = region.splitlines()
    first_code_line = None
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        first_code_line = ln
        break
    if first_code_line is None:
        return False, f"{filename} edit region has no method definition", None
    expected_def_prefix = f"    def {expected_func}("
    if not first_code_line.startswith(expected_def_prefix):
        return False, f"{filename} edit region must start with four-space-indented `def {expected_func}(`", None

    # Parse region wrapped in a dummy class to enforce exact single method AST
    wrapped = "class _Check:\n" + region + "\n"
    try:
        mod = ast.parse(wrapped)
    except SyntaxError as e:
        return False, f"{filename} edit region syntax error: {e}", None

    cls_node = mod.body[0]
    if len(cls_node.body) != 1 or not isinstance(cls_node.body[0], ast.FunctionDef):
        return False, f"{filename} edit region must contain only the single method `{expected_func}`", None
    fn = cls_node.body[0]
    if fn.name != expected_func:
        return False, f"{filename} method name mismatch: {fn.name}", None
    if fn.decorator_list:
        return False, f"{filename} method `{expected_func}` must have no decorators", None
    a = fn.args
    if a.posonlyargs or a.vararg or a.kwonlyargs or a.kwarg or a.defaults or a.kw_defaults:
        return False, f"{filename} method `{expected_func}` must have exact positional args {expected_args} with no defaults", None
    actual_args = [arg.arg for arg in a.args]
    if actual_args != expected_args:
        return False, f"{filename} method `{expected_func}` args {actual_args} != {expected_args}", None

    assembled = ref_prefix + region + ref_suffix
    return True, "ok", assembled


def _verify_and_stage(stage_dir: str):
    """Run all integrity checks and assemble fresh read-only staged modules."""
    checks = []

    # Check frozen modules in /workspace are unmodified vs /opt/array
    for mod_name in ("device.py", "losses.py", "run.py", "smoke.py"):
        ws_p = os.path.join(WORKSPACE, mod_name)
        ref_p = os.path.join(OPT_ARRAY, mod_name)
        ok = os.path.isfile(ws_p) and open(ws_p, "rb").read() == open(ref_p, "rb").read()
        checks.append((f"frozen_{mod_name}", ok, "ok" if ok else f"{mod_name} differs from installed reference"))

    ok_sp, msg_sp, sp_src = _check_edit_region("spatial.py", "recover", ["self", "p"])
    checks.append(("edit_region_spatial.py", ok_sp, msg_sp))

    ok_cd, msg_cd, cd_src = _check_edit_region("codec.py", "pack", ["self", "p", "z"])
    checks.append(("edit_region_codec.py", ok_cd, msg_cd))

    if not all(c[1] for c in checks):
        return False, checks

    # Assemble clean staged directory strictly from /opt/array + validated edit regions
    for mod_name in ("device.py", "losses.py", "run.py"):
        dst = os.path.join(stage_dir, mod_name)
        shutil.copyfile(os.path.join(OPT_ARRAY, mod_name), dst)
        os.chmod(dst, 0o444)

    for fname, src in (("spatial.py", sp_src), ("codec.py", cd_src)):
        dst = os.path.join(stage_dir, fname)
        with open(dst, "wb") as f:
            f.write(src.encode("utf-8"))
        os.chmod(dst, 0o444)

    os.chmod(stage_dir, 0o555)
    return True, checks


class IsolatedWorker:
    """Manages an unprivileged `nobody` worker process with pipe IPC & strict timeouts."""

    def __init__(self, stage_dir: str, empty_cwd: str, parent_tmp: str):
        self.stage_dir = stage_dir
        self.empty_cwd = empty_cwd
        self.parent_tmp = parent_tmp
        self.proc = None
        self.cmd_w = None
        self.res_r = None
        self.stdout_f = None
        self.stderr_f = None
        self.start_time = None
        self._start()

    def _start(self):
        cmd_r, cmd_w = os.pipe()
        res_r, res_w = os.pipe()
        os.set_inheritable(cmd_r, True)
        os.set_inheritable(res_w, True)

        self.stdout_f = tempfile.TemporaryFile(dir=self.parent_tmp)
        self.stderr_f = tempfile.TemporaryFile(dir=self.parent_tmp)

        pw = pwd.getpwnam("nobody")
        uid, gid = pw.pw_uid, pw.pw_gid

        worker_script_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker_runner.py")
        worker_script = os.path.join(self.parent_tmp, "..", "worker_runner.py")
        worker_script = os.path.abspath(worker_script)
        if not os.path.isfile(worker_script):
            shutil.copyfile(worker_script_src, worker_script)
            os.chmod(worker_script, 0o444)
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "PYTHONPATH": self.stage_dir,
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "HOME": self.empty_cwd,
        }

        def drop_privs():
            os.setgid(gid)
            os.setuid(uid)

        self.start_time = time.monotonic()
        self.proc = subprocess.Popen(
            [sys.executable, "-B", worker_script, "--cmd-fd", str(cmd_r), "--res-fd", str(res_w)],
            cwd=self.empty_cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self.stdout_f,
            stderr=self.stderr_f,
            pass_fds=(cmd_r, res_w),
            preexec_fn=drop_privs,
        )
        os.close(cmd_r)
        os.close(res_w)
        self.cmd_w = cmd_w
        self.res_r = res_r
        self._first_call = True

    def _read_exact_deadline(self, fd: int, n: int, deadline: float):
        chunks = []
        rem = n
        while rem > 0:
            wait = deadline - time.monotonic()
            if wait <= 0:
                return None, "timeout"
            rlist, _, _ = select.select([fd], [], [], wait)
            if not rlist:
                return None, "timeout"
            b = os.read(fd, rem)
            if not b:
                return None, "eof"
            chunks.append(b)
            rem -= len(b)
        return b"".join(chunks), None

    def _write_all_deadline(self, fd: int, data: bytes, deadline: float):
        view = memoryview(data)
        total = 0
        while total < len(view):
            wait = deadline - time.monotonic()
            if wait <= 0:
                return "timeout"
            _, wlist, _ = select.select([], [fd], [], wait)
            if not wlist:
                return "timeout"
            try:
                written = os.write(fd, view[total:])
            except BrokenPipeError:
                return "broken_pipe"
            if written <= 0:
                return "write_error"
            total += written
        return None

    def call(self, p: dict, check_pack_purity: bool = False):
        if self.proc is None or self.proc.poll() is not None:
            return None, None, {"ok": False, "error": "Worker already terminated", "elapsed_sec": 0.0, "peak_rss_mib": 0.0}

        call_start = self.start_time if self._first_call else time.monotonic()
        self._first_call = False
        deadline = call_start + PER_CALL_TIMEOUT_SEC

        buf = io.BytesIO()
        np.savez(buf, **p)
        payload = buf.getvalue()
        meta_bytes = json.dumps({"cmd": "run", "check_pack_purity": check_pack_purity}).encode("utf-8")
        frame = struct.pack(">QQ", len(meta_bytes), len(payload)) + meta_bytes + payload

        werr = self._write_all_deadline(self.cmd_w, frame, deadline)
        if werr is not None:
            self.close()
            return None, None, {"ok": False, "error": f"Worker write failure: {werr}", "elapsed_sec": time.monotonic() - call_start, "peak_rss_mib": 0.0}

        hdr, rerr = self._read_exact_deadline(self.res_r, 16, deadline)
        if rerr is not None:
            self.close()
            return None, None, {"ok": False, "error": f"Worker response {rerr} (> {PER_CALL_TIMEOUT_SEC}s or crashed)", "elapsed_sec": time.monotonic() - call_start, "peak_rss_mib": 0.0}
        mlen, plen = struct.unpack(">QQ", hdr)
        mbytes, rerr = self._read_exact_deadline(self.res_r, mlen, deadline)
        if rerr is not None:
            self.close()
            return None, None, {"ok": False, "error": f"Worker meta {rerr}", "elapsed_sec": time.monotonic() - call_start, "peak_rss_mib": 0.0}
        pbytes = b""
        if plen > 0:
            pbytes, rerr = self._read_exact_deadline(self.res_r, plen, deadline)
            if rerr is not None:
                self.close()
                return None, None, {"ok": False, "error": f"Worker payload {rerr}", "elapsed_sec": time.monotonic() - call_start, "peak_rss_mib": 0.0}

        wall = time.monotonic() - call_start
        res_meta = json.loads(mbytes.decode("utf-8"))
        rss_mib = res_meta.get("peak_rss_kib", 0) / 1024.0

        # Check stdout/stderr stayed completely empty
        out_sz = os.fstat(self.stdout_f.fileno()).st_size
        err_sz = os.fstat(self.stderr_f.fileno()).st_size
        if out_sz > 0 or err_sz > 0:
            self.stdout_f.seek(0)
            self.stderr_f.seek(0)
            out_preview = self.stdout_f.read(200).decode("utf-8", errors="replace")
            err_preview = self.stderr_f.read(200).decode("utf-8", errors="replace")
            return None, None, {
                "ok": False,
                "error": f"Non-empty stdout({out_sz}B)/stderr({err_sz}B): out={out_preview!r} err={err_preview!r}",
                "elapsed_sec": wall,
                "peak_rss_mib": rss_mib,
            }

        if not res_meta.get("ok", False):
            return None, None, {
                "ok": False,
                "error": res_meta.get("error", "Unknown worker error"),
                "elapsed_sec": wall,
                "peak_rss_mib": rss_mib,
            }

        if wall > PER_CALL_TIMEOUT_SEC:
            return None, None, {
                "ok": False,
                "error": f"Call exceeded {PER_CALL_TIMEOUT_SEC}s timeout ({wall:.2f}s)",
                "elapsed_sec": wall,
                "peak_rss_mib": rss_mib,
            }

        if rss_mib > PEAK_RSS_LIMIT_MIB:
            return None, None, {
                "ok": False,
                "error": f"Peak worker RSS {rss_mib:.1f} MiB > {PEAK_RSS_LIMIT_MIB:.0f} MiB",
                "elapsed_sec": wall,
                "peak_rss_mib": rss_mib,
            }

        with np.load(io.BytesIO(pbytes), allow_pickle=False) as out_npz:
            z = np.array(out_npz["z"], copy=True)
            words = np.array(out_npz["words"], copy=True)

        return z, words, {"ok": True, "elapsed_sec": wall, "peak_rss_mib": rss_mib}

    def close(self):
        if self.cmd_w is not None:
            try:
                mb = json.dumps({"cmd": "quit"}).encode("utf-8")
                os.write(self.cmd_w, struct.pack(">QQ", len(mb), 0) + mb)
            except OSError:
                pass
            try:
                os.close(self.cmd_w)
            except OSError:
                pass
            self.cmd_w = None
        if self.res_r is not None:
            try:
                os.close(self.res_r)
            except OSError:
                pass
            self.res_r = None
        if self.proc is not None:
            try:
                self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc = None
        if self.stdout_f is not None:
            self.stdout_f.close()
            self.stdout_f = None
        if self.stderr_f is not None:
            self.stderr_f.close()
            self.stderr_f = None


def check_hard_limits(z: np.ndarray, words: np.ndarray, p: dict):
    T = p["x"].shape[1]
    if not isinstance(z, np.ndarray) or z.dtype != np.float64 or z.shape != (16, T):
        return f"Bad z dtype/shape: {getattr(z, 'dtype', None)} {getattr(z, 'shape', None)}"
    if not np.all(np.isfinite(z)):
        return "Non-finite entries in z"
    if float(np.max(np.abs(z))) > 10.0:
        return f"max(|z|) = {float(np.max(np.abs(z))):.6f} > 10.0"

    if not isinstance(words, np.ndarray) or words.dtype != np.int64 or words.shape != (16, T // 8, 4):
        return f"Bad words dtype/shape: {getattr(words, 'dtype', None)} {getattr(words, 'shape', None)}"

    # Mandatory stages 0 and 1 in [0, 255]
    s01 = words[:, :, :2]
    if np.any((s01 < 0) | (s01 > 255)):
        return "Mandatory stages 0/1 contain values outside [0, 255]"

    # Optional stages 2 and 3 in {-1} U [0, 255]
    s2 = words[:, :, 2]
    s3 = words[:, :, 3]
    if np.any((s2 < -1) | (s2 > 255)) or np.any((s3 < -1) | (s3 > 255)):
        return "Optional stages 2/3 contain values outside {-1} U [0, 255]"

    # Stage 3 permitted only if stage 2 is present
    if np.any((s3 >= 0) & (s2 < 0)):
        return "Stage 3 present where stage 2 is absent"

    opt_bytes = int((s2 >= 0).sum() + (s3 >= 0).sum())
    budget = int(p["budget"])
    if opt_bytes > budget:
        return f"Optional bytes {opt_bytes} > budget {budget}"
    return None


class MetricEvaluator:
    def __init__(self):
        self.rvq = ref_codec.RVQ()
        self.win = torch.hamming_window(512, periodic=True, dtype=torch.float32).to(torch.float64)

    def score_recording(self, z: np.ndarray, words: np.ndarray, p: dict, truth: dict):
        L = truth["L"]
        J = truth["J"]
        Y = truth["Y"]
        H = truth["H"]
        pairs = p["pairs"]
        start = int(p["start"])

        # 1. Recovery RMS: stacked Z - J (16, 512) and L[H,:] (Z - J) (16, 512)
        err_j = z - J
        err_h = L[H, :] @ err_j
        stacked = np.vstack([err_j, err_h])
        rec_rms = float(np.sqrt(np.mean(stacked * stacked)))

        # Decode full stream Q and backup prefix Q0 using authoritative RVQ.decode (CPU int64 -> float32 -> float64)
        with torch.no_grad():
            Q = self.rvq.decode(torch.from_numpy(words)).numpy().astype(np.float64)
            words0 = words.copy()
            words0[:, :, 2:] = -1
            Q0 = self.rvq.decode(torch.from_numpy(words0)).numpy().astype(np.float64)

        P = L @ Q
        P0 = L @ Q0

        # 2. Full-field MAE(P - Y)
        mae_p = float(np.mean(np.abs(P - Y)))

        # 3. Spectral magnitude MAE(|F(P)| - |F(Y)|)
        FP = torch.fft.rfft(torch.from_numpy(P) * self.win, n=512, dim=-1, norm="ortho")
        FY = torch.fft.rfft(torch.from_numpy(Y) * self.win, n=512, dim=-1, norm="ortho")
        mae_f = float(torch.mean(torch.abs(torch.abs(FP) - torch.abs(FY))).item())

        # 4 & 5. Normalized differential replay D(P) on [start, start+128) and D0(P0) on [0, 512)
        d_errs = []
        d0_errs = []
        for h in range(4):
            i, j = int(pairs[h, 0]), int(pairs[h, 1])
            denom = float(np.linalg.norm(L[i] - L[j]))
            d_p = (P[i, start:start + 128] - P[j, start:start + 128]) / denom
            d_y = (Y[i, start:start + 128] - Y[j, start:start + 128]) / denom
            d_errs.append(np.abs(d_p - d_y))

            d0_p = (P0[i] - P0[j]) / denom
            d0_y = (Y[i] - Y[j]) / denom
            d0_errs.append(np.abs(d0_p - d0_y))

        mae_d = float(np.mean(np.concatenate(d_errs)))
        mae_d0 = float(np.mean(np.concatenate(d0_errs)))
        return {
            "rec_rms": rec_rms,
            "mae_p": mae_p,
            "mae_f": mae_f,
            "mae_d": mae_d,
            "mae_d0": mae_d0,
        }


def write_results(families: dict, cases: list, metrics_summary: dict, reward: float):
    os.makedirs(LOG_DIR, exist_ok=True)
    n_pass = sum(1 for c in cases if c["passed"])
    n_total = len(cases)
    payload = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_total - n_pass},
        "reward": reward,
        "families": families,
        "metrics": metrics_summary,
        "cases": cases,
    }
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with open(REWARD_TXT, "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


def main():
    t_suite_start = time.monotonic()
    cases = []
    families = {}
    metrics_summary = {
        "regimes": {},
        "pooled": {},
        "max_call_sec": 0.0,
        "max_rss_mib": 0.0,
        "early_rejected": False,
    }

    def add_case(family: str, name: str, passed: bool, detail: str = "", extra=None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if extra is not None:
            entry["extra"] = extra
        cases.append(entry)

    tmp_root = tempfile.mkdtemp(prefix="bme217_grade_")
    os.chmod(tmp_root, 0o711)  # allow nobody to traverse into staged_ro & empty_cwd
    stage_dir = os.path.join(tmp_root, "staged_ro")
    empty_cwd = os.path.join(tmp_root, "empty_cwd")
    parent_tmp = os.path.join(tmp_root, "parent_only")
    os.makedirs(stage_dir)
    os.makedirs(empty_cwd)
    os.makedirs(parent_tmp, mode=0o700)
    os.chmod(empty_cwd, 0o555)

    worker = None
    try:
        # Family 1: integrity_and_contract
        ok_stage, int_checks = _verify_and_stage(stage_dir)
        for cname, c_ok, c_msg in int_checks:
            add_case("integrity_and_contract", cname, c_ok, c_msg)
        families["integrity_and_contract"] = {
            "passed": ok_stage,
            "pass": sum(1 for _, ok, _ in int_checks if ok),
            "total": len(int_checks),
        }
        if not ok_stage:
            for fam in ("smoke_and_boundaries", "regime_slip", "regime_ocular", "regime_burst", "regime_memory", "pooled_and_determinism"):
                families[fam] = {"passed": False, "pass": 0, "total": 1, "skipped": True}
                add_case(fam, f"{fam}_skipped", False, "Skipped due to integrity_and_contract failure")
            write_results(families, cases, metrics_summary, 0.0)
            return

        worker = IsolatedWorker(stage_dir, empty_cwd, parent_tmp)
        evaluator = MetricEvaluator()
        hard_fail_seen = False

        # Family 2: smoke_and_boundaries
        smoke_and_b_cases = [("smoke_public", gen.generate_smoke_fixture())] + gen.generate_boundary_recordings()
        sb_pass = 0
        for bname, bp in smoke_and_b_cases:
            z, words, meta = worker.call(bp, check_pack_purity=True)
            metrics_summary["max_call_sec"] = max(metrics_summary["max_call_sec"], meta.get("elapsed_sec", 0.0))
            metrics_summary["max_rss_mib"] = max(metrics_summary["max_rss_mib"], meta.get("peak_rss_mib", 0.0))
            if not meta["ok"]:
                add_case("smoke_and_boundaries", bname, False, meta["error"])
                hard_fail_seen = True
                # Restart worker if it crashed so remaining diagnostics still run if possible
                if worker.proc is None or worker.proc.poll() is not None:
                    worker.close()
                    worker = IsolatedWorker(stage_dir, empty_cwd, parent_tmp)
                continue
            hl_err = check_hard_limits(z, words, bp)
            if hl_err is not None:
                add_case("smoke_and_boundaries", bname, False, hl_err)
                hard_fail_seen = True
            else:
                sb_pass += 1
                add_case(
                    "smoke_and_boundaries",
                    bname,
                    True,
                    f"ok ({meta['elapsed_sec']:.2f}s, {meta['peak_rss_mib']:.0f} MiB)",
                )
        families["smoke_and_boundaries"] = {
            "passed": sb_pass == len(smoke_and_b_cases),
            "pass": sb_pass,
            "total": len(smoke_and_b_cases),
        }

        # Families 3..6: Four scored regimes (16 recordings each)
        completed_regime_means = {}
        repeat_target = None  # (p_rep, z_orig, words_orig, label)
        early_rejected = False

        for regime in gen.REGIMES:
            fam_name = f"regime_{regime}"
            if early_rejected:
                families[fam_name] = {"passed": False, "pass": 0, "total": 1, "skipped": True}
                add_case(fam_name, f"{fam_name}_early_rejected", False, "Skipped after conclusive pooled early rejection")
                continue

            rec_metrics = []
            rec_ok_count = 0
            for idx in range(gen.RECORDINGS_PER_REGIME):
                p_rec, truth = gen.generate_scored_recording(regime, idx)
                z, words, meta = worker.call(p_rec, check_pack_purity=False)
                metrics_summary["max_call_sec"] = max(metrics_summary["max_call_sec"], meta.get("elapsed_sec", 0.0))
                metrics_summary["max_rss_mib"] = max(metrics_summary["max_rss_mib"], meta.get("peak_rss_mib", 0.0))

                if not meta["ok"]:
                    add_case(fam_name, f"{regime}_{idx:02d}", False, meta["error"])
                    hard_fail_seen = True
                    if worker.proc is None or worker.proc.poll() is not None:
                        worker.close()
                        worker = IsolatedWorker(stage_dir, empty_cwd, parent_tmp)
                    continue

                hl_err = check_hard_limits(z, words, p_rec)
                if hl_err is not None:
                    add_case(fam_name, f"{regime}_{idx:02d}", False, hl_err)
                    hard_fail_seen = True
                    continue

                sc = evaluator.score_recording(z, words, p_rec, truth)
                rec_metrics.append(sc)
                rec_ok_count += 1
                add_case(
                    fam_name,
                    f"{regime}_{idx:02d}",
                    True,
                    f"ok ({meta['elapsed_sec']:.2f}s)",
                    extra=sc,
                )
                if repeat_target is None and regime == "slip" and idx == 0:
                    repeat_target = (p_rec, z.copy(), words.copy(), "slip_00")

            # Compute regime averages & check 5 regime ceilings
            if rec_ok_count == gen.RECORDINGS_PER_REGIME:
                means = {k: float(np.mean([m[k] for m in rec_metrics])) for k in POOLED_LIMITS}
                completed_regime_means[regime] = means
                metrics_summary["regimes"][regime] = means
                limits = REGIME_LIMITS[regime]
                sla_pass = 0
                for k, lim in limits.items():
                    val = means[k]
                    ok_k = val <= lim
                    if ok_k:
                        sla_pass += 1
                    add_case(
                        fam_name,
                        f"{regime}_sla_{k}",
                        ok_k,
                        f"{val:.6f} <= {lim:.6f}" if ok_k else f"{val:.6f} > {lim:.6f}",
                    )
                fam_passed = (rec_ok_count == gen.RECORDINGS_PER_REGIME) and (sla_pass == len(limits))
                families[fam_name] = {
                    "passed": fam_passed,
                    "pass": rec_ok_count + sla_pass,
                    "total": gen.RECORDINGS_PER_REGIME + len(limits),
                    "means": means,
                }

                # Contract early rejection: zeros for outstanding regimes already exceed any pooled limit
                if len(completed_regime_means) < len(gen.REGIMES):
                    for k, plim in POOLED_LIMITS.items():
                        lb = sum(m[k] for m in completed_regime_means.values()) / 4.0
                        if lb > plim:
                            early_rejected = True
                            metrics_summary["early_rejected"] = True
                            metrics_summary["early_reject_reason"] = f"After {regime}, pooled lower bound for {k} is {lb:.6f} > {plim:.6f}"
                            break
            else:
                families[fam_name] = {
                    "passed": False,
                    "pass": rec_ok_count,
                    "total": gen.RECORDINGS_PER_REGIME + len(POOLED_LIMITS),
                }
                for k in POOLED_LIMITS:
                    add_case(fam_name, f"{regime}_sla_{k}", False, "Incomplete regime due to call/limit errors")

        # Family 7: pooled_and_determinism
        p7_pass = 0
        p7_total = 0

        # 7a. Five pooled SLA checks
        if len(completed_regime_means) == 4:
            pooled = {k: float(np.mean([completed_regime_means[r][k] for r in gen.REGIMES])) for k in POOLED_LIMITS}
            metrics_summary["pooled"] = pooled
            for k, lim in POOLED_LIMITS.items():
                p7_total += 1
                val = pooled[k]
                ok_k = val <= lim
                if ok_k:
                    p7_pass += 1
                add_case(
                    "pooled_and_determinism",
                    f"pooled_{k}",
                    ok_k,
                    f"{val:.6f} <= {lim:.6f}" if ok_k else f"{val:.6f} > {lim:.6f}",
                )
        else:
            for k, lim in POOLED_LIMITS.items():
                p7_total += 1
                lb = sum(m[k] for m in completed_regime_means.values()) / 4.0 if completed_regime_means else float("inf")
                add_case(
                    "pooled_and_determinism",
                    f"pooled_{k}",
                    False,
                    f"Incomplete/early-rejected (lower bound {lb:.6f} vs {lim:.6f})",
                )

        # 7b. Repeat check after scored batch (same persistent worker) AND in fresh isolated process
        if repeat_target is not None and not early_rejected:
            p_rep, z_orig, words_orig, rep_label = repeat_target

            # Post-batch repeat in same persistent worker
            p7_total += 1
            z_post, w_post, meta_post = worker.call(p_rep, check_pack_purity=True)
            metrics_summary["max_call_sec"] = max(metrics_summary["max_call_sec"], meta_post.get("elapsed_sec", 0.0))
            metrics_summary["max_rss_mib"] = max(metrics_summary["max_rss_mib"], meta_post.get("peak_rss_mib", 0.0))
            if not meta_post["ok"]:
                add_case("pooled_and_determinism", f"repeat_post_batch_{rep_label}", False, meta_post["error"])
            else:
                w_eq = bool(np.array_equal(w_post, words_orig))
                z_diff = np.abs(z_post - z_orig)
                z_tol = 1e-11 + 1e-11 * np.abs(z_orig)
                z_ok = bool(np.all(z_diff <= z_tol))
                if w_eq and z_ok:
                    p7_pass += 1
                    add_case("pooled_and_determinism", f"repeat_post_batch_{rep_label}", True, f"exact words, max|dz|={float(np.max(z_diff)):.2e}")
                else:
                    add_case("pooled_and_determinism", f"repeat_post_batch_{rep_label}", False, f"words_eq={w_eq}, max|dz|={float(np.max(z_diff)):.2e}")

            # Fresh isolated process repeat
            p7_total += 1
            fresh_worker = IsolatedWorker(stage_dir, empty_cwd, parent_tmp)
            try:
                z_fr, w_fr, meta_fr = fresh_worker.call(p_rep, check_pack_purity=True)
                metrics_summary["max_call_sec"] = max(metrics_summary["max_call_sec"], meta_fr.get("elapsed_sec", 0.0))
                metrics_summary["max_rss_mib"] = max(metrics_summary["max_rss_mib"], meta_fr.get("peak_rss_mib", 0.0))
            finally:
                fresh_worker.close()
            if not meta_fr["ok"]:
                add_case("pooled_and_determinism", f"repeat_fresh_proc_{rep_label}", False, meta_fr["error"])
            else:
                w_eq = bool(np.array_equal(w_fr, words_orig))
                z_diff = np.abs(z_fr - z_orig)
                z_tol = 1e-11 + 1e-11 * np.abs(z_orig)
                z_ok = bool(np.all(z_diff <= z_tol))
                if w_eq and z_ok:
                    p7_pass += 1
                    add_case("pooled_and_determinism", f"repeat_fresh_proc_{rep_label}", True, f"exact words, max|dz|={float(np.max(z_diff)):.2e}")
                else:
                    add_case("pooled_and_determinism", f"repeat_fresh_proc_{rep_label}", False, f"words_eq={w_eq}, max|dz|={float(np.max(z_diff)):.2e}")
        else:
            p7_total += 2
            add_case("pooled_and_determinism", "repeat_post_batch", False, "Skipped due to earlier failure/early rejection")
            add_case("pooled_and_determinism", "repeat_fresh_proc", False, "Skipped due to earlier failure/early rejection")

        # 7c. Resource budget check
        p7_total += 1
        res_ok = (metrics_summary["max_rss_mib"] <= PEAK_RSS_LIMIT_MIB) and (metrics_summary["max_call_sec"] <= PER_CALL_TIMEOUT_SEC)
        if res_ok:
            p7_pass += 1
        add_case(
            "pooled_and_determinism",
            "resource_budgets",
            res_ok,
            f"max_call={metrics_summary['max_call_sec']:.2f}s (<=30s), max_rss={metrics_summary['max_rss_mib']:.1f} MiB (<=3072 MiB)",
        )

        families["pooled_and_determinism"] = {
            "passed": p7_pass == p7_total,
            "pass": p7_pass,
            "total": p7_total,
        }

        metrics_summary["total_verify_sec"] = round(time.monotonic() - t_suite_start, 3)
        all_passed = (not hard_fail_seen) and all(f.get("passed", False) for f in families.values()) and all(c["passed"] for c in cases)
        reward = 1.0 if all_passed else 0.0
        write_results(families, cases, metrics_summary, reward)
    finally:
        if worker is not None:
            worker.close()
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
