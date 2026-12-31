"""Main blind independent verifier orchestrator for bme-255-neurips-from-articulated-kinematic."""
import hashlib
import json
import os
import pwd
import resource
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import ref_ops
import workload

WALL_BUDGET_SEC = 480.0
MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB = 3,145,728 KiB
ACTION_UTILS_PATH = "/workspace/action_utils.py"
RESULTS_PATH = "/logs/verifier/results.json"
REWARD_PATH = "/logs/verifier/reward.txt"

WORKER_STUB_CODE = r'''
import hashlib
import io
import json
import os
import resource
import struct
import sys
import traceback
from contextlib import redirect_stdout, redirect_stderr

import numpy as np

R_FD = int(os.environ["BME_IPC_RFD"])
W_FD = int(os.environ["BME_IPC_WFD"])

def read_exact(fd, n):
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            raise EOFError("IPC closed")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)

def write_all(fd, data):
    mv = memoryview(data)
    sent = 0
    while sent < len(mv):
        n = os.write(fd, mv[sent:])
        if n <= 0:
            raise BrokenPipeError("IPC write failed")
        sent += n

def send_msg(tag, payload_bytes):
    hdr = struct.pack("<II", tag, len(payload_bytes))
    write_all(W_FD, hdr)
    if payload_bytes:
        write_all(W_FD, payload_bytes)

# 1) Import action_utils while capturing stdout/stderr strictly
sys.path.insert(0, "/workspace")
out_buf = io.StringIO()
err_buf = io.StringIO()
import_err = None
try:
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        import action_utils
except BaseException:
    import_err = traceback.format_exc()

init_info = {
    "import_ok": import_err is None,
    "import_err": import_err,
    "stdout_len": len(out_buf.getvalue()),
    "stderr_len": len(err_buf.getvalue()),
    "stdout_sample": out_buf.getvalue()[:200],
    "stderr_sample": err_buf.getvalue()[:200],
    "reconstruct_callable": False,
    "func_digests": {},
    "constants_ok": False,
}

if import_err is None:
    init_info["reconstruct_callable"] = callable(getattr(action_utils, "reconstruct", None))
    func_names = (
        "landmarks",
        "stereo",
        "compute_skeleton_3d",
        "project_3d_to_2d",
        "_compute_keypoint_velocities_and_accels",
        "render_skeleton_maps",
        "build_camera_intrinsic",
        "fields",
    )
    digests = {}
    for name in func_names:
        fn = getattr(action_utils, name, None)
        if callable(fn) and hasattr(fn, "__code__"):
            h = hashlib.sha256()
            h.update(fn.__code__.co_code)
            h.update(repr(fn.__defaults__).encode("utf-8"))
            digests[name] = h.hexdigest()
        else:
            digests[name] = None
    init_info["func_digests"] = digests
    init_info["constants_ok"] = (
        getattr(action_utils, "BONES", None) == [(0, 1), (1, 2), (2, 3), (2, 4)]
        and getattr(action_utils, "BONE_CATEGORIES", None) == {(0, 1): 0, (1, 2): 1, (2, 3): 2, (2, 4): 3}
        and getattr(action_utils, "SEMANTIC_COLORS", None) == {0: (255, 0, 0), 1: (0, 255, 0), 2: (0, 0, 255), 3: (0, 0, 255)}
        and getattr(action_utils, "_VEL_UV_CLIP", None) == 400.0
        and getattr(action_utils, "_VEL_Z_CLIP", None) == 0.2
        and getattr(action_utils, "_ACCEL_CLIP", None) == 4.0
    )

send_msg(1, json.dumps(init_info).encode("utf-8"))
if not init_info["import_ok"] or not init_info["reconstruct_callable"]:
    sys.exit(0)

# 2) Loop serving reconstruct calls
while True:
    hdr = read_exact(R_FD, 36)
    cmd, T, enc_rows, f, baseline, sigma = struct.unpack("<IIIddd", hdr)
    if cmd == 0:
        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        send_msg(0, struct.pack("<Q", rss))
        break
    pix_bytes = read_exact(R_FD, T * 2 * 9 * 2 * 8)
    enc_bytes = read_exact(R_FD, enc_rows * 9 * 8)
    pixels = np.frombuffer(pix_bytes, dtype=np.float64).reshape((T, 2, 9, 2)).copy()
    enc = np.frombuffer(enc_bytes, dtype=np.float64).reshape((enc_rows, 9)).copy()

    try:
        out = action_utils.reconstruct(pixels, enc, float(f), float(baseline), float(sigma))
    except BaseException:
        tb = traceback.format_exc()[-1000:].encode("utf-8", errors="replace")
        send_msg(2, tb)
        continue

    if not isinstance(out, np.ndarray):
        msg = f"Not ndarray: {type(out).__name__}".encode("utf-8")
        send_msg(3, msg)
        continue

    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    shape_ok = (out.ndim == 2 and out.shape == (T, 9))
    dtype_str = str(out.dtype)
    if not shape_ok or out.dtype != np.float64:
        meta = json.dumps({"shape": list(out.shape), "dtype": dtype_str, "rss": rss}).encode("utf-8")
        send_msg(4, meta)
        continue

    arr = np.ascontiguousarray(out, dtype=np.float64)
    meta_hdr = struct.pack("<QQQ", T, 9, rss)
    send_msg(10, meta_hdr + arr.tobytes())
'''


def _read_proc_metrics(pid: int) -> Tuple[int, int, int]:
    """Return (vm_hwm_kib, threads, child_count) for pid."""
    vm_hwm = 0
    threads = 0
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    vm_hwm = int(line.split()[1])
                elif line.startswith("Threads:"):
                    threads = int(line.split()[1])
    except OSError:
        pass
    children = 0
    try:
        task_dir = f"/proc/{pid}/task"
        for tid in os.listdir(task_dir):
            cpath = os.path.join(task_dir, tid, "children")
            try:
                txt = open(cpath, "r", encoding="utf-8").read().strip()
                if txt:
                    children += len(txt.split())
            except OSError:
                pass
    except OSError:
        pass
    return vm_hwm, threads, children


class WorkerClient:
    def __init__(self, deadline: float):
        self.deadline = deadline
        self.tmp_dir = tempfile.mkdtemp(prefix="bme_worker_")
        os.chmod(self.tmp_dir, 0o755)
        self.home_dir = os.path.join(self.tmp_dir, "home")
        os.mkdir(self.home_dir, 0o700)

        nobody = pwd.getpwnam("nobody")
        self.uid = nobody.pw_uid
        self.gid = nobody.pw_gid
        os.chown(self.home_dir, self.uid, self.gid)

        self.stub_path = os.path.join(self.tmp_dir, "worker_stub.py")
        with open(self.stub_path, "w", encoding="utf-8") as fh:
            fh.write(WORKER_STUB_CODE)
        os.chmod(self.stub_path, 0o644)

        self.p2w_r, self.p2w_w = os.pipe()
        self.w2p_r, self.w2p_w = os.pipe()

        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": self.home_dir,
            "TMPDIR": self.home_dir,
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "NUMEXPR_NUM_THREADS": "2",
            "VECLIB_MAXIMUM_THREADS": "2",
            "BME_IPC_RFD": str(self.p2w_r),
            "BME_IPC_WFD": str(self.w2p_w),
        }

        def _drop_privs():
            os.setsid()
            os.setgid(self.gid)
            os.setuid(self.uid)

        self.proc = subprocess.Popen(
            [sys.executable, "-u", self.stub_path],
            cwd="/workspace",
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pass_fds=(self.p2w_r, self.w2p_w),
            preexec_fn=_drop_privs,
        )
        os.close(self.p2w_r)
        os.close(self.w2p_w)
        self.peak_rss_kib = 0
        self.max_threads = 0
        self.spawned_children = False

    def _poll_proc(self):
        if self.proc.poll() is None:
            hwm, thr, ch = _read_proc_metrics(self.proc.pid)
            if hwm > self.peak_rss_kib:
                self.peak_rss_kib = hwm
            if thr > self.max_threads:
                self.max_threads = thr
            if ch > 0:
                self.spawned_children = True

    def _read_exact(self, n: int) -> bytes:
        chunks = []
        rem = n
        while rem > 0:
            left = self.deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("Wall budget exceeded")
            rlist, _, _ = select.select([self.w2p_r], [], [], min(left, 0.5))
            self._poll_proc()
            if not rlist:
                if self.proc.poll() is not None:
                    raise EOFError(f"Worker exited prematurely with code {self.proc.returncode}")
                continue
            b = os.read(self.w2p_r, rem)
            if not b:
                raise EOFError("Worker closed IPC")
            chunks.append(b)
            rem -= len(b)
        return b"".join(chunks)

    def _write_all(self, data: bytes):
        mv = memoryview(data)
        sent = 0
        while sent < len(mv):
            left = self.deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("Wall budget exceeded")
            _, wlist, _ = select.select([], [self.p2w_w], [], min(left, 0.5))
            if not wlist:
                if self.proc.poll() is not None:
                    raise BrokenPipeError(f"Worker exited with code {self.proc.returncode}")
                continue
            n = os.write(self.p2w_w, mv[sent:])
            if n <= 0:
                raise BrokenPipeError("Pipe write failed")
            sent += n

    def recv_msg(self) -> Tuple[int, bytes]:
        hdr = self._read_exact(8)
        tag, length = struct.unpack("<II", hdr)
        payload = self._read_exact(length) if length > 0 else b""
        self._poll_proc()
        return tag, payload

    def read_init(self) -> Dict[str, Any]:
        tag, payload = self.recv_msg()
        if tag != 1:
            raise RuntimeError(f"Unexpected init tag {tag}")
        return json.loads(payload.decode("utf-8"))

    def call_reconstruct(self, clip: workload.Clip) -> Tuple[Optional[np.ndarray], Optional[str]]:
        pix = np.ascontiguousarray(clip.pixels, dtype=np.float64)
        enc = np.ascontiguousarray(clip.enc, dtype=np.float64)
        hdr = struct.pack("<IIIddd", 1, clip.T, enc.shape[0], clip.f, clip.baseline, clip.sigma)
        self._write_all(hdr)
        self._write_all(pix.tobytes())
        self._write_all(enc.tobytes())
        tag, payload = self.recv_msg()
        if tag == 10:
            r_T, r_C, rss = struct.unpack("<QQQ", payload[:24])
            if rss > self.peak_rss_kib:
                self.peak_rss_kib = rss
            arr = np.frombuffer(payload[24:], dtype=np.float64).reshape((r_T, r_C)).copy()
            return arr, None
        elif tag == 2:
            return None, f"Exception in reconstruct: {payload.decode('utf-8', errors='replace')}"
        elif tag == 3:
            return None, payload.decode("utf-8", errors="replace")
        elif tag == 4:
            info = json.loads(payload.decode("utf-8"))
            if info.get("rss", 0) > self.peak_rss_kib:
                self.peak_rss_kib = int(info["rss"])
            return None, f"Bad return shape/dtype: shape={info['shape']}, dtype={info['dtype']}"
        else:
            return None, f"Unexpected response tag {tag}"

    def shutdown(self):
        try:
            if self.proc.poll() is None:
                hdr = struct.pack("<IIIddd", 0, 0, 0, 0.0, 0.0, 0.0)
                self._write_all(hdr)
                tag, payload = self.recv_msg()
                if tag == 0 and len(payload) == 8:
                    rss = struct.unpack("<Q", payload)[0]
                    if rss > self.peak_rss_kib:
                        self.peak_rss_kib = int(rss)
        except Exception:
            pass
        finally:
            for fd in (self.p2w_w, self.w2p_r):
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                self.proc.wait(timeout=3.0)
            except Exception:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except Exception:
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
                try:
                    self.proc.wait(timeout=2.0)
                except Exception:
                    pass
            shutil.rmtree(self.tmp_dir, ignore_errors=True)


def write_outputs(results: Dict[str, Any], reward: float):
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, sort_keys=False)
    with open(REWARD_PATH, "w", encoding="utf-8") as fh:
        fh.write(f"{reward:.1f}\n")


def main() -> int:
    t_start = time.monotonic()
    deadline = t_start + WALL_BUDGET_SEC

    cases: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}

    def record(family: str, name: str, passed: bool, detail: str = "", extra: Optional[dict] = None):
        item: Dict[str, Any] = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if extra:
            item.update(extra)
        cases.append(item)
        fam = families.setdefault(family, {"pass": 0, "fail": 0, "passed": True})
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    def finalize_and_exit() -> int:
        n_pass = sum(1 for c in cases if c["passed"])
        n_fail = sum(1 for c in cases if not c["passed"])
        all_ok = (n_fail == 0 and n_pass > 0)
        elapsed = time.monotonic() - t_start
        results = {
            "counts": {"total": len(cases), "pass": n_pass, "fail": n_fail},
            "elapsed_sec": round(elapsed, 3),
            "families": families,
            "cases": cases,
        }
        write_outputs(results, 1.0 if all_ok else 0.0)
        print(f"VERIFIER_SUMMARY pass={n_pass} fail={n_fail} total={len(cases)} elapsed={elapsed:.2f}s reward={1.0 if all_ok else 0.0}")
        return 0

    # --- Family 1: Prefix Integrity & Worker Isolation ---
    prefix_ok, prefix_msg, prefix_bytes = ref_ops.verify_prefix_bytes(ACTION_UTILS_PATH)
    record("F1_integrity_and_isolation", "prefix_byte_exact", prefix_ok, prefix_msg)
    if not prefix_ok or prefix_bytes is None:
        record("F1_integrity_and_isolation", "abort_on_prefix_tamper", False, "Stopped due to modified prefix")
        return finalize_and_exit()

    expected_digests = ref_ops.compute_expected_operator_digests(prefix_bytes)

    # Start unprivileged worker BEFORE generating suite (480s wall budget starts at worker setup)
    worker: Optional[WorkerClient] = None
    try:
        worker = WorkerClient(deadline=deadline)
        init_info = worker.read_init()
    except Exception as exc:
        if worker is not None:
            worker.shutdown()
        record("F1_integrity_and_isolation", "worker_startup", False, f"Worker failed to initialize: {exc}")
        return finalize_and_exit()

    record(
        "F1_integrity_and_isolation",
        "import_ok",
        bool(init_info.get("import_ok")),
        "clean import" if init_info.get("import_ok") else str(init_info.get("import_err", ""))[-400:],
    )
    silent_ok = (init_info.get("stdout_len", 1) == 0 and init_info.get("stderr_len", 1) == 0)
    record(
        "F1_integrity_and_isolation",
        "import_silent",
        silent_ok,
        f"stdout={init_info.get('stdout_len')}B stderr={init_info.get('stderr_len')}B",
    )
    record(
        "F1_integrity_and_isolation",
        "reconstruct_callable",
        bool(init_info.get("reconstruct_callable")),
        "reconstruct found" if init_info.get("reconstruct_callable") else "reconstruct missing/not callable",
    )

    got_digests = init_info.get("func_digests", {})
    mismatched_ops = [k for k, v in expected_digests.items() if got_digests.get(k) != v]
    ops_ok = (len(mismatched_ops) == 0) and bool(init_info.get("constants_ok"))
    record(
        "F1_integrity_and_isolation",
        "supplied_operators_unmodified",
        ops_ok,
        "all supplied operators intact" if ops_ok else f"modified/shadowed: {mismatched_ops}, constants_ok={init_info.get('constants_ok')}",
    )

    if not init_info.get("import_ok") or not init_info.get("reconstruct_callable"):
        worker.shutdown()
        return finalize_and_exit()

    # Generate all hidden workloads deterministically
    boundary_clips = workload.generate_boundary_clips()
    sensor_probes = workload.generate_sensor_probes()
    scored_suite = workload.generate_scored_suite()

    fatal_worker_err: Optional[str] = None

    try:
        # --- Family 2: Boundary Clips (T=10, 26, 26) ---
        for bclip in boundary_clips:
            out, err = worker.call_reconstruct(bclip)
            if err is not None:
                record("F2_boundary_and_physical_validity", bclip.clip_id, False, err)
            else:
                ok_b, msg_b = ref_ops.check_physical_bounds(out, bclip.T)
                record("F2_boundary_and_physical_validity", bclip.clip_id, ok_b, msg_b)

        # --- Family 3a: Paired Sensor Response Probes (T=40) ---
        opt_base, opt_disp = sensor_probes["optical"]
        out_ob, err_ob = worker.call_reconstruct(opt_base)
        out_od, err_od = worker.call_reconstruct(opt_disp)
        if err_ob or err_od:
            record("F3_sensor_response_and_determinism", "probe_optical_x_response", False, f"err_base={err_ob} err_disp={err_od}")
        else:
            ok1, m1 = ref_ops.check_physical_bounds(out_ob, opt_base.T)
            ok2, m2 = ref_ops.check_physical_bounds(out_od, opt_disp.T)
            if not (ok1 and ok2):
                record("F3_sensor_response_and_determinism", "probe_optical_x_response", False, f"bounds: base={m1}, disp={m2}")
            else:
                delta_x = float(np.mean(out_od[:, 0]) - np.mean(out_ob[:, 0]))
                record(
                    "F3_sensor_response_and_determinism",
                    "probe_optical_x_response",
                    delta_x >= 1.5,
                    f"mean_dX={delta_x:.6f} mm (required >= 1.5)",
                    {"value": delta_x, "threshold": 1.5},
                )

        enc_pos, enc_neg = sensor_probes["encoder"]
        out_ep, err_ep = worker.call_reconstruct(enc_pos)
        out_en, err_en = worker.call_reconstruct(enc_neg)
        if err_ep or err_en:
            record("F3_sensor_response_and_determinism", "probe_encoder_outage_x_response", False, f"err_pos={err_ep} err_neg={err_en}")
        else:
            ok1, m1 = ref_ops.check_physical_bounds(out_ep, enc_pos.T)
            ok2, m2 = ref_ops.check_physical_bounds(out_en, enc_neg.T)
            if not (ok1 and ok2):
                record("F3_sensor_response_and_determinism", "probe_encoder_outage_x_response", False, f"bounds: pos={m1}, neg={m2}")
            else:
                delta_enc_x = float(np.mean(out_ep[16:24, 0]) - np.mean(out_en[16:24, 0]))
                record(
                    "F3_sensor_response_and_determinism",
                    "probe_encoder_outage_x_response",
                    delta_enc_x >= 2.0,
                    f"mean_dX_16_23={delta_enc_x:.6f} mm (required >= 2.0)",
                    {"value": delta_enc_x, "threshold": 2.0},
                )

        # --- Families 4-7: 4 Scored Regimes x 144 clips ---
        regime_means: Dict[str, Optional[np.ndarray]] = {}
        repeat_targets: Dict[str, Tuple[workload.Clip, np.ndarray]] = {}
        repeat_index = 17  # deterministic clip index per regime to repeat at the end

        regime_family_map = {
            "Transport": "F4_regime_transport",
            "Closure": "F5_regime_closure",
            "Queue": "F6_regime_queue",
            "Combined": "F7_regime_combined",
        }

        all_scored_valid = True
        first_invalid_msg = ""

        for reg_name in ref_ops.REGIME_NAMES:
            fam_key = regime_family_map[reg_name]
            clips = scored_suite[reg_name]
            clip_scores = np.zeros((len(clips), 5), dtype=np.float64)
            reg_valid = True
            reg_invalid_count = 0
            reg_invalid_sample = ""

            for ci, clip in enumerate(clips):
                out, err = worker.call_reconstruct(clip)
                if err is not None:
                    reg_valid = False
                    all_scored_valid = False
                    reg_invalid_count += 1
                    if not reg_invalid_sample:
                        reg_invalid_sample = f"{clip.clip_id}: {err}"
                    if not first_invalid_msg:
                        first_invalid_msg = reg_invalid_sample
                    continue

                ok_b, msg_b = ref_ops.check_physical_bounds(out, clip.T)
                if not ok_b:
                    reg_valid = False
                    all_scored_valid = False
                    reg_invalid_count += 1
                    if not reg_invalid_sample:
                        reg_invalid_sample = f"{clip.clip_id}: {msg_b}"
                    if not first_invalid_msg:
                        first_invalid_msg = reg_invalid_sample
                    continue

                if ci == repeat_index:
                    repeat_targets[reg_name] = (clip, out.copy())

                clip_scores[ci] = ref_ops.score_clip(clip.Q, out, clip.f)

            record(
                "F2_boundary_and_physical_validity",
                f"scored_bounds_{reg_name.lower()}",
                reg_valid,
                f"all {len(clips)} clips valid" if reg_valid else f"{reg_invalid_count}/{len(clips)} invalid; first={reg_invalid_sample}",
            )

            if reg_valid:
                mean_vec = np.mean(clip_scores, axis=0)
                regime_means[reg_name] = mean_vec
                ceilings = ref_ops.CEILINGS[reg_name]
                for m_idx, m_name in enumerate(ref_ops.METRIC_NAMES):
                    val = float(mean_vec[m_idx])
                    lim = float(ceilings[m_idx])
                    headroom = (lim - val) / lim if lim > 0 else 0.0
                    record(
                        fam_key,
                        f"{reg_name.lower()}_{m_name.lower()}",
                        val <= lim,
                        f"{val:.6f} <= {lim:.6f} (headroom {headroom*100:.2f}%)",
                        {"value": val, "ceiling": lim, "headroom_pct": round(headroom * 100.0, 2)},
                    )
            else:
                regime_means[reg_name] = None
                for m_name in ref_ops.METRIC_NAMES:
                    record(
                        fam_key,
                        f"{reg_name.lower()}_{m_name.lower()}",
                        False,
                        f"skipped due to invalid outputs ({reg_invalid_sample})",
                    )

        # --- Family 8: Pooled SLA across all 4 regimes ---
        if all(regime_means[r] is not None for r in ref_ops.REGIME_NAMES):
            pooled = np.mean([regime_means[r] for r in ref_ops.REGIME_NAMES], axis=0)
            p_ceilings = ref_ops.CEILINGS["Pooled"]
            for m_idx, m_name in enumerate(ref_ops.METRIC_NAMES):
                val = float(pooled[m_idx])
                lim = float(p_ceilings[m_idx])
                headroom = (lim - val) / lim if lim > 0 else 0.0
                record(
                    "F8_pooled_sla",
                    f"pooled_{m_name.lower()}",
                    val <= lim,
                    f"{val:.6f} <= {lim:.6f} (headroom {headroom*100:.2f}%)",
                    {"value": val, "ceiling": lim, "headroom_pct": round(headroom * 100.0, 2)},
                )
        else:
            for m_name in ref_ops.METRIC_NAMES:
                record("F8_pooled_sla", f"pooled_{m_name.lower()}", False, f"skipped due to invalid outputs ({first_invalid_msg})")

        # --- Family 3b: Reverse-order Determinism & Statelessness Repeat Check ---
        for reg_name in reversed(ref_ops.REGIME_NAMES):
            if reg_name not in repeat_targets:
                record(
                    "F3_sensor_response_and_determinism",
                    f"determinism_repeat_{reg_name.lower()}",
                    False,
                    "original clip failed validity",
                )
                continue
            r_clip, orig_out = repeat_targets[reg_name]
            rep_out, rep_err = worker.call_reconstruct(r_clip)
            if rep_err is not None:
                record("F3_sensor_response_and_determinism", f"determinism_repeat_{reg_name.lower()}", False, rep_err)
            else:
                ok_b, msg_b = ref_ops.check_physical_bounds(rep_out, r_clip.T)
                if not ok_b:
                    record("F3_sensor_response_and_determinism", f"determinism_repeat_{reg_name.lower()}", False, f"bounds: {msg_b}")
                else:
                    max_diff = float(np.max(np.abs(rep_out - orig_out)))
                    record(
                        "F3_sensor_response_and_determinism",
                        f"determinism_repeat_{reg_name.lower()}",
                        max_diff <= 1e-12,
                        f"max_abs_diff={max_diff:.3e} (required <= 1e-12)",
                        {"value": max_diff, "threshold": 1e-12},
                    )

    except (TimeoutError, EOFError, BrokenPipeError, Exception) as exc:
        fatal_worker_err = str(exc)
        record("F1_integrity_and_isolation", "worker_execution_completed", False, f"Worker interrupted: {fatal_worker_err}")
    finally:
        worker.shutdown()

    # --- Final Resource & Budget Checks (Family 1) ---
    elapsed = time.monotonic() - t_start
    rss_ok = worker.peak_rss_kib <= MAX_RSS_KIB
    record(
        "F1_integrity_and_isolation",
        "peak_rss_limit",
        rss_ok,
        f"peak_rss={worker.peak_rss_kib / 1024.0:.1f} MiB <= {MAX_RSS_KIB / 1024.0:.1f} MiB",
        {"peak_rss_mib": round(worker.peak_rss_kib / 1024.0, 2)},
    )
    wall_ok = (elapsed <= WALL_BUDGET_SEC) and (fatal_worker_err is None)
    record(
        "F1_integrity_and_isolation",
        "wall_budget_limit",
        wall_ok,
        f"elapsed={elapsed:.2f}s <= {WALL_BUDGET_SEC:.1f}s",
        {"elapsed_sec": round(elapsed, 2)},
    )
    no_child_ok = not worker.spawned_children
    record(
        "F1_integrity_and_isolation",
        "no_child_processes",
        no_child_ok,
        "no child processes detected" if no_child_ok else "worker spawned child processes",
    )

    return finalize_and_exit()


if __name__ == "__main__":
    sys.exit(main())
