"""Isolated candidate execution worker for BME-303 verification.

Runs strictly against /workspace/pipeline.py with no access to hidden ground truth.
Blocks subprocess spawning during pipeline.process and reports peak RSS (VmHWM).
"""

import contextlib
import io
import json
import multiprocessing
import os
import subprocess
import sys
import traceback
import numpy as np

# Isolate worker sys.path from /tests
sys.path = [p for p in sys.path if os.path.abspath(p) != os.path.dirname(os.path.abspath(__file__))]
sys.path.insert(0, "/workspace")


def _read_vmhwm_kib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1])
    except OSError:
        pass
    return 0.0


def _forbidden(*args, **kwargs):
    raise RuntimeError("Subprocess creation is forbidden by CONTRACT.md")


@contextlib.contextmanager
def _block_subprocesses():
    orig_popen = subprocess.Popen
    orig_system = os.system
    orig_fork = getattr(os, "fork", None)
    orig_posix_spawn = getattr(os, "posix_spawn", None)
    orig_mp_process = multiprocessing.Process
    subprocess.Popen = _forbidden
    os.system = _forbidden
    if orig_fork is not None:
        os.fork = _forbidden
    if orig_posix_spawn is not None:
        os.posix_spawn = _forbidden
    multiprocessing.Process = _forbidden
    try:
        yield
    finally:
        subprocess.Popen = orig_popen
        os.system = orig_system
        if orig_fork is not None:
            os.fork = orig_fork
        if orig_posix_spawn is not None:
            os.posix_spawn = orig_posix_spawn
        multiprocessing.Process = orig_mp_process


def main() -> int:
    if len(sys.argv) != 3:
        sys.stderr.write("Usage: worker_runner.py <io_dir> <status_fd>\n")
        return 2
    io_dir = sys.argv[1]
    status_fd = int(sys.argv[2])
    status_out = os.fdopen(status_fd, "w", encoding="utf-8", buffering=1)

    try:
        import pipeline  # noqa: E402
    except Exception as exc:
        status_out.write(json.dumps({
            "ok": False,
            "error": f"Failed importing /workspace/pipeline.py: {exc}",
            "traceback": traceback.format_exc(),
        }) + "\n")
        status_out.close()
        return 1

    status_out.write(json.dumps({"ok": True, "ready": True, "vmhwm_kib": _read_vmhwm_kib()}) + "\n")

    for line in sys.stdin:
        cmd = line.strip()
        if not cmd:
            continue
        if cmd == "QUIT":
            break
        if cmd != "RUN":
            status_out.write(json.dumps({"ok": False, "error": f"Unknown cmd: {cmd}"}) + "\n")
            continue
        try:
            phone = np.load(os.path.join(io_dir, "phone.npy"), allow_pickle=False)
            scope = np.load(os.path.join(io_dir, "scope.npy"), allow_pickle=False)
            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf), _block_subprocesses():
                wave, moments = pipeline.process(phone, scope)
            m, s = moments
            wave_arr = np.asarray(wave, dtype=np.float64)
            m_arr = np.asarray(m, dtype=np.float64)
            s_arr = np.asarray(s, dtype=np.float64)
            if wave_arr.shape != (12000,) or not np.all(np.isfinite(wave_arr)):
                raise ValueError(f"Invalid wave shape/finiteness: {wave_arr.shape}")
            if not np.all((wave_arr >= -1.0) & (wave_arr <= 1.0)):
                raise ValueError("wave out of [-1, 1]")
            if m_arr.shape != (128,) or not np.all(np.isfinite(m_arr)):
                raise ValueError(f"Invalid location shape/finiteness: {m_arr.shape}")
            if not np.all((m_arr >= -20.0) & (m_arr <= 30.0)):
                raise ValueError("location out of [-20, 30]")
            if s_arr.shape != (128,) or not np.all(np.isfinite(s_arr)):
                raise ValueError(f"Invalid scale shape/finiteness: {s_arr.shape}")
            if not np.all((s_arr >= 0.00099) & (s_arr <= 20.0)):
                raise ValueError("scale out of [0.00099, 20]")

            np.save(os.path.join(io_dir, "out_wave.npy"), wave_arr)
            np.save(os.path.join(io_dir, "out_m.npy"), m_arr)
            np.save(os.path.join(io_dir, "out_s.npy"), s_arr)

            status_out.write(json.dumps({
                "ok": True,
                "stdout_len": len(stdout_buf.getvalue()),
                "vmhwm_kib": _read_vmhwm_kib(),
            }) + "\n")
        except Exception as exc:
            status_out.write(json.dumps({
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "vmhwm_kib": _read_vmhwm_kib(),
            }) + "\n")

    status_out.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
