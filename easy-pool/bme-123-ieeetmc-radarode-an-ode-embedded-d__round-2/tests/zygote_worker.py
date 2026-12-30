"""Zero-truth zygote worker: executes one streaming session per isolated forked child.

Security and isolation properties:
- Never holds verifier ground truth, seeds, or family metadata.
- Imports only numpy, scipy, and torch (single-thread CPU) before forking.
- Each session runs in a brand-new forked leaf child with:
  * sys.path restricted to ONLY the staged isolated package directory (no /workspace, no /tests)
  * fresh empty temp working directory
  * fresh import of staged nets.decoder and nets.ODE_solver
  * fresh CNNLSTMDecoder().eval() and ECGParameterEstimator().eval() instances
  * one epoch received at a time over a private UNIX socket; output returned before next epoch is sent
  * stdout/stderr redirected away from protocol channel
  * peak RSS measured via resource.getrusage(RUSAGE_SELF).ru_maxrss
"""
from __future__ import annotations

import os
import pickle
import resource
import shutil
import signal
import socket
import struct
import sys
import tempfile
import time
import traceback

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np  # noqa: E402
import scipy  # noqa: F401, E402
import torch  # noqa: E402

torch.set_num_threads(1)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("Socket closed mid-message")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(sock: socket.socket):
    header = _recv_exact(sock, 8)
    (length,) = struct.unpack("!Q", header)
    payload = _recv_exact(sock, length)
    return pickle.loads(payload)


def _send_msg(sock: socket.socket, obj) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!Q", len(payload)) + payload)


def _run_leaf_session(conn: socket.socket, stage_dir: str) -> None:
    leaf_cwd = tempfile.mkdtemp(prefix="leaf_cwd_")
    devnull_fd = os.open(os.devnull, os.O_RDWR)
    try:
        # Redirect stdio so candidate print() cannot touch anything
        os.dup2(devnull_fd, 0)
        os.dup2(devnull_fd, 1)
        os.dup2(devnull_fd, 2)
        os.close(devnull_fd)
        devnull_fd = -1

        os.chdir(leaf_cwd)

        # Restrict sys.path: prepend stage_dir and strip /workspace, /tests, and script dir
        cleaned_path = [stage_dir]
        for entry in sys.path:
            abs_entry = os.path.abspath(entry) if entry else ""
            if not abs_entry:
                continue
            if abs_entry.startswith("/workspace") or abs_entry.startswith("/tests"):
                continue
            if abs_entry == os.path.abspath(os.path.dirname(__file__)):
                continue
            if abs_entry not in cleaned_path:
                cleaned_path.append(abs_entry)
        sys.path[:] = cleaned_path

        # Remove any stale nets modules if present
        for mod_name in list(sys.modules):
            if mod_name == "nets" or mod_name.startswith("nets."):
                del sys.modules[mod_name]

        from nets.decoder import CNNLSTMDecoder
        from nets.ODE_solver import ECGParameterEstimator

        decoder = CNNLSTMDecoder().eval()
        estimator = ECGParameterEstimator().eval()

        while True:
            msg = _recv_msg(conn)
            cmd = msg.get("cmd")
            if cmd == "epoch":
                radar = msg["radar"]
                quiet = msg["quiet"]
                kernel = msg["kernel"]
                count = int(msg["count"])
                with torch.no_grad():
                    features = decoder(radar, quiet, kernel, count)
                    beats = estimator(features)

                # Strict interface validation inside leaf
                if type(beats) is not np.ndarray:
                    raise TypeError(f"Expected plain np.ndarray, got {type(beats).__name__}")
                if beats.dtype != np.float64:
                    raise TypeError(f"Expected dtype float64, got {beats.dtype}")
                if beats.shape != (count, 3):
                    raise ValueError(f"Expected shape ({count}, 3), got {beats.shape}")
                if not np.isfinite(beats).all():
                    raise ValueError("Output contains non-finite values")

                _send_msg(conn, {"ok": True, "beats": beats.copy()})

            elif cmd == "finish":
                rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                _send_msg(conn, {"ok": True, "rss_kib": rss_kib})
                break
            else:
                raise ValueError(f"Unknown leaf command: {cmd}")
    except BaseException as exc:
        tb = traceback.format_exc(limit=8)
        try:
            rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            _send_msg(
                conn,
                {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": tb,
                    "rss_kib": rss_kib,
                },
            )
        except Exception:
            pass
    finally:
        if devnull_fd >= 0:
            try:
                os.close(devnull_fd)
            except OSError:
                pass
        try:
            conn.close()
        except OSError:
            pass
        shutil.rmtree(leaf_cwd, ignore_errors=True)
        os._exit(0)


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(2)
    sock_path = sys.argv[1]
    stage_dir = sys.argv[2]

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(4)

    try:
        while True:
            conn, _ = srv.accept()
            try:
                msg = _recv_msg(conn)
            except EOFError:
                conn.close()
                continue

            cmd = msg.get("cmd")
            if cmd == "shutdown":
                _send_msg(conn, {"ok": True})
                conn.close()
                break
            elif cmd == "start_session":
                timeout_sec = float(msg.get("timeout_sec", 45.0))
                pid = os.fork()
                if pid == 0:
                    srv.close()
                    _run_leaf_session(conn, stage_dir)
                else:
                    # Parent closes connection (leaf owns it), waits with timeout
                    conn.close()
                    deadline = time.monotonic() + timeout_sec + 5.0
                    while True:
                        wpid, _ = os.waitpid(pid, os.WNOHANG)
                        if wpid == pid:
                            break
                        if time.monotonic() > deadline:
                            try:
                                os.kill(pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            try:
                                os.waitpid(pid, 0)
                            except ChildProcessError:
                                pass
                            break
                        time.sleep(0.005)
            else:
                conn.close()
    finally:
        srv.close()
        try:
            os.unlink(sock_path)
        except OSError:
            pass


if __name__ == "__main__":
    main()
