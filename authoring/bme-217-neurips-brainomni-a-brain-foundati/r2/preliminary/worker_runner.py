"""Isolated non-root worker process for executing candidate run.run(p)."""
from __future__ import annotations

import io
import os
import pickle
import resource
import struct
import sys
import time
import traceback


def _read_exact(fd: int, n: int) -> bytes:
    chunks = []
    got = 0
    while got < n:
        chunk = os.read(fd, n - got)
        if not chunk:
            raise EOFError("IPC pipe closed")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def _recv_obj(fd: int):
    header = _read_exact(fd, 8)
    (length,) = struct.unpack("!Q", header)
    payload = _read_exact(fd, length)
    return pickle.loads(payload)


def _send_obj(fd: int, obj) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    header = struct.pack("!Q", len(payload))
    view = memoryview(header + payload)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        sent += n


def _peak_rss_kib() -> int:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except Exception:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main() -> None:
    staged_dir = sys.argv[1]
    empty_cwd = sys.argv[2]
    req_fd = int(sys.argv[3])
    resp_fd = int(sys.argv[4])

    # Drop root privileges before importing candidate code
    if os.geteuid() == 0:
        os.setgid(65534)
        os.setuid(65534)
    os.chdir(empty_cwd)
    os.environ["HOME"] = "/nonexistent"
    os.environ["TMPDIR"] = "/nonexistent"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["TORCH_NUM_THREADS"] = "2"

    # Pre-import standard libraries cleanly BEFORE enabling audit hook
    sys.path.insert(0, staged_dir)
    import numpy as np  # noqa: F401
    import scipy  # noqa: F401
    import scipy.fft  # noqa: F401
    import scipy.linalg  # noqa: F401
    import scipy.optimize  # noqa: F401
    import scipy.signal  # noqa: F401
    import scipy.sparse  # noqa: F401
    import scipy.sparse.linalg  # noqa: F401
    import torch  # noqa: F401
    import einops  # noqa: F401
    import device  # noqa: F401
    import spatial  # noqa: F401
    import codec  # noqa: F401
    import run  # noqa: F401

    audit_active = False
    audit_violations: list[str] = []
    forbidden_read_prefixes = ("/tests", "/workspace", "/logs", "/root", "/data")

    def _audit_hook(event: str, args) -> None:
        if not audit_active:
            return
        if event in (
            "subprocess.Popen",
            "os.system",
            "os.posix_spawn",
            "os.fork",
            "os.forkpty",
            "os.exec",
        ):
            audit_violations.append(f"forbidden_subprocess:{event}")
            raise PermissionError(f"Forbidden subprocess event: {event}")
        if event in (
            "socket.connect",
            "socket.bind",
            "socket.sendto",
            "socket.sendmsg",
            "urllib.Request",
        ):
            audit_violations.append(f"forbidden_network:{event}")
            raise PermissionError(f"Forbidden network event: {event}")
        if event in (
            "os.mkdir",
            "os.remove",
            "os.rmdir",
            "os.rename",
            "os.symlink",
            "os.link",
            "os.chmod",
            "os.truncate",
        ):
            audit_violations.append(f"forbidden_fs:{event}")
            raise PermissionError(f"Forbidden filesystem mutation: {event}")
        if event == "open":
            path_arg = args[0] if len(args) > 0 else None
            mode_arg = args[1] if len(args) > 1 else ""
            flags_arg = args[2] if len(args) > 2 else 0
            path_str = os.fspath(path_arg) if isinstance(path_arg, (str, bytes, os.PathLike)) else ""
            if isinstance(path_str, bytes):
                path_str = path_str.decode("utf-8", errors="replace")
            mode_str = str(mode_arg or "")
            is_write = any(ch in mode_str for ch in ("w", "a", "x", "+"))
            if isinstance(flags_arg, int) and (
                flags_arg & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            ):
                is_write = True
            if is_write:
                audit_violations.append(f"forbidden_write:{path_str}:{mode_str}")
                raise PermissionError(f"Forbidden file write: {path_str}")
            if path_str:
                try:
                    real_p = os.path.realpath(path_str)
                except Exception:
                    real_p = path_str
                for pref in forbidden_read_prefixes:
                    if real_p == pref or real_p.startswith(pref + "/"):
                        audit_violations.append(f"forbidden_read:{real_p}")
                        raise PermissionError(f"Forbidden file read: {real_p}")

    sys.addaudithook(_audit_hook)

    # Signal worker ready
    _send_obj(resp_fd, {"status": "ready", "rss_kib": _peak_rss_kib()})

    while True:
        try:
            msg = _recv_obj(req_fd)
        except EOFError:
            break
        if msg is None or msg.get("cmd") == "exit":
            break

        p_in = msg["p"]
        # Snapshot every input array before call to detect mutation
        orig_keys = set(p_in.keys())
        snapshots = {k: np.array(v, copy=True) for k, v in p_in.items()}
        L_expected = device.field(snapshots["query"], snapshots["gain"])

        audit_violations.clear()
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        old_stdout, old_stderr = sys.stdout, sys.stderr

        # Also capture raw OS fds 1 and 2 via pipes to detect C/os.write printing
        saved_fd1 = os.dup(1)
        saved_fd2 = os.dup(2)
        r1, w1 = os.pipe()
        r2, w2 = os.pipe()
        os.dup2(w1, 1)
        os.dup2(w2, 2)
        os.close(w1)
        os.close(w2)
        os.set_blocking(r1, False)
        os.set_blocking(r2, False)

        t0 = time.perf_counter()
        err_tb = None
        z_out = None
        w_out = None
        try:
            sys.stdout = out_buf
            sys.stderr = err_buf
            audit_active = True
            z_out, w_out = run.run(p_in)
        except BaseException:
            err_tb = traceback.format_exc()
        finally:
            audit_active = False
            elapsed = time.perf_counter() - t0
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            os.dup2(saved_fd1, 1)
            os.dup2(saved_fd2, 2)
            os.close(saved_fd1)
            os.close(saved_fd2)

            raw_out = b""
            raw_err = b""
            try:
                while True:
                    chunk = os.read(r1, 4096)
                    if not chunk:
                        break
                    raw_out += chunk
            except BlockingIOError:
                pass
            try:
                while True:
                    chunk = os.read(r2, 4096)
                    if not chunk:
                        break
                    raw_err += chunk
            except BlockingIOError:
                pass
            os.close(r1)
            os.close(r2)

        printed_bytes = len(out_buf.getvalue()) + len(err_buf.getvalue()) + len(raw_out) + len(raw_err)

        # Check input mutation (run.run adds 'L' to p_in; everything else + L must match)
        mutated = []
        for k in orig_keys:
            if k not in p_in:
                mutated.append(f"deleted:{k}")
            else:
                v = p_in[k]
                ref = snapshots[k]
                if not isinstance(v, np.ndarray) or v.dtype != ref.dtype or v.shape != ref.shape:
                    mutated.append(f"meta:{k}")
                elif not np.array_equal(v, ref, equal_nan=True):
                    mutated.append(f"value:{k}")
        if "L" not in p_in:
            mutated.append("deleted:L")
        else:
            if not isinstance(p_in["L"], np.ndarray) or not np.array_equal(p_in["L"], L_expected):
                mutated.append("value:L")
        extra_keys = set(p_in.keys()) - orig_keys - {"L"}
        if extra_keys:
            mutated.append(f"added_keys:{sorted(extra_keys)}")

        _send_obj(
            resp_fd,
            {
                "status": "ok" if err_tb is None else "error",
                "error": err_tb,
                "z": z_out,
                "words": w_out,
                "elapsed": elapsed,
                "rss_kib": _peak_rss_kib(),
                "printed_bytes": printed_bytes,
                "audit_violations": list(audit_violations),
                "mutated": mutated,
            },
        )


if __name__ == "__main__":
    main()
