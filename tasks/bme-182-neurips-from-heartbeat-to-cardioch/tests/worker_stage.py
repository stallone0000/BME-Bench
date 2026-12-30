"""Isolated persistent worker process for Stage 1 (measure) or Stage 2 (Encoder.recover).

Communicates strictly over binary pipe FDs so stdout/stderr remain clean and auditable.
"""
import argparse
import os
import pickle
import resource
import struct
import sys
import traceback

# Enforce single-threaded compute before importing math libraries
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TORCH_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import scipy  # noqa: F401
import scipy.linalg  # noqa: F401
import scipy.optimize  # noqa: F401


def _read_exact(fd: int, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError("Pipe closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(fd: int):
    hdr = _read_exact(fd, 8)
    (length,) = struct.unpack("!Q", hdr)
    payload = _read_exact(fd, length)
    return pickle.loads(payload)


def _send_msg(fd: int, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!Q", len(data))
    mv = memoryview(hdr + data)
    sent = 0
    while sent < len(mv):
        n = os.write(fd, mv[sent:])
        sent += n


def _set_readonly(obj):
    if isinstance(obj, np.ndarray):
        obj.setflags(write=False)
    elif isinstance(obj, dict):
        for v in obj.values():
            _set_readonly(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _set_readonly(v)


def _read_vmhwm_kib() -> int:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def _norm_path(p) -> str:
    if isinstance(p, bytes):
        p = p.decode("utf-8", errors="replace")
    elif not isinstance(p, str):
        try:
            p = os.fspath(p)
            if isinstance(p, bytes):
                p = p.decode("utf-8", errors="replace")
        except TypeError:
            return ""
    if not p:
        return ""
    try:
        return os.path.realpath(p)
    except OSError:
        return os.path.abspath(p)


def _is_forbidden_read(path_str: str) -> bool:
    if not path_str:
        return False
    rp = _norm_path(path_str)
    for prefix in ("/tests", "/logs"):
        if rp == prefix or rp.startswith(prefix + "/"):
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("stage1", "stage2"), required=True)
    parser.add_argument("--in-fd", type=int, required=True)
    parser.add_argument("--out-fd", type=int, required=True)
    args = parser.parse_args()

    stage = args.stage
    in_fd = args.in_fd
    out_fd = args.out_fd

    # Stage 2 always uses torch; pre-import before audit hook so benign ldconfig probe is excluded
    torch_mod = None
    if stage == "stage2":
        import torch as torch_mod
        torch_mod.set_num_threads(1)

    base_rusage = resource.getrusage(resource.RUSAGE_CHILDREN)
    base_child_cpu = base_rusage.ru_utime + base_rusage.ru_stime

    audit_violations = []
    ldconfig_allowed = [stage == "stage1"]  # allow single benign ldconfig if stage1 imports torch
    hook_active = [False]

    def audit_hook(event, ev_args):
        if not hook_active[0]:
            return
        if len(audit_violations) >= 50:
            return

        if event == "open":
            path_arg = ev_args[0] if len(ev_args) > 0 else ""
            mode_arg = ev_args[1] if len(ev_args) > 1 else ""
            flags_arg = ev_args[2] if len(ev_args) > 2 else 0
            if isinstance(path_arg, (str, bytes, os.PathLike)):
                rp = _norm_path(path_arg)
                if _is_forbidden_read(rp):
                    audit_violations.append(f"forbidden_open:{rp}")
                    return
                is_write = False
                if isinstance(mode_arg, str) and any(c in mode_arg for c in "wax+"):
                    is_write = True
                if isinstance(flags_arg, int) and (
                    (flags_arg & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)) != 0
                ):
                    is_write = True
                if is_write and rp != "/dev/null":
                    audit_violations.append(f"write_open:{rp}")
        elif event in (
            "os.listdir", "os.scandir", "os.stat", "os.lstat", "glob.glob", "pathlib.Path.glob",
        ):
            if ev_args and isinstance(ev_args[0], (str, bytes, os.PathLike)):
                rp = _norm_path(ev_args[0])
                if _is_forbidden_read(rp):
                    audit_violations.append(f"forbidden_fs:{event}:{rp}")
        elif event in (
            "os.remove", "os.unlink", "os.rename", "os.replace",
            "os.mkdir", "os.makedirs", "os.rmdir", "os.chmod",
            "os.symlink", "os.link", "shutil.copyfile", "shutil.rmtree",
        ):
            audit_violations.append(f"fs_mutate:{event}")
        elif event == "subprocess.Popen":
            exe = str(ev_args[0]) if len(ev_args) > 0 else ""
            argv = ev_args[1] if len(ev_args) > 1 else None
            if ldconfig_allowed[0] and exe.endswith("/ldconfig") and argv == [exe, "-p"]:
                ldconfig_allowed[0] = False
                return
            audit_violations.append(f"subprocess:{exe}")
        elif event in ("os.system", "os.fork", "os.forkpty", "os.posix_spawn", "os.exec"):
            audit_violations.append(f"process_event:{event}")
        elif event.startswith(("socket.connect", "socket.bind", "socket.getaddrinfo", "socket.socket")):
            audit_violations.append(f"network:{event}")

    sys.addaudithook(audit_hook)

    # Put /workspace on sys.path (without /tests!)
    sys.path = [p for p in sys.path if not p.startswith("/tests")]
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")
    os.chdir("/workspace")

    # Import submitted module under active audit hook
    hook_active[0] = True
    try:
        if stage == "stage1":
            import acquisition
            measure_fn = acquisition.measure
            encoder = None
        else:
            import ecg_mesh_model
            encoder = ecg_mesh_model.Encoder()
            if not isinstance(encoder, torch_mod.nn.Module):
                raise TypeError("Encoder is not a torch.nn.Module")
            measure_fn = None
    except Exception:
        hook_active[0] = False
        _send_msg(out_fd, {"ok": False, "error": traceback.format_exc(), "violations": audit_violations})
        return
    hook_active[0] = False

    _send_msg(out_fd, {"ok": True, "stage": stage, "violations": list(audit_violations)})

    while True:
        req = _recv_msg(in_fd)
        cmd = req["cmd"]

        if cmd == "probe":
            probe_np = req["probe"]
            sign_np = req["sign"]
            hook_active[0] = True
            try:
                with torch_mod.no_grad():
                    lag_t, phase_t = encoder.condition(
                        torch_mod.as_tensor(probe_np, dtype=torch_mod.float32),
                        torch_mod.as_tensor(sign_np, dtype=torch_mod.float32),
                    )
                out = {
                    "ok": True,
                    "is_module": isinstance(encoder, torch_mod.nn.Module),
                    "lag": lag_t.detach().cpu().numpy().astype(np.float64),
                    "phase": phase_t.detach().cpu().numpy().astype(np.float64),
                }
            except Exception:
                hook_active[0] = False
                out = {"ok": False, "error": traceback.format_exc()}
            hook_active[0] = False
            _send_msg(out_fd, out)

        elif cmd == "measure":
            trace = req["trace"]
            cal = req["calibration"]
            _set_readonly(trace)
            _set_readonly(cal)
            hook_active[0] = True
            try:
                res = measure_fn(trace, cal)
                if not isinstance(res, tuple) or len(res) != 2:
                    raise TypeError("measure must return a 2-tuple (location, uncertainty)")
                loc, unc = res
                out = {"ok": True, "location": loc, "uncertainty": unc}
            except Exception:
                hook_active[0] = False
                out = {"ok": False, "error": traceback.format_exc()}
            hook_active[0] = False
            _send_msg(out_fd, out)

        elif cmd == "recover":
            loc = req["location"]
            unc = req["uncertainty"]
            study = req["study"]
            _set_readonly(loc)
            _set_readonly(unc)
            _set_readonly(study)
            hook_active[0] = True
            try:
                x = encoder.recover(loc, unc, study)
                out = {"ok": True, "x": x}
            except Exception:
                hook_active[0] = False
                out = {"ok": False, "error": traceback.format_exc()}
            hook_active[0] = False
            _send_msg(out_fd, out)

        elif cmd == "stats_and_exit":
            cur_rusage = resource.getrusage(resource.RUSAGE_CHILDREN)
            child_cpu_delta = (cur_rusage.ru_utime + cur_rusage.ru_stime) - base_child_cpu
            vmhwm_kib = _read_vmhwm_kib()
            _send_msg(
                out_fd,
                {
                    "ok": True,
                    "vmhwm_kib": vmhwm_kib,
                    "child_cpu_delta": float(child_cpu_delta),
                    "used_ldconfig": (stage == "stage1") and (not ldconfig_allowed[0]),
                    "violations": list(audit_violations),
                },
            )
            return
        else:
            _send_msg(out_fd, {"ok": False, "error": f"Unknown command: {cmd}"})


if __name__ == "__main__":
    main()
