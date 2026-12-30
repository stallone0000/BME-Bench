"""Isolated persistent worker process for Stage 1 (acquisition) or Stage 2 (Encoder)."""
import os
import pickle
import resource
import struct
import sys
import traceback
import numpy as np


def _read_exact(fd, n):
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            raise EOFError("IPC pipe closed")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _recv_obj(fd):
    hdr = _read_exact(fd, 8)
    (length,) = struct.unpack(">Q", hdr)
    payload = _read_exact(fd, length)
    return pickle.loads(payload)


def _send_obj(fd, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack(">Q", len(payload))
    mv = memoryview(hdr + payload)
    sent = 0
    while sent < len(mv):
        sent += os.write(fd, mv[sent:])


def _read_vmhwm_kib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except Exception:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _make_readonly(obj):
    if isinstance(obj, np.ndarray):
        obj.setflags(write=False)
        return obj
    if isinstance(obj, dict):
        for v in obj.values():
            if isinstance(v, np.ndarray):
                v.setflags(write=False)
        return obj
    return obj


def _install_audit_hook(violations):
    forbidden_events = {
        "subprocess.Popen",
        "os.system",
        "os.fork",
        "os.posix_spawn",
        "os.exec",
        "socket.connect",
    }

    def hook(event, args):
        if event in forbidden_events:
            violations.append(f"forbidden_event:{event}")
        elif event == "open" and args:
            path = args[0]
            if isinstance(path, (str, bytes)):
                try:
                    p = os.path.realpath(os.fsdecode(path))
                except Exception:
                    p = str(path)
                if p == "/tests" or p.startswith("/tests/") or p == "/logs" or p.startswith("/logs/"):
                    violations.append(f"forbidden_open:{p}")
                # Check write flags to /workspace
                mode = args[1] if len(args) > 1 else ""
                if isinstance(mode, str) and any(c in mode for c in ("w", "a", "x", "+")):
                    if p.startswith("/workspace/"):
                        violations.append(f"forbidden_write:{p}")

    sys.addaudithook(hook)


def main():
    stage = sys.argv[1]
    in_fd = int(sys.argv[2])
    out_fd = int(sys.argv[3])

    # Ensure /workspace is on module path, NOT /tests
    sys.path = [p for p in sys.path if os.path.realpath(p or ".") != "/tests"]
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    violations = []
    # Include candidate initialization, keeping trusted framework setup outside the hook.
    import torch
    import linecache
    linecache.getlines(__file__)
    _install_audit_hook(violations)
    ru_ch_start = resource.getrusage(resource.RUSAGE_CHILDREN)
    try:
        if stage == "stage1":
            import acquisition
            if not callable(getattr(acquisition, "measure", None)):
                raise RuntimeError("acquisition.measure is missing or not callable")
            fn = acquisition.measure
            probe_result = None
        elif stage == "stage2":
            import torch
            import ecg_mesh_model
            Encoder = getattr(ecg_mesh_model, "Encoder", None)
            if Encoder is None or not issubclass(Encoder, torch.nn.Module):
                raise RuntimeError("ecg_mesh_model.Encoder is missing or not an nn.Module")
            model = Encoder()
            if not callable(getattr(model, "recover", None)):
                raise RuntimeError("Encoder.recover is missing or not callable")
            # Anti-bypass probe: run model.condition on deterministic tensor
            rng = np.random.default_rng(202601)
            probe_y = torch.as_tensor(rng.normal(0.0, 0.2, (2, 12, 600)), dtype=torch.float32)
            probe_pol = torch.tensor([1., 1., 1., -1., 1., 1., -1., -1., 1., 1., 1., 1.], dtype=torch.float32)
            with torch.no_grad():
                lag_p, phase_p = model.condition(probe_y, probe_pol)
            probe_result = (
                lag_p.detach().cpu().numpy().astype(np.float64),
                phase_p.detach().cpu().numpy().astype(np.float64),
            )
            fn = model.recover
        else:
            raise ValueError(f"Unknown stage {stage}")

        _send_obj(out_fd, {"status": "ready", "probe": probe_result})
    except Exception:
        _send_obj(out_fd, {"status": "init_error", "traceback": traceback.format_exc()})
        return 1

    while True:
        try:
            msg = _recv_obj(in_fd)
        except EOFError:
            break
        cmd = msg.get("cmd")
        if cmd == "shutdown":
            ru_ch = resource.getrusage(resource.RUSAGE_CHILDREN)
            child_cpu_delta = (
                (ru_ch.ru_utime - ru_ch_start.ru_utime)
                + (ru_ch.ru_stime - ru_ch_start.ru_stime)
            )
            _send_obj(out_fd, {
                "status": "bye",
                "vmhwm_kib": _read_vmhwm_kib(),
                "violations": list(violations),
                "children_cpu_delta": float(child_cpu_delta),
            })
            break
        elif cmd == "call":
            try:
                if stage == "stage1":
                    trace = _make_readonly(msg["trace"])
                    cal = _make_readonly(msg["cal"])
                    res = fn(trace, cal)
                    if not isinstance(res, (tuple, list)) or len(res) != 2:
                        raise ValueError(f"measure must return 2-tuple, got {type(res).__name__}")
                    loc, unc = res
                    B = trace.shape[0]
                    for name, arr in (("location", loc), ("uncertainty", unc)):
                        if not isinstance(arr, np.ndarray):
                            raise TypeError(f"{name} must be numpy.ndarray, got {type(arr).__name__}")
                        if not np.issubdtype(arr.dtype, np.floating):
                            raise TypeError(f"{name} must be real floating dtype, got {arr.dtype}")
                        if arr.shape != (B, 12, 4):
                            raise ValueError(f"{name} shape {arr.shape} != {(B, 12, 4)}")
                    loc64 = np.array(loc, dtype=np.float64, copy=True)
                    unc64 = np.array(unc, dtype=np.float64, copy=True)
                    if not (np.all(np.isfinite(loc64)) and np.all(np.isfinite(unc64))):
                        raise ValueError("measure returned non-finite values")
                    if not np.all(unc64 > 0.0):
                        raise ValueError("uncertainty must be strictly positive")
                    _send_obj(out_fd, {"status": "ok", "loc": loc64, "unc": unc64})
                else:
                    loc = _make_readonly(msg["loc"])
                    unc = _make_readonly(msg["unc"])
                    study = _make_readonly(msg["study"])
                    x = fn(loc, unc, study)
                    B = loc.shape[0]
                    if not isinstance(x, np.ndarray):
                        raise TypeError(f"recover must return numpy.ndarray, got {type(x).__name__}")
                    if not np.issubdtype(x.dtype, np.floating):
                        raise TypeError(f"recover must return real floating dtype, got {x.dtype}")
                    if x.shape != (B, 5, 5):
                        raise ValueError(f"recover shape {x.shape} != {(B, 5, 5)}")
                    x64 = np.array(x, dtype=np.float64, copy=True)
                    if not np.all(np.isfinite(x64)):
                        raise ValueError("recover returned non-finite values")
                    _send_obj(out_fd, {"status": "ok", "x": x64})
            except Exception:
                _send_obj(out_fd, {"status": "error", "traceback": traceback.format_exc()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
