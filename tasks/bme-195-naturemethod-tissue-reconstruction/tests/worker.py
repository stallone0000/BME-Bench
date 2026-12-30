"""Isolated single-CPU candidate worker executed under python3 -I."""
import argparse
import functools
import hashlib
import json
import os
import pathlib
import pickle
import resource
import struct
import sys
import threading
import traceback
from types import SimpleNamespace


def _recv_msg(fd: int):
    hdr = b""
    while len(hdr) < 8:
        chunk = os.read(fd, 8 - len(hdr))
        if not chunk:
            return None
        hdr += chunk
    (length,) = struct.unpack("!Q", hdr)
    buf = bytearray()
    while len(buf) < length:
        chunk = os.read(fd, min(65536, length - len(buf)))
        if not chunk:
            raise EOFError("Unexpected EOF on worker input pipe")
        buf.extend(chunk)
    return pickle.loads(bytes(buf))


def _send_msg(fd: int, obj) -> None:
    payload = json.dumps(obj, default=lambda a:a.tolist(), allow_nan=False).encode()
    hdr = struct.pack("!Q", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("Worker output pipe closed")
        sent += n


def _lock_dict(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        arr = v.copy()
        arr.setflags(write=False)
        out[k] = arr
    return out


def _digest_dict(d: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(d.keys()):
        arr = d[k]
        h.update(k.encode("ascii"))
        h.update(str(arr.shape).encode("ascii"))
        h.update(str(arr.dtype).encode("ascii"))
        h.update(arr.tobytes())
    return h.hexdigest()


def _check_no_children() -> bool:
    task_dir = pathlib.Path("/proc/self/task")
    if not task_dir.exists():
        return True
    for tid_dir in task_dir.iterdir():
        ch = tid_dir / "children"
        try:
            txt = ch.read_text().strip()
            if txt:
                return False
        except OSError:
            continue
    return True


def _get_peak_rss_mib() -> float:
    try:
        for line in pathlib.Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                kb = float(line.split()[1])
                return kb / 1024.0
    except OSError:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _fingerprint_obj(obj, np_mod, torch_mod, depth: int = 0) -> str:
    if depth > 3:
        return "D"
    if isinstance(obj, np_mod.ndarray):
        arr = np_mod.ascontiguousarray(obj)
        return f"np:{arr.shape}:{arr.dtype}:{hashlib.sha256(arr.tobytes()).hexdigest()[:16]}"
    if isinstance(obj, torch_mod.Tensor):
        t = obj.detach().cpu().contiguous()
        try:
            raw = t.numpy().tobytes()
            dg = hashlib.sha256(raw).hexdigest()[:16]
        except Exception:
            dg = repr(t.shape)
        return f"th:{tuple(t.shape)}:{t.dtype}:{dg}"
    if isinstance(obj, (int, float, bool, str)):
        return f"sc:{type(obj).__name__}:{repr(obj)[:32]}"
    if isinstance(obj, (tuple, list)):
        parts = [_fingerprint_obj(x, np_mod, torch_mod, depth + 1) for x in obj[:8]]
        return f"seq:{len(obj)}:[{','.join(parts)}]"
    if isinstance(obj, dict):
        parts = [
            f"{k}={_fingerprint_obj(obj[k], np_mod, torch_mod, depth + 1)}"
            for k in sorted(obj.keys(), key=str)[:12]
        ]
        return f"dict:{len(obj)}:{{{','.join(parts)}}}"
    if hasattr(obj, "__dict__") and obj.__dict__:
        parts = [
            f"{k}={_fingerprint_obj(obj.__dict__[k], np_mod, torch_mod, depth + 1)}"
            for k in sorted(obj.__dict__.keys(), key=str)[:12]
        ]
        return f"ns:{type(obj).__name__}:{{{','.join(parts)}}}"
    return f"obj:{type(obj).__name__}"


def _install_sa_instrumentation(sa_cls, np_mod, torch_mod):
    tracker = {
        "inits": 0,
        "calls": 0,
        "in_init": 0,
        "fingerprints": [],
        "instances": [],
    }

    orig_init = sa_cls.__init__

    @functools.wraps(orig_init)
    def wrapped_init(self, *args, **kwargs):
        tracker["inits"] += 1
        tracker["instances"].append(self)
        tracker["in_init"] += 1
        try:
            return orig_init(self, *args, **kwargs)
        finally:
            tracker["in_init"] -= 1

    sa_cls.__init__ = wrapped_init

    skip = {"__init__", "__new__", "__repr__", "__str__", "__getattr__", "__getattribute__", "__setattr__", "__delattr__", "__dir__", "__class__"}
    for attr_name, attr_val in list(sa_cls.__dict__.items()):
        if attr_name in skip:
            continue
        if callable(attr_val) and not isinstance(attr_val, (staticmethod, classmethod)):
            def _make_wrap(fn, name):
                @functools.wraps(fn)
                def _wrapped(self, *args, **kwargs):
                    res = fn(self, *args, **kwargs)
                    if tracker["in_init"] == 0:
                        tracker["calls"] += 1
                        if res is not None:
                            tracker["fingerprints"].append(f"{name}:{_fingerprint_obj(res, np_mod, torch_mod)}")
                    return res
                return _wrapped
            setattr(sa_cls, attr_name, _make_wrap(attr_val, attr_name))

    return tracker


def _validate_output(out, q: int, np_mod, torch_mod):
    if isinstance(out, torch_mod.Tensor):
        if out.device.type != "cpu":
            raise ValueError(f"Output tensor must be on CPU, got {out.device}")
        if out.requires_grad:
            raise ValueError("Output tensor must not track gradients (requires_grad=True)")
        if out.is_complex() or out.dtype == torch_mod.bool:
            raise ValueError(f"Output tensor must be real numeric, got {out.dtype}")
        arr = out.detach().numpy()
    else:
        arr = np_mod.asarray(out)
        if arr.dtype.kind not in "iuf":
            raise ValueError(f"Output array must be real numeric, got {arr.dtype}")
    arr64 = np_mod.asarray(arr, dtype=np_mod.float64)
    if arr64.shape != (q, 2):
        raise ValueError(f"Output shape must be ({q}, 2), got {arr64.shape}")
    if not np_mod.isfinite(arr64).all():
        raise ValueError("Output contains non-finite values (NaN or Inf)")
    if float(np_mod.abs(arr64).max()) > 1.0:
        raise ValueError(f"Output exceeds [-1, 1] bounds: max abs = {float(np_mod.abs(arr64).max())}")
    return arr64.copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkg-dir", required=True)
    parser.add_argument("--in-fd", type=int, required=True)
    parser.add_argument("--out-fd", type=int, required=True)
    args = parser.parse_args()

    # Prepend isolated package directory containing ONLY the five models/ files
    sys.path.insert(0, args.pkg_dir)

    # Redirect stdout so accidental candidate prints cannot interfere with anything
    os.dup2(2, 1)

    try:
        import numpy as np
        import torch
        torch.set_num_threads(1)

        import models.self_attention as sa_mod
        if not hasattr(sa_mod, "SelfAttention") or not isinstance(sa_mod.SelfAttention, type):
            raise RuntimeError("models.self_attention.SelfAttention class not found")

        sa_tracker = _install_sa_instrumentation(sa_mod.SelfAttention, np, torch)

        import models.model as model_mod
        if not hasattr(model_mod, "Model") or not isinstance(model_mod.Model, type):
            raise RuntimeError("models.model.Model class not found")

        from models.engine import Section, inputs

        # Guard against candidate accessing hidden grader files, spawning processes, or network sockets
        audit_active = [False]

        def _audit_hook(event, event_args):
            if not audit_active[0]:
                return
            if event in ("subprocess.Popen", "os.system", "os.posix_spawn", "os.fork", "os.forkpty", "socket.connect"):
                raise PermissionError(f"Disallowed runtime operation: {event}")
            if event == "open" and event_args:
                target = event_args[0]
                if isinstance(target, (str, bytes, os.PathLike)):
                    try:
                        resolved = os.path.realpath(os.fsdecode(target))
                    except Exception:
                        resolved = ""
                    if resolved == "/tests" or resolved.startswith("/tests/"):
                        raise PermissionError("Access to verifier directory is forbidden")

        sys.addaudithook(_audit_hook)
    except Exception as exc:
        _send_msg(
            args.out_fd,
            {
                "cmd": "init_error",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            },
        )
        return

    _send_msg(args.out_fd, {"cmd": "ready", "rss_mib": _get_peak_rss_mib()})

    while True:
        msg = _recv_msg(args.in_fd)
        if msg is None or msg.get("cmd") == "shutdown":
            _send_msg(args.out_fd, {"cmd": "bye", "rss_mib": _get_peak_rss_mib()})
            break

        if msg.get("cmd") != "run_section":
            _send_msg(args.out_fd, {"cmd": "error", "error": f"Unknown command: {msg.get('cmd')}"})
            break

        try:
            raw_section = msg["section"]
            section = _lock_dict(raw_section)
            sec_digest_before = _digest_dict(section)
            q = len(section["x"]) - len(section["anchor"])

            sa_tracker["inits"] = 0
            sa_tracker["calls"] = 0
            sa_tracker["in_init"] = 0
            sa_tracker["fingerprints"] = []
            sa_tracker["instances"] = []

            audit_active[0] = True
            try:
                model_inst = model_mod.Model(section)

                # State held during the 8-step closed loop
                captures_locked = []
                capture_digests = []
                max_py_threads = threading.active_count()

                def predict(t: int, state: np.ndarray):
                    nonlocal max_py_threads
                    max_py_threads = max(max_py_threads, threading.active_count())
                    # Validate input digests before each step
                    if _digest_dict(section) != sec_digest_before:
                        raise RuntimeError("Candidate mutated read-only section arrays")
                    for ci, (cap, dg) in enumerate(zip(captures_locked, capture_digests)):
                        if _digest_dict(cap) != dg:
                            raise RuntimeError(f"Candidate mutated read-only capture {ci}")

                    frame = inputs(section, t, state, list(captures_locked))
                    raw_out = model_inst(frame)
                    out = _validate_output(raw_out, q, np, torch)
                    max_py_threads = max(max_py_threads, threading.active_count())

                    if t == 8:
                        # Commit P_8 and wait for grader to draw broad capture
                        _send_msg(args.out_fd, {"cmd": "commit_p8", "P8": out})
                        reply = _recv_msg(args.in_fd)
                        if reply is None or reply.get("cmd") != "broad_capture":
                            raise RuntimeError("Expected broad_capture from grader")
                        broad_locked = _lock_dict(reply["capture"])
                        captures_locked.append(broad_locked)
                        capture_digests.append(_digest_dict(broad_locked))
                    elif t == 5:
                        # Commit P_5 and wait for grader to draw narrow capture
                        _send_msg(args.out_fd, {"cmd": "commit_p5", "P5": out})
                        reply = _recv_msg(args.in_fd)
                        if reply is None or reply.get("cmd") != "narrow_capture":
                            raise RuntimeError("Expected narrow_capture from grader")
                        narrow_locked = _lock_dict(reply["capture"])
                        captures_locked.append(narrow_locked)
                        capture_digests.append(_digest_dict(narrow_locked))

                    elif t == 2:
                        _send_msg(args.out_fd, {"cmd": "commit_p2", "P2": out})
                        reply = _recv_msg(args.in_fd)
                        if reply is None or reply.get("cmd") != "recovery_capture":
                            raise RuntimeError("Expected recovery_capture from grader")
                        recovery = _lock_dict(reply["capture"])
                        captures_locked.append(recovery)
                        capture_digests.append(_digest_dict(recovery))
                    return out

                trace, final_F = Section(section, predict).run()
            finally:
                audit_active[0] = False
            final_F = _validate_output(final_F, q, np, torch)

            if _digest_dict(section) != sec_digest_before:
                raise RuntimeError("Candidate mutated read-only section arrays")
            for ci, (cap, dg) in enumerate(zip(captures_locked, capture_digests)):
                if _digest_dict(cap) != dg:
                    raise RuntimeError(f"Candidate mutated read-only capture {ci}")

            torch_threads = int(torch.get_num_threads())
            no_children = _check_no_children()

            # Summarize SelfAttention usage cleanly (signature-agnostic)
            sa_attr_fp = ""
            if not sa_tracker["fingerprints"] and sa_tracker["instances"]:
                inst = sa_tracker["instances"][-1]
                extra = {
                    k: v for k, v in inst.__dict__.items()
                    if k != "data" and not k.startswith("_")
                }
                sa_attr_fp = _fingerprint_obj(extra, np, torch)

            sa_fp = hashlib.sha256(("|".join(sa_tracker["fingerprints"]) or sa_attr_fp).encode()).hexdigest()

            _send_msg(
                args.out_fd,
                {
                    "cmd": "section_done",
                    "trace": [arr.copy() for arr in trace],
                    "F": final_F.copy(),
                    "sa_inits": int(sa_tracker["inits"]),
                    "sa_calls": int(sa_tracker["calls"]),
                    "sa_fp": sa_fp,
                    "torch_threads": torch_threads,
                    "py_threads": int(max_py_threads),
                    "no_children": no_children,
                    "rss_mib": _get_peak_rss_mib(),
                },
            )
        except Exception as exc:
            _send_msg(
                args.out_fd,
                {
                    "cmd": "section_error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "rss_mib": _get_peak_rss_mib(),
                },
            )
            break


if __name__ == "__main__":
    main()
