"""Isolated streaming receiver child process.
Communicates over dedicated binary pipe FDs while capturing stdout to enforce silence."""
import io
import os
import pickle
import struct
import sys
import traceback
import numpy as np


def _read_exact(fd, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError("pipe closed")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(fd):
    hdr = _read_exact(fd, 8)
    (length,) = struct.unpack("!Q", hdr)
    return pickle.loads(_read_exact(fd, length))


def _send_msg(fd, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!Q", len(data))
    view = memoryview(hdr + data)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("pipe write failed")
        sent += n


def main():
    cmd_fd = int(sys.argv[1])
    res_fd = int(sys.argv[2])
    workspace = sys.argv[3]

    os.chdir(workspace)
    if workspace not in sys.path:
        sys.path.insert(0, workspace)

    # Capture stdout strictly so any print() from candidate code is detected
    real_stdout = sys.stdout
    cap_out = io.StringIO()
    sys.stdout = cap_out

    cls = None
    torch_mod = None
    instances = {}
    snapshots = {}

    def pop_stdout():
        val = cap_out.getvalue()
        if val:
            cap_out.seek(0)
            cap_out.truncate(0)
        return val

    while True:
        try:
            msg = _recv_msg(cmd_fd)
        except EOFError:
            break

        cmd = msg["cmd"]
        try:
            if cmd == "QUIT":
                _send_msg(res_fd, {"ok": True, "stdout": pop_stdout()})
                break

            elif cmd == "LOAD":
                import torch
                torch_mod = torch
                from model.norm_ms_quantizer import NormMSVectorQuantizer
                cls = NormMSVectorQuantizer
                inst = cls()
                is_nn = isinstance(inst, torch.nn.Module)
                del inst
                _send_msg(res_fd, {
                    "ok": True,
                    "is_nn_module": bool(is_nn),
                    "stdout": pop_stdout(),
                })

            elif cmd == "NEW":
                inst_id = msg["id"]
                instances[inst_id] = cls()
                _send_msg(res_fd, {"ok": True, "stdout": pop_stdout()})

            elif cmd == "DEL":
                inst_id = msg["id"]
                instances.pop(inst_id, None)
                snapshots.pop(inst_id, None)
                _send_msg(res_fd, {"ok": True, "stdout": pop_stdout()})

            elif cmd == "STEP":
                inst_id = msg["id"]
                frame = msg["frame"]
                save_snap = msg.get("save_snapshot", False)
                mutate_prev = msg.get("mutate_prev", False)

                if mutate_prev and inst_id in snapshots:
                    prev_P, prev_A, prev_frame = snapshots[inst_id]["live"]
                    # Mutate returned arrays in place
                    prev_P[:] = 999.0
                    prev_A[:] = -999.0
                    # Mutate previous input frame buffers in place
                    for k, val in prev_frame.items():
                        if isinstance(val, np.ndarray) and val.size > 0:
                            val[...] = 1e5 if k != "sigma" else 999.0
                        elif isinstance(val, list):
                            val.reverse()

                out = instances[inst_id](frame)
                if not isinstance(out, (tuple, list)) or len(out) != 2:
                    raise TypeError(f"Expected 2-tuple/list (P, A), got {type(out)}")
                P, A = out[0], out[1]
                if not isinstance(P, np.ndarray) or not isinstance(A, np.ndarray):
                    raise TypeError(f"Expected numpy ndarrays, got ({type(P)}, {type(A)})")
                if not P.flags.writeable or not A.flags.writeable:
                    raise ValueError(f"Outputs must be writable: P={P.flags.writeable}, A={A.flags.writeable}")

                snap_ok = True
                if inst_id in snapshots and not mutate_prev:
                    prev_P, prev_A, _ = snapshots[inst_id]["live"]
                    ref_P, ref_A = snapshots[inst_id]["ref"]
                    if not (np.array_equal(prev_P, ref_P) and np.array_equal(prev_A, ref_A)):
                        snap_ok = False

                if save_snap:
                    snapshots[inst_id] = {
                        "live": (P, A, frame),
                        "ref": (P.copy(), A.copy()),
                    }

                _send_msg(res_fd, {
                    "ok": True,
                    "P": P,
                    "A": A,
                    "snap_ok": snap_ok,
                    "stdout": pop_stdout(),
                })

            else:
                raise ValueError(f"Unknown cmd: {cmd}")

        except Exception:
            _send_msg(res_fd, {
                "ok": False,
                "error": traceback.format_exc(),
                "stdout": pop_stdout(),
            })

    sys.stdout = real_stdout


if __name__ == "__main__":
    main()
