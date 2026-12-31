"""Isolated controller worker process communicating over binary stdio pipes."""
import os
import resource
import struct
import sys
import traceback

import numpy as np


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("Unexpected EOF on worker stdin")
        buf.extend(chunk)
    return bytes(buf)


def _send_err(out, msg: str) -> None:
    data = msg.encode("utf-8", errors="replace")
    out.write(b"X" + struct.pack("<I", len(data)) + data)
    out.flush()


def _send_ok(out, payload: bytes = b"") -> None:
    out.write(b"O" + payload)
    out.flush()


def _arrays_unchanged(orig: dict, cur: dict) -> bool:
    if set(orig.keys()) != set(cur.keys()):
        return False
    for k, v0 in orig.items():
        v1 = cur[k]
        if isinstance(v0, np.ndarray):
            if not isinstance(v1, np.ndarray) or v0.shape != v1.shape or v0.dtype != v1.dtype:
                return False
            if not np.array_equal(v0, v1, equal_nan=True):
                return False
        else:
            if v0 != v1:
                return False
    return True


def _validate_vec(val, expected_len: int, label: str) -> np.ndarray:
    arr = np.asarray(val)
    if arr.dtype.kind not in ("f", "i", "u"):
        raise ValueError(f"{label} must be real numeric, got dtype {arr.dtype}")
    arr = np.asarray(arr, dtype=np.float64)
    if arr.shape != (expected_len,):
        raise ValueError(f"{label} must have shape ({expected_len},), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains non-finite values: {arr}")
    return arr


def main() -> int:
    # Detach IPC pipes from stdout so stray candidate prints cannot corrupt framing
    ipc_in = os.fdopen(os.dup(0), "rb", buffering=0)
    ipc_out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    try:
        import exo_policy
        Controller = exo_policy.Controller
        ExoPolicy = exo_policy.ExoPolicy
        if not (isinstance(Controller, type) and issubclass(Controller, ExoPolicy)):
            raise TypeError("Controller must be a subclass of ExoPolicy")
    except Exception:
        _send_err(ipc_out, traceback.format_exc())
        return 1

    # Ready signal
    _send_ok(ipc_out)

    ctl = None
    last_frame_vals = None

    while True:
        hdr = ipc_in.read(1)
        if not hdr:
            break
        op = hdr[0:1]

        try:
            if op == b"Q":
                _send_ok(ipc_out)
                break

            elif op == b"R":
                rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                _send_ok(ipc_out, struct.pack("<q", rss_kib))

            elif op == b"A":
                (n_steps,) = struct.unpack("<I", _read_exact(ipc_in, 4))
                raw = _read_exact(ipc_in, n_steps * 4 * 8)
                seq = np.frombuffer(raw, dtype="<f8").reshape(n_steps, 4)
                actor = ExoPolicy()
                outs = np.empty((n_steps, 2), dtype="<f8")
                for i in range(n_steps):
                    qR, qL, wR, wL = seq[i]
                    outs[i] = np.asarray(actor.step(float(qR), float(qL), float(wR), float(wL)), dtype=np.float64)
                _send_ok(ipc_out, outs.tobytes())

            elif op == b"N":
                ctl = Controller()
                if not isinstance(ctl, ExoPolicy):
                    raise TypeError("Controller() instance is not an ExoPolicy")
                last_frame_vals = None
                _send_ok(ipc_out)

            elif op == b"E":
                if ctl is None:
                    raise RuntimeError("ESTIMATE called before NEW_TRIAL")
                meta = _read_exact(ipc_in, 13 + 8 + 16 * 8)
                k, limit, d, has_optic, g = struct.unpack_from("<iiiBd", meta, 0)
                vals = np.frombuffer(meta, dtype="<f8", count=16, offset=21)
                enc = vals[0:4].copy()
                imu = vals[4:8].copy()
                emg = vals[8:10].copy()
                u = vals[10:12].copy()
                optic = vals[12:16].copy() if has_optic else None

                frame = {
                    "k": int(k),
                    "enc": enc.copy(),
                    "imu": imu.copy(),
                    "emg": emg.copy(),
                    "optic": None if optic is None else optic.copy(),
                    "u": u.copy(),
                    "limit": int(limit),
                    "d": int(d),
                    "g": float(g),
                }
                orig = {
                    "k": int(k),
                    "enc": enc,
                    "imu": imu,
                    "emg": emg,
                    "optic": optic,
                    "u": u,
                    "limit": int(limit),
                    "d": int(d),
                    "g": float(g),
                }
                last_frame_vals = orig

                out = ctl.estimate(frame)
                if not _arrays_unchanged(orig, frame):
                    raise ValueError(f"estimate mutated frame input at tick {k}")
                vec = _validate_vec(out, 4, f"estimate output at tick {k}")
                _send_ok(ipc_out, vec.astype("<f8").tobytes())

            elif op == b"D":
                if ctl is None or last_frame_vals is None:
                    raise RuntimeError("DRIVE called before ESTIMATE")
                raw = _read_exact(ipc_in, 6 * 8)
                vals = np.frombuffer(raw, dtype="<f8", count=6)
                state_orig = vals[0:4].copy()
                nom_orig = vals[4:6].copy()

                frame = {
                    "k": last_frame_vals["k"],
                    "enc": last_frame_vals["enc"].copy(),
                    "imu": last_frame_vals["imu"].copy(),
                    "emg": last_frame_vals["emg"].copy(),
                    "optic": None if last_frame_vals["optic"] is None else last_frame_vals["optic"].copy(),
                    "u": last_frame_vals["u"].copy(),
                    "limit": last_frame_vals["limit"],
                    "d": last_frame_vals["d"],
                    "g": last_frame_vals["g"],
                }
                state_arg = state_orig.copy()
                nom_arg = nom_orig.copy()

                out = ctl.drive(frame, state_arg, nom_arg)
                if not _arrays_unchanged(last_frame_vals, frame):
                    raise ValueError(f"drive mutated frame input at tick {last_frame_vals['k']}")
                if not np.array_equal(state_orig, state_arg, equal_nan=True):
                    raise ValueError(f"drive mutated state input at tick {last_frame_vals['k']}")
                if not np.array_equal(nom_orig, nom_arg, equal_nan=True):
                    raise ValueError(f"drive mutated nominal input at tick {last_frame_vals['k']}")
                vec = _validate_vec(out, 2, f"drive output at tick {last_frame_vals['k']}")
                _send_ok(ipc_out, vec.astype("<f8").tobytes())

            else:
                _send_err(ipc_out, f"Unknown opcode: {op!r}")
                break

        except Exception:
            _send_err(ipc_out, traceback.format_exc())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
