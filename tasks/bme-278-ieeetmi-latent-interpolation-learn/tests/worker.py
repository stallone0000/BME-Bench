"""Isolated candidate worker exchanging plain tensor bytes over dedicated pipes."""
import os
import sys
import struct
import resource
import traceback
import numpy as np
import torch


def _read_exact(stream, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("unexpected EOF from grader")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(rx):
    hdr = _read_exact(rx, 8)
    cmd_len, payload_len = struct.unpack("<II", hdr)
    cmd = _read_exact(rx, cmd_len).decode("ascii")
    payload = _read_exact(rx, payload_len) if payload_len else b""
    return cmd, payload


def _send_msg(tx, status, payload=b""):
    st = status.encode("ascii")
    tx.write(struct.pack("<II", len(st), len(payload)))
    tx.write(st)
    if payload:
        tx.write(payload)
    tx.flush()


def _validate_tensor(x, shape, low, high, label):
    if type(x) is not torch.Tensor:
        raise ValueError(f"{label}: expected torch.Tensor, got {type(x).__name__}")
    if x.dtype != torch.float32:
        raise ValueError(f"{label}: expected float32, got {x.dtype}")
    if x.device.type != "cpu":
        raise ValueError(f"{label}: expected cpu, got {x.device}")
    if tuple(x.shape) != shape:
        raise ValueError(f"{label}: expected shape {shape}, got {tuple(x.shape)}")
    if not torch.isfinite(x).all():
        raise ValueError(f"{label}: non-finite values")
    mn = float(x.min().item())
    mx = float(x.max().item())
    if mn < low or mx > high:
        raise ValueError(f"{label}: values [{mn}, {mx}] outside [{low}, {high}]")


def main():
    rx_fd = int(os.environ.pop("GRADER_RX_FD"))
    tx_fd = int(os.environ.pop("GRADER_TX_FD"))
    worker_seed = int(os.environ.pop("WORKER_SEED", "101"))
    rx = os.fdopen(rx_fd, "rb", buffering=0)
    tx = os.fdopen(tx_fd, "wb", buffering=0)

    # Redirect stdout to stderr so accidental candidate prints do not break anything
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(worker_seed)
    np.random.seed(worker_seed)

    sys.path.insert(0, "/workspace")
    os.chdir("/workspace")

    try:
        from models import Volume
        from general import CineInterpolator
    except Exception as exc:
        _send_msg(tx, "ERR", f"import failed: {exc}\n{traceback.format_exc()}".encode("utf-8"))
        return

    _send_msg(tx, "READY")

    interp = None

    while True:
        try:
            cmd, payload = _recv_msg(rx)
        except EOFError:
            break

        try:
            if cmd == "QUIT":
                rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                _send_msg(tx, "OK", struct.pack("<Q", int(rss_kb)))
                break

            elif cmd == "RECOVER":
                # payload: float64 sigma + complex64 k (2,5,8,64,64) + int64 shot (2,5,64)
                off = 0
                (sigma,) = struct.unpack_from("<d", payload, off)
                off += 8
                k_nbytes = 2 * 5 * 8 * 64 * 64 * 8
                k = np.frombuffer(payload, dtype=np.complex64, count=2 * 5 * 8 * 64 * 64, offset=off).reshape(2, 5, 8, 64, 64).copy()
                off += k_nbytes
                shot = np.frombuffer(payload, dtype=np.int64, count=2 * 5 * 64, offset=off).reshape(2, 5, 64).copy()
                k.flags.writeable = False
                shot.flags.writeable = False
                k_snap = k.tobytes()
                shot_snap = shot.tobytes()

                # Drop any previous interpolator state
                interp = None
                model = Volume().eval()
                with torch.no_grad():
                    anchors = model.recover(k, shot, float(sigma))
                _validate_tensor(anchors, (5, 8, 64, 64), 0.0, 1.0, "anchors")
                if k.tobytes() != k_snap or shot.tobytes() != shot_snap:
                    raise ValueError("input arrays mutated")
                out_bytes = np.ascontiguousarray(anchors.detach().numpy(), dtype=np.float32).tobytes()
                del model, anchors
                _send_msg(tx, "OK", out_bytes)

            elif cmd == "INIT_INTERP":
                interp = CineInterpolator()
                _send_msg(tx, "OK")

            elif cmd == "INTERP":
                # payload: int32 level + int32 N + float32 xt_1 (8,1,N,64,64) + float32 xt_2 (8,1,N,64,64)
                if interp is None:
                    raise RuntimeError("INTERP called before INIT_INTERP")
                level, n_int = struct.unpack_from("<ii", payload, 0)
                off = 8
                count = 8 * 1 * n_int * 64 * 64
                x1_np = np.frombuffer(payload, dtype=np.float32, count=count, offset=off).reshape(8, 1, n_int, 64, 64).copy()
                off += count * 4
                x2_np = np.frombuffer(payload, dtype=np.float32, count=count, offset=off).reshape(8, 1, n_int, 64, 64).copy()
                # Provide genuinely non-contiguous strided views (matching models.py sa[:,:,:-1]/sa[:,:,1:])
                buf = np.empty((8, 1, 2 * n_int, 64, 64), dtype=np.float32)
                buf[:, :, 0::2] = x1_np
                buf[:, :, 1::2] = x2_np
                x1_snap = x1_np.tobytes()
                x2_snap = x2_np.tobytes()
                tbuf = torch.from_numpy(buf)
                xt_1 = tbuf[:, :, 0::2]
                xt_2 = tbuf[:, :, 1::2]
                with torch.no_grad():
                    res = interp(xt_1, xt_2, int(level))
                if not isinstance(res, tuple) or len(res) != 2:
                    raise ValueError("CineInterpolator.forward must return a 2-tuple (pair, xt)")
                if (np.ascontiguousarray(xt_1.numpy()).tobytes() != x1_snap or
                        np.ascontiguousarray(xt_2.numpy()).tobytes() != x2_snap):
                    raise ValueError(f"level{level}: input conditioning tensors mutated in place")
                pair, xt = res
                _validate_tensor(pair, (8 * n_int, 2, 64, 64), 0.0, 1.0, f"level{level}.pair")
                _validate_tensor(xt, (8 * n_int, 3, 32, 32), -10.0, 10.0, f"level{level}.xt")
                p_bytes = np.ascontiguousarray(pair.detach().numpy(), dtype=np.float32).tobytes()
                z_bytes = np.ascontiguousarray(xt.detach().numpy(), dtype=np.float32).tobytes()
                _send_msg(tx, "OK", p_bytes + z_bytes)

            elif cmd == "RSS":
                rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                _send_msg(tx, "OK", struct.pack("<Q", int(rss_kb)))

            else:
                _send_msg(tx, "ERR", f"unknown command {cmd}".encode("utf-8"))
        except Exception as exc:
            _send_msg(tx, "ERR", f"{exc}\n{traceback.format_exc()}".encode("utf-8"))


if __name__ == "__main__":
    main()
