"""Isolated candidate worker communicating over dedicated binary-framed OS pipes."""
import argparse
import hashlib
import json
import os
import resource
import struct
import sys
import traceback
import numpy as np
import torch


def read_exact(fd: int, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = os.read(fd, remaining)
        if not chunk:
            raise EOFError("Unexpected EOF on worker pipe")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    total = 0
    while total < len(view):
        written = os.write(fd, view[total:])
        if written <= 0:
            raise BrokenPipeError("Failed writing to pipe")
        total += written


def recv_msg(fd: int):
    hdr_len = struct.unpack("<Q", read_exact(fd, 8))[0]
    meta = json.loads(read_exact(fd, hdr_len).decode("utf-8"))
    arrays = []
    for spec in meta.get("arrays", []):
        raw = read_exact(fd, spec["nbytes"])
        arr = np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"]).copy()
        arr = np.ascontiguousarray(arr)
        arr.flags.writeable = False
        arrays.append(arr)
    return meta, arrays


def send_msg(fd: int, meta: dict, arrays=None) -> None:
    arrays = arrays or []
    specs = []
    payloads = []
    for arr in arrays:
        arr_c = np.ascontiguousarray(arr)
        raw = arr_c.tobytes()
        specs.append({"dtype": str(arr_c.dtype), "shape": list(arr_c.shape), "nbytes": len(raw)})
        payloads.append(raw)
    meta = dict(meta)
    meta["arrays"] = specs
    hdr = json.dumps(meta).encode("utf-8")
    write_all(fd, struct.pack("<Q", len(hdr)))
    write_all(fd, hdr)
    for raw in payloads:
        if raw:
            write_all(fd, raw)


def sha256_arr(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest()


def get_peak_rss_kib() -> int:
    vm_hwm = 0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        vm_hwm = int(parts[1])
                    break
    except OSError:
        pass
    ru = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return max(vm_hwm, ru)


def validate_restored(y, x_ref):
    if not isinstance(y, np.ndarray):
        raise TypeError(f"Expected np.ndarray, got {type(y).__name__}")
    if y.dtype != np.float64:
        raise TypeError(f"Expected dtype float64, got {y.dtype}")
    if y.shape != x_ref.shape:
        raise ValueError(f"Shape mismatch: expected {x_ref.shape}, got {y.shape}")
    nan_x = np.isnan(x_ref)
    nan_y = np.isnan(y)
    if not np.array_equal(nan_y, nan_x):
        raise ValueError("NaN mask does not match input x exactly")
    obs = ~nan_x
    obs_vals = y[obs]
    if not np.all(np.isfinite(obs_vals)):
        raise ValueError("Non-finite value found in observed cells")
    if obs_vals.size > 0 and (float(np.min(obs_vals)) < -12.0 or float(np.max(obs_vals)) > 12.0):
        raise ValueError(f"Observed values out of [-12, 12]: [{float(np.min(obs_vals))}, {float(np.max(obs_vals))}]")
    return np.ascontiguousarray(y, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-fd", type=int, required=True)
    parser.add_argument("--out-fd", type=int, required=True)
    parser.add_argument("--workspace", type=str, default="/workspace")
    args = parser.parse_args()

    sys.path.insert(0, args.workspace)
    try:
        import survival
    except Exception as exc:
        send_msg(args.out_fd, {"ok": False, "error": f"Failed to import survival.py: {exc}", "tb": traceback.format_exc()})
        return 1

    has_joint = hasattr(survival, "restore_joint")
    has_single = hasattr(survival, "restore")
    send_msg(args.out_fd, {"ok": True, "mode": "joint" if has_joint else ("single" if has_single else "missing")})

    while True:
        meta, arrays = recv_msg(args.in_fd)
        cmd = meta.get("cmd")
        try:
            if cmd == "SHUTDOWN":
                send_msg(args.out_fd, {"ok": True, "peak_rss_kib": get_peak_rss_kib()})
                return 0

            elif cmd == "CHECK_COX":
                pred_np, labels_np = arrays
                h0, h1 = sha256_arr(pred_np), sha256_arr(labels_np)
                if not hasattr(survival, "CoxLoss"):
                    raise AttributeError("survival.CoxLoss is missing")
                loss_mod = survival.CoxLoss()
                if not isinstance(loss_mod, torch.nn.Module):
                    raise TypeError("CoxLoss must be a torch.nn.Module")
                pred_t = torch.tensor(pred_np, dtype=torch.float64)
                labels_t = torch.tensor(labels_np, dtype=torch.float64)
                out_fwd = loss_mod.forward(pred_t.clone(), labels_t.clone())
                out_nll = loss_mod.neg_par_log_likelihood(pred_t.clone(), labels_t.clone())
                for nm, t_out in (("forward", out_fwd), ("neg_par_log_likelihood", out_nll)):
                    if not isinstance(t_out, torch.Tensor):
                        raise TypeError(f"CoxLoss.{nm} must return torch.Tensor")
                    if t_out.numel() != 1:
                        raise ValueError(f"CoxLoss.{nm} must return a 1-element tensor, got shape {tuple(t_out.shape)}")
                    val = float(t_out.detach().cpu().reshape(()).item())
                    if not np.isfinite(val):
                        raise ValueError(f"CoxLoss.{nm} returned non-finite value {val}")
                if sha256_arr(pred_np) != h0 or sha256_arr(labels_np) != h1:
                    raise ValueError("Input arrays were mutated during CHECK_COX")
                send_msg(args.out_fd, {
                    "ok": True,
                    "forward_val": float(out_fwd.detach().cpu().reshape(()).item()),
                    "nll_val": float(out_nll.detach().cpu().reshape(()).item()),
                })

            elif cmd == "RESTORE":
                central, local, x = arrays
                hc, hl, hx = sha256_arr(central), sha256_arr(local), sha256_arr(x)
                if has_joint:
                    y_raw = survival.restore_joint(central, local, x)
                    y = validate_restored(y_raw, x)
                elif has_single:
                    streams = []
                    for m in range(3):
                        cm = np.ascontiguousarray(central[:, m].copy(), dtype=np.float64)
                        lm = np.ascontiguousarray(local[:, m].copy(), dtype=np.float64)
                        xm = np.ascontiguousarray(x[:, m].copy(), dtype=np.float64)
                        cm.flags.writeable = False
                        lm.flags.writeable = False
                        xm.flags.writeable = False
                        hcm, hlm, hxm = sha256_arr(cm), sha256_arr(lm), sha256_arr(xm)
                        ym_raw = survival.restore(cm, lm, xm)
                        if sha256_arr(cm) != hcm or sha256_arr(lm) != hlm or sha256_arr(xm) != hxm:
                            raise ValueError(f"Input arrays mutated during restore(stream={m})")
                        ym = validate_restored(ym_raw, xm)
                        streams.append(ym)
                    y = np.ascontiguousarray(np.stack(streams, axis=1), dtype=np.float64)
                else:
                    raise AttributeError("Neither restore_joint nor restore is defined in survival.py")

                if sha256_arr(central) != hc or sha256_arr(local) != hl or sha256_arr(x) != hx:
                    raise ValueError("Input arrays were mutated during restoration")
                send_msg(args.out_fd, {"ok": True}, [y])

            elif cmd == "CALIBRATE":
                score, labels = arrays
                hs, hl = sha256_arr(score), sha256_arr(labels)
                res = survival.CoxLoss().calibrate(score, labels)
                if sha256_arr(score) != hs or sha256_arr(labels) != hl:
                    raise ValueError("Input arrays were mutated during calibrate")
                if not isinstance(res, (tuple, list)) or len(res) != 2:
                    raise TypeError("calibrate must return a tuple or list (b, h) of length 2")
                b_raw, h_raw = res
                b_arr = np.asarray(b_raw)
                if b_arr.ndim != 0 or not np.issubdtype(b_arr.dtype, np.number) or np.iscomplexobj(b_arr):
                    raise TypeError(f"b must be a real scalar, got shape {b_arr.shape}, dtype {b_arr.dtype}")
                b = float(b_arr.item())
                h_arr = np.asarray(h_raw)
                if h_arr.shape != (3,) or not np.issubdtype(h_arr.dtype, np.number) or np.iscomplexobj(h_arr):
                    raise TypeError(f"h must be a real vector of shape (3,), got shape {h_arr.shape}, dtype {h_arr.dtype}")
                h = np.ascontiguousarray(h_arr, dtype=np.float64)
                if not (np.isfinite(b) and np.all(np.isfinite(h))):
                    raise ValueError(f"Non-finite calibration output: b={b}, h={h}")
                send_msg(args.out_fd, {"ok": True, "b": b}, [h])

            else:
                raise ValueError(f"Unknown command: {cmd}")
        except Exception as exc:
            send_msg(args.out_fd, {"ok": False, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()})


if __name__ == "__main__":
    sys.exit(main())
