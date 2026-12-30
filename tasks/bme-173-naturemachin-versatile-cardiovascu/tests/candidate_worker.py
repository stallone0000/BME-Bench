"""Isolated candidate execution worker communicating over private socketpair."""
import argparse
import os
import pickle
import resource
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch


REQUIRED_LEVELS = (48, 40, 32, 24, 16, 8)


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("IPC socket closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(sock):
    hdr = recv_exact(sock, 8)
    (length,) = struct.unpack(">Q", hdr)
    payload = recv_exact(sock, length)
    return pickle.loads(payload)


def send_msg(sock, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack(">Q", len(payload)) + payload)


def get_peak_rss_mib():
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    vmhwm = 0.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        vmhwm = float(parts[1]) / 1024.0
                    break
    except Exception:
        pass
    return max(ru, vmhwm)


def make_readonly_packet(packet):
    out = {}
    for k, v in packet.items():
        if isinstance(v, np.ndarray):
            arr = v.copy()
            arr.setflags(write=False)
            out[k] = arr
        else:
            out[k] = v
    return out


def make_readonly_array(arr):
    c = np.asarray(arr).copy()
    c.setflags(write=False)
    return c


def check_weights_match(diffmodel, weights_path):
    raw = np.fromfile(weights_path, "<f4")
    pos = 0
    for name, v in diffmodel.state_dict().items():
        if v.device.type != "cpu":
            return False, f"tensor {name} not on cpu ({v.device})"
        end = pos + v.numel()
        if end > raw.size:
            return False, f"state_dict larger than weights.bin at {name}"
        expected = torch.from_numpy(raw[pos:end].copy()).view_as(v)
        if v.dtype != expected.dtype or not torch.equal(v.detach(), expected):
            return False, f"weight/buffer mismatch at {name}"
        pos = end
    if pos != raw.size:
        return False, f"weight size mismatch: used {pos} vs {raw.size}"
    return True, "ok"


def check_nonpersistent_buffers(diffmodel, backbone_cls):
    config_diff = dict(
        channels=48, layers=2, nheads=4,
        diffusion_embedding_dim=48, num_steps=50,
        beta_start=0.0001, beta_end=0.5, schedule="quad",
    )
    ref = backbone_cls(config_diff, "cpu", 256, 1)
    for (n1, b1), (n2, b2) in zip(diffmodel.named_buffers(), ref.named_buffers()):
        if n1 != n2 or not torch.equal(b1.detach(), b2.detach()):
            return False, f"buffer mismatch: {n1} vs {n2}"
    return True, "ok"


def validate_paths(paths, K, R):
    if type(paths) is not np.ndarray:
        return False, f"paths type is {type(paths).__name__}, expected numpy.ndarray"
    if paths.dtype not in (np.float32, np.float64):
        return False, f"paths dtype is {paths.dtype}"
    if paths.shape != (K, R, 7, 64):
        return False, f"paths shape {paths.shape} != {(K, R, 7, 64)}"
    if not np.isfinite(paths).all():
        return False, "paths contains non-finite values"
    return True, "ok"


def validate_prob_output(arr, expected_shape, label):
    if type(arr) is not np.ndarray:
        return False, None, f"{label} type is {type(arr).__name__}, expected numpy.ndarray"
    if arr.dtype not in (np.float32, np.float64):
        return False, None, f"{label} dtype is {arr.dtype}"
    if arr.shape != expected_shape:
        return False, None, f"{label} shape {arr.shape} != {expected_shape}"
    if not np.isfinite(arr).all():
        return False, None, f"{label} contains non-finite values"
    arr64 = arr.astype(np.float64, copy=False)
    mn = float(arr64.min())
    mx = float(arr64.max())
    if mn < 0.0 or mx > 1.0:
        return False, None, f"{label} out of [0,1]: [{mn:.3e}, {mx:.3e}]"
    axes = tuple(range(1, arr64.ndim))
    sums = arr64.sum(axis=axes, keepdims=True)
    max_sum_err = float(np.max(np.abs(sums - 1.0)))
    if max_sum_err > 1e-6:
        return False, None, f"{label} sum deviation {max_sum_err:.3e} > 1e-6"
    normed = arr64 / sums
    return True, normed, "ok"


def main():
    t_start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--fd", type=int, required=True)
    args = parser.parse_args()

    sock = socket.fromfd(args.fd, socket.AF_UNIX, socket.SOCK_STREAM)
    os.close(args.fd)

    try:
        sys.path.insert(0, "/workspace")
        import network
        import engine

        with torch.inference_mode():
            model = engine.Engine().eval()

        if not isinstance(model, torch.nn.Module):
            send_msg(sock, {"event": "init_error", "error": "Engine is not a torch.nn.Module"})
            return
        if not hasattr(model, "diffmodel") or not isinstance(model.diffmodel, network.Backbone):
            send_msg(sock, {"event": "init_error", "error": "Engine.diffmodel is not network.Backbone"})
            return

        weights_path = "/workspace/weights.bin"
        w_ok_entry, w_msg_entry = check_weights_match(model.diffmodel, weights_path)
        b_ok_entry, b_msg_entry = check_nonpersistent_buffers(model.diffmodel, network.Backbone)

        # Forward hook state
        hook_state = {
            "active": False,
            "total_items": 0,
            "levels": {},
            "training_violation": False,
        }

        def fwd_hook(module, inp, out):
            if not hook_state["active"]:
                return
            if module.training:
                hook_state["training_violation"] = True
            x = inp[0]
            step = inp[1]
            bsz = int(x.shape[0])
            hook_state["total_items"] += bsz
            if isinstance(step, torch.Tensor):
                st_np = step.detach().cpu().reshape(-1).numpy()
                if st_np.size == 1:
                    lv = int(st_np[0])
                    hook_state["levels"][lv] = hook_state["levels"].get(lv, 0) + bsz
                else:
                    for lv in st_np:
                        lvi = int(lv)
                        hook_state["levels"][lvi] = hook_state["levels"].get(lvi, 0) + 1
            else:
                lv = int(step)
                hook_state["levels"][lv] = hook_state["levels"].get(lv, 0) + bsz

        handle = model.diffmodel.register_forward_hook(fwd_hook)

        def reset_hook():
            hook_state["active"] = True
            hook_state["total_items"] = 0
            hook_state["levels"] = {}
            hook_state["training_violation"] = False

        def read_hook(K, R):
            hook_state["active"] = False
            min_per_lv = min(hook_state["levels"].get(lv, 0) for lv in REQUIRED_LEVELS)
            ok = (
                (not hook_state["training_violation"])
                and (hook_state["total_items"] >= 6 * K * R)
                and (min_per_lv >= K * R)
            )
            return dict(
                ok=ok,
                total_items=int(hook_state["total_items"]),
                min_per_level=int(min_per_lv),
                expected_per_level=int(K * R),
                levels={int(k): int(v) for k, v in hook_state["levels"].items()},
                training_violation=bool(hook_state["training_violation"]),
            )

        send_msg(sock, {
            "event": "ready",
            "weights_ok_entry": w_ok_entry,
            "weights_msg_entry": w_msg_entry,
            "buffers_ok_entry": b_ok_entry,
            "buffers_msg_entry": b_msg_entry,
        })

        # Keep a list of (ref, snap) pairs to verify no returned array is mutated by later calls
        alias_watchlist = []
        max_alias_diff = 0.0
        alias_violation = None

        def check_alias():
            nonlocal max_alias_diff, alias_violation
            for label, ref, snap in alias_watchlist:
                try:
                    d = float(np.max(np.abs(ref.astype(np.float64) - snap)))
                    if not np.isfinite(d):
                        d = float("inf")
                    if d > max_alias_diff:
                        max_alias_diff = d
                    if d > 1e-12 and alias_violation is None:
                        alias_violation = f"returned array {label} mutated after later call (diff={d:.3e})"
                except Exception as e:
                    if alias_violation is None:
                        alias_violation = f"alias check failed on {label}: {e}"

        with torch.inference_mode():
            while True:
                cmd = recv_msg(sock)
                ctype = cmd["cmd"]
                if ctype == "generate":
                    pkt = make_readonly_packet(cmd["packet"])
                    K = int(pkt["atlas"].shape[0])
                    R = int(pkt["probe"].shape[0])
                    reset_hook()
                    paths = model.generate(pkt)
                    h_info = read_hook(K, R)
                    ok, msg = validate_paths(paths, K, R)
                    check_alias()
                    if ok:
                        snap = paths.astype(np.float64, copy=True)
                        if len(alias_watchlist) < 40:
                            alias_watchlist.append((f"gen_{cmd['name']}", paths, snap))
                        send_msg(sock, {"ok": True, "paths": paths.copy(), "hook": h_info})
                    else:
                        send_msg(sock, {"ok": False, "error": msg, "hook": h_info})

                elif ctype == "start":
                    pkt = make_readonly_packet(cmd["packet"])
                    K = int(pkt["atlas"].shape[0])
                    R = int(pkt["probe"].shape[0])
                    reset_hook()
                    paths = model.start(pkt)
                    h_info = read_hook(K, R)
                    ok, msg = validate_paths(paths, K, R)
                    check_alias()
                    if ok:
                        snap = paths.astype(np.float64, copy=True)
                        if len(alias_watchlist) < 40:
                            alias_watchlist.append((f"start_{cmd['name']}", paths, snap))
                        send_msg(sock, {"ok": True, "paths": paths.copy(), "hook": h_info})
                    else:
                        send_msg(sock, {"ok": False, "error": msg, "hook": h_info})

                elif ctype == "step":
                    y_ro = make_readonly_array(cmd["y"])
                    sym_ro = make_readonly_array(cmd["symbols"])
                    B, K, R, Q = cmd["shape_info"]
                    out = model.step(y_ro, sym_ro)
                    if not (isinstance(out, (tuple, list)) and len(out) == 2):
                        send_msg(sock, {"ok": False, "error": "step() must return a 2-tuple (mass, risk)"})
                        continue
                    mass, risk = out
                    ok_m, m_norm, msg_m = validate_prob_output(mass, (B, K, R, Q), "mass")
                    if not ok_m:
                        send_msg(sock, {"ok": False, "error": msg_m})
                        continue
                    ok_r, r_norm, msg_r = validate_prob_output(risk, (B, 6), "risk")
                    if not ok_r:
                        send_msg(sock, {"ok": False, "error": msg_r})
                        continue
                    check_alias()
                    if cmd.get("watch_alias", False) and len(alias_watchlist) < 40:
                        alias_watchlist.append((f"m_{cmd['tag']}", mass, mass.astype(np.float64, copy=True)))
                        alias_watchlist.append((f"r_{cmd['tag']}", risk, risk.astype(np.float64, copy=True)))
                    send_msg(sock, {"ok": True, "mass": m_norm, "risk": r_norm})

                elif ctype == "finish":
                    check_alias()
                    handle.remove()
                    w_ok_exit, w_msg_exit = check_weights_match(model.diffmodel, weights_path)
                    b_ok_exit, b_msg_exit = check_nonpersistent_buffers(model.diffmodel, network.Backbone)
                    send_msg(sock, {
                        "event": "done",
                        "weights_ok_exit": w_ok_exit,
                        "weights_msg_exit": w_msg_exit,
                        "buffers_ok_exit": b_ok_exit,
                        "buffers_msg_exit": b_msg_exit,
                        "max_alias_diff": max_alias_diff,
                        "alias_violation": alias_violation,
                        "peak_rss_mib": get_peak_rss_mib(),
                        "elapsed_sec": time.monotonic() - t_start,
                    })
                    break
    except Exception as exc:
        import traceback
        try:
            send_msg(sock, {
                "event": "exception",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "peak_rss_mib": get_peak_rss_mib(),
                "elapsed_sec": time.monotonic() - t_start,
            })
        except Exception:
            pass
    finally:
        try:
            sock.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
