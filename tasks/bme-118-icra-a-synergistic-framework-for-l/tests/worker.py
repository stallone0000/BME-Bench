"""Unprivileged worker process for isolated evaluation of submitted wbc modules."""
import argparse
import inspect
import os
import pickle
import struct
import sys
import traceback
import numpy as np


def recv_msg(fd):
    hdr = b""
    while len(hdr) < 8:
        chunk = os.read(fd, 8 - len(hdr))
        if not chunk:
            return None
        hdr += chunk
    (n,) = struct.unpack("<Q", hdr)
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = os.read(fd, n - got)
        if not chunk:
            raise EOFError("unexpected EOF on rx pipe")
        mv[got : got + len(chunk)] = chunk
        got += len(chunk)
    return pickle.loads(buf)


def send_msg(fd, obj):
    raw = pickle.dumps(obj, protocol=4)
    hdr = struct.pack("<Q", len(raw))
    mv = memoryview(hdr + raw)
    sent = 0
    while sent < len(mv):
        n = os.write(fd, mv[sent:])
        if n <= 0:
            raise BrokenPipeError("failed to write tx pipe")
        sent += n


def validate_real_array(val, expected_shape, label):
    arr = np.asarray(val)
    if arr.shape != expected_shape:
        raise ValueError(f"{label}: expected shape {expected_shape}, got {arr.shape}")
    if arr.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{label}: expected integer or floating dtype, got {arr.dtype}")
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError(f"{label}: contains non-finite values")
    return out


def check_sig_compat(fn, expected_params, label):
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    if len(params) < len(expected_params):
        raise ValueError(f"{label}: expected at least {len(expected_params)} params, got {len(params)}")
    for idx, (ename, has_def, edef) in enumerate(expected_params):
        p = params[idx]
        if p.name != ename:
            raise ValueError(f"{label}: param {idx} expected '{ename}', got '{p.name}'")
        if has_def:
            if p.default is inspect.Parameter.empty:
                raise ValueError(f"{label}: param '{ename}' missing default {edef!r}")
            if p.default != edef:
                raise ValueError(f"{label}: param '{ename}' default expected {edef!r}, got {p.default!r}")
    # Any extra parameters beyond expected must be optional or variadic
    for p in params[len(expected_params) :]:
        if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) and p.default is inspect.Parameter.empty:
            raise ValueError(f"{label}: unexpected required param '{p.name}'")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rx-fd", type=int, required=True)
    ap.add_argument("--tx-fd", type=int, required=True)
    args = ap.parse_args()
    rx_fd, tx_fd = args.rx_fd, args.tx_fd

    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from wbc import config
        from wbc.runtime import Frame
        from wbc.cosserat import CosseratRobot
        from wbc.control_node import Controller

        # Verify required class signatures & constructor defaults against CONTRACT.md
        check_sig_compat(
            CosseratRobot.__init__,
            [
                ("self", False, None),
                ("segments", True, 3),
                ("delta", True, config.DELTA_NOMINAL),
                ("tip_load", True, (0, 0, 0)),
                ("distributed_load", True, (0, 0, 0)),
                ("length", True, config.SEGMENT_LENGTH),
                ("EI", True, config.EI),
                ("GJ", True, config.GJ),
                ("pps", True, config.POINTS_PER_SEGMENT),
                ("steps", True, 40),
                ("threads", True, 1),
            ],
            "CosseratRobot.__init__",
        )
        check_sig_compat(CosseratRobot.real, [("segments", True, 3)], "CosseratRobot.real")
        check_sig_compat(
            CosseratRobot.set_loads,
            [("self", False, None), ("tip_load", True, (0, 0, 0)), ("distributed_load", True, (0, 0, 0))],
            "CosseratRobot.set_loads",
        )
        check_sig_compat(
            CosseratRobot.shape,
            [("self", False, None), ("actions", False, None), ("warm", True, False)],
            "CosseratRobot.shape",
        )
        check_sig_compat(CosseratRobot.observe, [("self", False, None), ("frame", False, None)], "CosseratRobot.observe")
        check_sig_compat(Controller.__init__, [("self", False, None), ("robot", False, None)], "Controller.__init__")
        check_sig_compat(
            Controller.forward,
            [("self", False, None), ("frame", False, None), ("body", False, None)],
            "Controller.forward",
        )
        check_sig_compat(
            Controller.advance,
            [("self", False, None), ("frame", False, None), ("body", False, None), ("drive", False, None)],
            "Controller.advance",
        )

        # Instrument Controller.advance at class level to verify exact single call & arguments
        orig_advance = Controller.advance
        audit_state = {"active": False, "calls": 0, "frame": None, "body": None, "drive": None, "err": None}

        def audited_advance(self, frame, body, drive, *a, **kw):
            if audit_state["active"]:
                audit_state["calls"] += 1
                try:
                    if frame is not audit_state["frame"]:
                        audit_state["err"] = "advance called with modified/wrong frame object"
                    b_arr = np.asarray(body)
                    if b_arr.shape != (31, 3) or b_arr.dtype.kind not in ("i", "u", "f"):
                        audit_state["err"] = f"advance body invalid shape/dtype: {b_arr.shape}/{b_arr.dtype}"
                    elif not np.array_equal(np.asarray(b_arr, dtype=np.float64), audit_state["body"]):
                        audit_state["err"] = "advance called with modified backbone estimate B"
                    d_arr = validate_real_array(drive, (9,), "advance.drive")
                    audit_state["drive"] = d_arr
                except Exception as exc:
                    audit_state["err"] = f"advance audit error: {exc}"
            return orig_advance(self, frame, body, drive, *a, **kw)

        Controller.advance = audited_advance
        send_msg(tx_fd, {"status": "ready"})
    except Exception as exc:
        send_msg(tx_fd, {"status": "error", "error": f"init failed: {exc}", "tb": traceback.format_exc()})
        return

    robot = None
    ctrl = None

    while True:
        msg = recv_msg(rx_fd)
        if msg is None or msg.get("cmd") == "quit":
            break
        cmd = msg["cmd"]
        try:
            if cmd == "start_run":
                robot = CosseratRobot.real()
                ctrl = Controller(robot)
                send_msg(tx_fd, {"status": "ok"})
            elif cmd == "step":
                fd_in = msg["frame"]
                arrays = {}
                snaps = {}
                for field in (
                    "command", "encoder", "response", "markers", "prior",
                    "goals", "zones", "bench_q", "bench_xyz", "axis", "sleeves",
                ):
                    arr = np.array(fd_in[field], dtype=np.float64, copy=True)
                    arr.flags.writeable = False
                    arrays[field] = arr
                    snaps[field] = arr.tobytes()

                frame = Frame(
                    k=int(fd_in["k"]),
                    command=arrays["command"],
                    encoder=arrays["encoder"],
                    response=arrays["response"],
                    weight=float(fd_in["weight"]),
                    markers=arrays["markers"],
                    prior=arrays["prior"],
                    goals=arrays["goals"],
                    zones=arrays["zones"],
                    bench_q=arrays["bench_q"],
                    bench_xyz=arrays["bench_xyz"],
                    axis=arrays["axis"],
                    sleeves=arrays["sleeves"],
                )

                corr_raw = robot.observe(frame)
                corr = validate_real_array(corr_raw, (31, 3), "observe")
                body = np.ascontiguousarray(frame.prior + corr, dtype=np.float64)
                body_snap = body.tobytes()
                body_arg = body.copy()
                body_arg.flags.writeable = False

                audit_state["active"] = True
                audit_state["calls"] = 0
                audit_state["frame"] = frame
                audit_state["body"] = body
                audit_state["drive"] = None
                audit_state["err"] = None
                try:
                    trim_raw = ctrl.forward(frame, body_arg)
                finally:
                    audit_state["active"] = False

                trim = validate_real_array(trim_raw, (9,), "forward")

                # Verify inputs not mutated
                for field, raw_bytes in snaps.items():
                    if arrays[field].tobytes() != raw_bytes:
                        raise ValueError(f"input frame.{field} was mutated")
                if body_arg.tobytes() != body_snap:
                    raise ValueError("input body B passed to forward was mutated")

                if audit_state["err"] is not None:
                    raise ValueError(audit_state["err"])
                if audit_state["calls"] != 1:
                    raise ValueError(f"Controller.advance must be called exactly once per tick, got {audit_state['calls']}")
                if audit_state["drive"] is None:
                    raise ValueError("Controller.advance drive argument missing")

                send_msg(
                    tx_fd,
                    {
                        "status": "ok",
                        "corr": corr,
                        "trim": trim,
                        "drive": audit_state["drive"],
                    },
                )
            else:
                raise ValueError(f"unknown cmd: {cmd}")
        except Exception as exc:
            send_msg(tx_fd, {"status": "error", "error": str(exc), "tb": traceback.format_exc()})
            return


if __name__ == "__main__":
    main()
