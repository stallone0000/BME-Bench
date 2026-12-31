"""Isolated participant/server worker process for verifier IPC.

Runs in its own process with private TMPDIR and dedicated binary pipe FDs.
"""
import os
import pickle
import struct
import sys
import traceback
import numpy as np


def recv_exact(fd, n):
    chunks = []
    rem = n
    while rem > 0:
        data = os.read(fd, rem)
        if not data:
            return None
        chunks.append(data)
        rem -= len(data)
    return b"".join(chunks)


def recv_msg(r_fd):
    hdr = recv_exact(r_fd, 8)
    if hdr is None:
        return None
    (size,) = struct.unpack("!Q", hdr)
    body = recv_exact(r_fd, size)
    if body is None:
        return None
    return pickle.loads(body)


def send_msg(w_fd, obj):
    body = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!Q", len(body))
    mv = memoryview(hdr + body)
    sent = 0
    total = len(mv)
    while sent < total:
        sent += os.write(w_fd, mv[sent:])


def read_vmhwm_kib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except Exception:
        pass
    return 0


def validate_weight(w):
    if not isinstance(w, np.ndarray):
        return False, f"expected np.ndarray, got {type(w).__name__}", 0.0
    if w.dtype != np.float64:
        return False, f"expected dtype float64, got {w.dtype}", 0.0
    if w.shape != (2, 64):
        return False, f"expected shape (2, 64), got {w.shape}", 0.0
    if not np.isfinite(w).all():
        return False, "weight contains NaN or Inf", float("nan")
    nrm = float(np.linalg.norm(w, ord="fro"))
    if not (1e-8 <= nrm <= 40.0):
        return False, f"Frobenius norm {nrm:.6g} outside [1e-8, 40]", nrm
    return True, "ok", nrm


def main():
    role = sys.argv[1]  # "client" or "server"
    r_fd = int(sys.argv[2])
    w_fd = int(sys.argv[3])

    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    try:
        if role == "client":
            import fl_sim_client as mod
            cls = mod.Client
        elif role == "server":
            import fl_sim_server as mod
            cls = mod.Server
        else:
            raise ValueError(f"Unknown role: {role}")
    except Exception:
        send_msg(w_fd, {"ok": False, "error": f"import failed:\n{traceback.format_exc()}"})
        return 1

    send_msg(w_fd, {"ok": True, "ready": True, "vmhwm_kib": read_vmhwm_kib()})

    while True:
        req = recv_msg(r_fd)
        if req is None:
            break
        cmd = req.get("cmd")
        if cmd == "shutdown":
            send_msg(w_fd, {"ok": True, "vmhwm_kib": read_vmhwm_kib()})
            break
        try:
            if cmd == "train":
                s = req["s"]
                ref = req["reference"]
                pos = req["position"]
                prior = req["prior"]
                obj = cls()
                w = obj.execute_training_loop(s, ref, pos, prior)
                ok, msg, nrm = validate_weight(w)
                send_msg(
                    w_fd,
                    {
                        "ok": ok,
                        "error": "" if ok else msg,
                        "w": np.array(w, dtype=np.float64, copy=True) if ok else None,
                        "norm": nrm,
                        "vmhwm_kib": read_vmhwm_kib(),
                    },
                )
            elif cmd == "agg":
                weights = req["weights"]
                obj = cls()
                w = obj.execute_FL_loop(weights)
                ok, msg, nrm = validate_weight(w)
                send_msg(
                    w_fd,
                    {
                        "ok": ok,
                        "error": "" if ok else msg,
                        "w": np.array(w, dtype=np.float64, copy=True) if ok else None,
                        "norm": nrm,
                        "vmhwm_kib": read_vmhwm_kib(),
                    },
                )
            elif cmd == "spy":
                if role == "client":
                    calls = {"calc": 0, "train": 0}
                    orig_calc = cls.calculate_intended_vels
                    orig_train = cls.train_model

                    class SpyClient(cls):
                        def calculate_intended_vels(self, ref, pos, dt):
                            calls["calc"] += 1
                            return orig_calc(self, ref, pos, dt)

                        def train_model(self):
                            calls["train"] += 1
                            return orig_train(self)

                    obj = SpyClient()
                    w = obj.execute_training_loop(
                        req["s"], req["reference"], req["position"], req["prior"]
                    )
                    ok, msg, nrm = validate_weight(w)
                    attrs_ok = all(
                        hasattr(obj, a) for a in ("s", "F", "V", "global_w", "w")
                    )
                    send_msg(
                        w_fd,
                        {
                            "ok": ok and attrs_ok and calls["calc"] == 1 and calls["train"] == 1,
                            "error": msg if not ok else "",
                            "calls": calls,
                            "attrs_ok": attrs_ok,
                            "w": np.array(w, dtype=np.float64, copy=True) if ok else None,
                            "vmhwm_kib": read_vmhwm_kib(),
                        },
                    )
                else:
                    calls = {"agg": 0}
                    orig_agg = cls.agg_local_weights

                    class SpyServer(cls):
                        def agg_local_weights(self):
                            calls["agg"] += 1
                            return orig_agg(self)

                    obj = SpyServer()
                    w = obj.execute_FL_loop(req["weights"])
                    ok, msg, nrm = validate_weight(w)
                    attrs_ok = hasattr(obj, "chosen_clients_lst") and len(obj.chosen_clients_lst) == 8
                    send_msg(
                        w_fd,
                        {
                            "ok": ok and attrs_ok and calls["agg"] == 1,
                            "error": msg if not ok else "",
                            "calls": calls,
                            "attrs_ok": attrs_ok,
                            "w": np.array(w, dtype=np.float64, copy=True) if ok else None,
                            "vmhwm_kib": read_vmhwm_kib(),
                        },
                    )
            else:
                send_msg(w_fd, {"ok": False, "error": f"unknown cmd: {cmd}"})
        except Exception:
            send_msg(
                w_fd,
                {
                    "ok": False,
                    "error": traceback.format_exc(),
                    "vmhwm_kib": read_vmhwm_kib(),
                },
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
