import inspect
import io
import os
import pickle
import resource
import socket
import struct
import sys
import traceback

# Put /workspace first on sys.path (run under python3 -I)
sys.path.insert(0, "/workspace")

import numpy as np


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("socket closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(sock):
    hdr = _recv_exact(sock, 8)
    (length,) = struct.unpack("!Q", hdr)
    if length == 0:
        return None
    payload = _recv_exact(sock, length)
    return pickle.loads(payload)


def send_msg(sock, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!Q", len(payload)))
    sock.sendall(payload)


def get_peak_rss_mib():
    # On Linux ru_maxrss is in KiB
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    kb = max(kb, int(line.split()[1]))
                    break
    except OSError:
        pass
    return kb / 1024.0


def run_dispatch_probe():
    from core.models.bridge import BFNBase
    from core.models.model import ScoreModel

    errors = []
    if not issubclass(ScoreModel, BFNBase):
        errors.append("ScoreModel is not a subclass of BFNBase")

    sig_im = list(inspect.signature(ScoreModel.interdependency_modeling).parameters.keys())
    if sig_im != ["self", "case"]:
        errors.append(f"interdependency_modeling signature mismatch: {sig_im}")

    sig_sp = list(inspect.signature(ScoreModel.sample).parameters.keys())
    if sig_sp != ["self", "case", "contacts", "mass", "bonds"]:
        errors.append(f"sample signature mismatch: {sig_sp}")

    rng = np.random.default_rng(98765)
    probes = [
        (1, 3, 2, 1),
        (3, 12, 5, 6),
        (5, 24, 8, 11),
    ]
    max_contact_disc = 0.0

    for idx, (H, L, N, P) in enumerate(probes):
        xyz = rng.uniform(-30.0, 30.0, size=(H, L, 3)).astype(np.float64)
        pocket = rng.uniform(-30.0, 30.0, size=(P, 3)).astype(np.float64)
        case = dict(
            xyz=xyz,
            history=rng.uniform(-30.0, 30.0, size=(H, 3, L, 3)).astype(np.float64),
            kinds=rng.integers(0, 13, size=L, dtype=np.int64),
            graph=np.zeros((L, L), dtype=np.int64),
            pocket=pocket,
            prior=np.full(H, 1.0 / H, dtype=np.float64),
            dwell=np.full(4, 0.25, dtype=np.float64),
            time=np.array(0.15, dtype=np.float64),
            scale=np.array(2.5, dtype=np.float64),
            obs=rng.normal(size=(N, 3)).astype(np.float64),
            simplex=np.full((N, 13), 1.0 / 13.0, dtype=np.float64),
            restraint=np.ones(N - 1, dtype=np.float64),
            sd=np.ones(N - 1, dtype=np.float64),
            readout=np.zeros(N, dtype=np.int64),
            load=np.empty((N, 0), dtype=np.float64),
            standard=np.empty((N, 0, 16), dtype=np.float64),
            noise=np.empty((N, 0, 16), dtype=np.float64),
        )
        sent_mass = rng.uniform(0.0, 1.0, size=(H, N, N)).astype(np.float64)
        sent_bonds = rng.uniform(0.0, 1.0, size=(N, N)).astype(np.float64)
        sent_poses = rng.integers(0, H, size=(8,), dtype=np.int64)
        sent_labels = np.tile(np.arange(N, dtype=np.int64), (8, 1))

        trace = []

        class ProbeModel(ScoreModel):
            def interdependency_modeling(self, c):
                trace.append(("im", c is case))
                return sent_mass, sent_bonds

            def sample(self, c, contacts, mass, bonds):
                trace.append(("sample", c is case, contacts, mass, bonds))
                return sent_poses, sent_labels

        out = ProbeModel().reconstruct(case)
        if len(trace) != 2 or trace[0][0] != "im" or trace[1][0] != "sample":
            errors.append(f"probe {idx}: wrong call order {[t[0] for t in trace]}")
            continue
        if not trace[0][1] or not trace[1][1]:
            errors.append(f"probe {idx}: case identity not propagated")

        got_contacts = np.asarray(trace[1][2], dtype=np.float64)
        ref_dist = np.linalg.norm(xyz[:, :, None, :] - pocket[None, None, :, :], axis=-1)
        ref_contacts = np.exp(-0.5 * (ref_dist - 3.5) ** 2)
        if got_contacts.shape != (H, L, P):
            errors.append(f"probe {idx}: contacts shape {got_contacts.shape} != {(H, L, P)}")
        else:
            disc = float(np.max(np.abs(got_contacts - ref_contacts)))
            max_contact_disc = max(max_contact_disc, disc)
            if not (disc < 1e-11):
                errors.append(f"probe {idx}: contacts discrepancy {disc:.3e} >= 1e-11")

        if not np.array_equal(np.asarray(trace[1][3]), sent_mass):
            errors.append(f"probe {idx}: mass modified before sample()")
        if not np.array_equal(np.asarray(trace[1][4]), sent_bonds):
            errors.append(f"probe {idx}: bonds modified before sample()")

        for key, expected in [("mass", sent_mass), ("bonds", sent_bonds), ("poses", sent_poses), ("labels", sent_labels)]:
            if key not in out or not np.array_equal(np.asarray(out[key]), expected):
                errors.append(f"probe {idx}: output {key} not passed through unchanged")

    return dict(
        ok=(len(errors) == 0),
        errors=errors,
        max_contact_discrepancy=max_contact_disc,
        peak_rss_mib=get_peak_rss_mib(),
    )


def run_worker_loop(fd):
    sock = socket.fromfd(fd, socket.AF_UNIX, socket.SOCK_STREAM)
    os.close(fd)
    try:
        from core.models.model import ScoreModel
        model = ScoreModel()
        send_msg(sock, {"status": "ready"})
        while True:
            req = recv_msg(sock)
            if req is None:
                break
            case = req["case"]
            out = model.reconstruct(case)
            if not isinstance(out, dict):
                send_msg(sock, {"status": "error", "error": f"reconstruct returned {type(out).__name__}, expected dict"})
                continue
            missing = [k for k in ("mass", "bonds", "poses", "labels") if k not in out]
            if missing:
                send_msg(sock, {"status": "error", "error": f"missing keys: {missing}"})
                continue
            res = {}
            ser_bytes = 0
            try:
                for k in ("mass", "bonds", "poses", "labels"):
                    arr = np.asarray(out[k])
                    bio = io.BytesIO()
                    np.save(bio, arr, allow_pickle=False)
                    ser_bytes += bio.tell()
                    res[k] = arr
            except Exception as e:
                send_msg(sock, {"status": "error", "error": f"serialization error: {e}"})
                continue
            send_msg(sock, {"status": "ok", "out": res, "ser_bytes": ser_bytes})
        send_msg(sock, {"status": "done", "peak_rss_mib": get_peak_rss_mib()})
    except Exception:
        try:
            send_msg(sock, {"status": "fatal", "error": traceback.format_exc(), "peak_rss_mib": get_peak_rss_mib()})
        except Exception:
            pass
    finally:
        sock.close()


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "dispatch":
        fd = int(sys.argv[2])
        sock = socket.fromfd(fd, socket.AF_UNIX, socket.SOCK_STREAM)
        os.close(fd)
        try:
            res = run_dispatch_probe()
            send_msg(sock, res)
        except Exception:
            send_msg(sock, {"ok": False, "errors": [traceback.format_exc()], "peak_rss_mib": get_peak_rss_mib()})
        finally:
            sock.close()
    elif mode == "stream":
        fd = int(sys.argv[2])
        run_worker_loop(fd)
    else:
        raise ValueError(f"Unknown mode: {mode}")
