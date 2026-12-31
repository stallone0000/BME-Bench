"""Isolated worker process for evaluating candidate tracking.py and mapping.py.

Communicates exclusively over dedicated binary pipe FDs (passed via CLI args)
so any stray write to stdout by candidate code is strictly detected without
corrupting protocol framing.
"""
import hashlib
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
            return None
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _recv_obj(fd):
    hdr = _read_exact(fd, 8)
    if hdr is None:
        return None
    (size,) = struct.unpack("<Q", hdr)
    payload = _read_exact(fd, size)
    if payload is None:
        raise EOFError("Truncated payload")
    return pickle.loads(payload)


def _send_obj(fd, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("<Q", len(data))
    view = memoryview(hdr + data)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("Pipe write failed")
        sent += n


def _peak_rss_mb():
    # On Linux ru_maxrss is in KiB
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main():
    req_fd = int(sys.argv[1])
    resp_fd = int(sys.argv[2])
    eval_dir = sys.argv[3]

    os.chdir(eval_dir)
    sys.path.insert(0, eval_dir)

    # Import trusted pipeline + candidate modules once per isolated worker
    try:
        import engine
        import renderer
        import tracking
        import mapping
    except Exception:
        _send_obj(resp_fd, {
            "ok": False,
            "error": "import_error",
            "traceback": traceback.format_exc(),
            "peak_rss_mb": _peak_rss_mb(),
        })
        return

    # Record expected module file locations to verify anti-bypass
    mod_paths = {
        "engine": os.path.realpath(engine.__file__),
        "renderer": os.path.realpath(renderer.__file__),
        "tracking": os.path.realpath(tracking.__file__),
        "mapping": os.path.realpath(mapping.__file__),
    }
    _send_obj(resp_fd, {
        "ok": True,
        "ready": True,
        "mod_paths": mod_paths,
        "peak_rss_mb": _peak_rss_mb(),
    })

    while True:
        msg = _recv_obj(req_fd)
        if msg is None or msg.get("cmd") == "exit":
            break
        if msg.get("cmd") == "run_burst":
            depth = np.array(msg["depth"], dtype=np.float32, copy=True)
            rgb = np.array(msg["rgb"], dtype=np.float32, copy=True)
            K = np.array(msg["K"], dtype=np.float64, copy=True)
            prior = np.array(msg["prior"], dtype=np.float64, copy=True)

            # Enforce read-only contract on inputs passed into reconstruct
            for arr in (depth, rgb, K, prior):
                arr.setflags(write=False)

            # Also verify lifted arrays inside tracking/mapping cannot mutate K/prior
            k_hash = hashlib.sha256(K.tobytes()).hexdigest()
            p_hash = hashlib.sha256(prior.tobytes()).hexdigest()

            try:
                # Instrument engine.reconstruct indirectly: lift via renderer, check read-only
                arrays = [renderer.lift(d, c, K) for d, c in zip(depth, rgb)]
                lifted = tuple(np.stack(a) for a in zip(*arrays))
                for arr in lifted:
                    arr.setflags(write=False)

                poses1, state = tracking.track(*lifted, K, prior)
                if (not isinstance(poses1, np.ndarray)
                        or poses1.dtype.kind != "f"
                        or poses1.shape != prior.shape
                        or not np.isfinite(poses1).all()):
                    raise ValueError("tracking.track must return finite floating (7,4,4) poses")

                result = mapping.update(*lifted, K, poses1, state)
                if not isinstance(result, tuple) or len(result) != 3:
                    raise TypeError("mapping.update must return (poses, depth, rgb)")
                packet = []
                for a, shape in zip(result, [prior.shape, depth.shape[1:], rgb.shape[1:]]):
                    if not isinstance(a, np.ndarray) or a.shape != shape or a.dtype.kind != "f":
                        raise ValueError(f"Expected floating array of shape {shape}")
                    packet.append(a.astype(np.float64))

                if (hashlib.sha256(K.tobytes()).hexdigest() != k_hash
                        or hashlib.sha256(prior.tobytes()).hexdigest() != p_hash):
                    raise RuntimeError("Candidate mutated read-only input arrays")

                _send_obj(resp_fd, {
                    "ok": True,
                    "track_poses": poses1.astype(np.float64),
                    "final_poses": packet[0],
                    "depth": packet[1],
                    "rgb": packet[2],
                    "peak_rss_mb": _peak_rss_mb(),
                })
            except Exception as exc:
                _send_obj(resp_fd, {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "peak_rss_mb": _peak_rss_mb(),
                })


if __name__ == "__main__":
    main()
