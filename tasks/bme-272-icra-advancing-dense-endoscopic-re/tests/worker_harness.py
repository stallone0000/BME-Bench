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
        import geometry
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

    # Snapshot trusted pipeline callables to detect runtime monkey-patching
    _orig_reconstruct = engine.reconstruct
    _orig_engine_lift = engine.lift
    _orig_renderer_lift = renderer.lift
    _orig_renderer_render = renderer.render
    _orig_geom_fns = (
        geometry.setup_camera,
        geometry.depths_to_points,
        geometry.depth_to_normal,
        geometry.get_pointcloud,
        geometry.build_rotation,
        geometry.transform_to_frame,
    )

    # Record expected module file locations to verify anti-bypass
    mod_paths = {
        "engine": os.path.realpath(engine.__file__),
        "geometry": os.path.realpath(geometry.__file__),
        "renderer": os.path.realpath(renderer.__file__),
        "tracking": os.path.realpath(tracking.__file__),
        "mapping": os.path.realpath(mapping.__file__),
    }
    eval_real = os.path.realpath(eval_dir)
    if (os.path.realpath(_orig_reconstruct.__code__.co_filename) != mod_paths["engine"]
            or os.path.realpath(_orig_renderer_lift.__code__.co_filename) != mod_paths["renderer"]
            or not all(p.startswith(eval_real + os.sep) for p in mod_paths.values())):
        _send_obj(resp_fd, {
            "ok": False,
            "error": "pipeline_tampered_on_import",
            "traceback": f"Unexpected pipeline paths: {mod_paths}",
            "peak_rss_mb": _peak_rss_mb(),
        })
        return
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

            # Verify read-only inputs cannot be mutated
            d_hash = hashlib.sha256(depth.tobytes()).hexdigest()
            c_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
            k_hash = hashlib.sha256(K.tobytes()).hexdigest()
            p_hash = hashlib.sha256(prior.tobytes()).hexdigest()

            try:
                packet = engine.reconstruct(depth, rgb, K, prior)

                if (hashlib.sha256(depth.tobytes()).hexdigest() != d_hash
                        or hashlib.sha256(rgb.tobytes()).hexdigest() != c_hash
                        or hashlib.sha256(K.tobytes()).hexdigest() != k_hash
                        or hashlib.sha256(prior.tobytes()).hexdigest() != p_hash):
                    raise RuntimeError("Candidate mutated read-only input arrays")

                cur_geom_fns = (
                    geometry.setup_camera,
                    geometry.depths_to_points,
                    geometry.depth_to_normal,
                    geometry.get_pointcloud,
                    geometry.build_rotation,
                    geometry.transform_to_frame,
                )
                if (engine.reconstruct is not _orig_reconstruct
                        or engine.lift is not _orig_engine_lift
                        or renderer.lift is not _orig_renderer_lift
                        or renderer.render is not _orig_renderer_render
                        or any(a is not b for a, b in zip(cur_geom_fns, _orig_geom_fns))):
                    raise RuntimeError("Candidate monkey-patched fixed pipeline functions")

                _send_obj(resp_fd, {
                    "ok": True,
                    "scan": packet[3],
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
