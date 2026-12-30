"""Persistent isolated worker executing candidate src.review.review."""
import hashlib
import io
import os
import pickle
import resource
import struct
import sys
import traceback

# Keep /workspace on import path and remove any verifier directory from sys.path.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p) != _THIS_DIR]
if "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")

# Reserve original binary stdin/stdout fds for IPC so candidate prints cannot corrupt protocol.
_IN_FD = os.dup(0)
_OUT_FD = os.dup(1)
os.dup2(2, 1)
sys.stdout = sys.stderr

_IN_PIPE = os.fdopen(_IN_FD, "rb", buffering=0)
_OUT_PIPE = os.fdopen(_OUT_FD, "wb", buffering=0)


def _read_exact(pipe, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = pipe.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg():
    hdr = _read_exact(_IN_PIPE, 8)
    if hdr is None:
        return None
    (size,) = struct.unpack("!Q", hdr)
    payload = _read_exact(_IN_PIPE, size)
    if payload is None:
        return None
    return pickle.loads(payload)


def _send_msg(obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    _OUT_PIPE.write(struct.pack("!Q", len(data)))
    _OUT_PIPE.write(data)
    _OUT_PIPE.flush()


def _array_digest(arr):
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("ascii"))
    h.update(str(arr.dtype).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def _panel_digest(panel):
    h = hashlib.sha256()
    h.update(b"train" if panel.training else b"eval")
    for k in sorted(panel.state_dict().keys()):
        v = panel.state_dict()[k].detach().cpu().numpy()
        h.update(k.encode("utf-8"))
        h.update(v.tobytes())
    return h.hexdigest()


def main():
    import numpy as np
    import torch

    torch.set_num_threads(1)
    try:
        from src import models as _m_models
        from src import panel as _m_panel
        from src import review as _m_review
    except Exception:
        _send_msg({"ok": False, "error": "import_error", "traceback": traceback.format_exc()})
        return

    _send_msg({
        "ok": True,
        "ready": True,
        "review_file": os.path.abspath(_m_review.__file__),
        "panel_file": os.path.abspath(_m_panel.__file__),
        "models_file": os.path.abspath(_m_models.__file__),
    })

    while True:
        req = _recv_msg()
        if req is None or req.get("cmd") == "quit":
            break
        if req.get("cmd") != "review":
            _send_msg({"ok": False, "error": f"unknown_cmd:{req.get('cmd')}"})
            continue

        try:
            state = req["state"]
            val_preds = req["val_preds"]
            labels = req["labels"]
            image_np = req["image"]
            chart_np = req["chart"]
            regions = req["regions"]
            mass = req["mass"]
            k = int(req["k"])
            check_hooks = bool(req.get("check_hooks", False))
            check_immut = bool(req.get("check_immut", False))

            panel = _m_review.restore(state)
            image = torch.from_numpy(image_np.copy())
            chart = torch.from_numpy(chart_np.copy())
            val_preds_c = val_preds.copy()
            labels_c = labels.copy()
            regions_c = regions.copy()
            mass_c = mass.copy()

            pre_digests = None
            if check_immut:
                pre_digests = {
                    "panel": _panel_digest(panel),
                    "val_preds": _array_digest(val_preds_c),
                    "labels": _array_digest(labels_c),
                    "image": _array_digest(image.numpy()),
                    "chart": _array_digest(chart.numpy()),
                    "regions": _array_digest(regions_c),
                    "mass": _array_digest(mass_c),
                }

            hook_counts = {"fixed": 0, "joint": 0}
            handles = []
            if check_hooks:
                def _mk(name):
                    def _hk(_mod, _inp, _out):
                        hook_counts[name] += 1
                    return _hk
                handles.append(panel.fixed.register_forward_hook(_mk("fixed")))
                handles.append(panel.joint.register_forward_hook(_mk("joint")))

            try:
                out = _m_review.review(
                    panel, val_preds_c, labels_c, image, chart, regions_c, mass_c, k
                )
            finally:
                for hd in handles:
                    hd.remove()

            immut_ok = True
            mutated = []
            if check_immut and pre_digests is not None:
                post_digests = {
                    "panel": _panel_digest(panel),
                    "val_preds": _array_digest(val_preds_c),
                    "labels": _array_digest(labels_c),
                    "image": _array_digest(image.numpy()),
                    "chart": _array_digest(chart.numpy()),
                    "regions": _array_digest(regions_c),
                    "mass": _array_digest(mass_c),
                }
                for key, val in pre_digests.items():
                    if post_digests[key] != val:
                        immut_ok = False
                        mutated.append(key)

            if not isinstance(out, (tuple, list)) or len(out) != 4:
                _send_msg({
                    "ok": False,
                    "error": f"invalid_return_tuple:type={type(out).__name__}",
                })
                continue

            meta = []
            arrays = []
            for item in out:
                is_np = isinstance(item, np.ndarray)
                meta.append({
                    "is_ndarray": is_np,
                    "dtype": str(item.dtype) if is_np else type(item).__name__,
                    "shape": tuple(item.shape) if is_np else None,
                })
                arrays.append(item if is_np else None)

            rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            _send_msg({
                "ok": True,
                "meta": meta,
                "arrays": arrays,
                "hook_counts": hook_counts,
                "immut_ok": immut_ok,
                "mutated": mutated,
                "rss_kb": int(rss_kb),
            })
        except Exception:
            _send_msg({
                "ok": False,
                "error": "runtime_exception",
                "traceback": traceback.format_exc(),
            })


if __name__ == "__main__":
    main()
