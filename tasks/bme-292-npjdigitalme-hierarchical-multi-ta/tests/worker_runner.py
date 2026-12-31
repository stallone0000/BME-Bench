"""Isolated worker process communicating over binary stdin/stdout transport."""
import os
import pickle
import resource
import struct
import sys
import traceback

import numpy as np
import torch

MAGIC = b"BME292OK"


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return b""
        buf.extend(chunk)
    return bytes(buf)


def _send_msg(out_stream, obj: dict) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    out_stream.write(MAGIC + struct.pack("<I", len(payload)) + payload)
    out_stream.flush()


def _recv_msg(in_stream):
    hdr = _read_exact(in_stream, 4)
    if not hdr:
        return None
    (n,) = struct.unpack("<I", hdr)
    payload = _read_exact(in_stream, n)
    if len(payload) != n:
        return None
    return pickle.loads(payload)


def main() -> None:
    workspace = sys.argv[1]
    sys.path.insert(0, workspace)
    torch.set_num_threads(min(2, torch.get_num_threads()))

    in_stream = sys.stdin.buffer
    out_stream = sys.stdout.buffer

    try:
        from normalization import FoldStandardizer
        from losses import HierarchyConsistencyLoss
    except Exception as exc:
        _send_msg(out_stream, {
            "ok": False,
            "error": f"Import failed: {type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        })
        return

    _send_msg(out_stream, {"ok": True, "cwd": os.getcwd()})

    while True:
        req = _recv_msg(in_stream)
        if req is None:
            break
        cmd = req.get("cmd")
        if cmd == "EXIT":
            _send_msg(out_stream, {"ok": True})
            break
        elif cmd == "INTERFACE_CHECK":
            try:
                train_arr = req["train_arr"]
                test_arr = req["test_arr"]
                fs = FoldStandardizer()
                transformed = fs.fit_transform(train_arr)
                transformed_test = fs.transform(test_arr)
                sd = fs.state_dict()
                fs2 = FoldStandardizer().load_state_dict(sd)
                transformed_test2 = fs2.transform(test_arr)

                hcl = HierarchyConsistencyLoss(1.0).double()
                b_l = torch.from_numpy(req["b_logits"]).double()
                c_l = torch.from_numpy(req["c_logits"]).double()
                f_l = torch.from_numpy(req["f_logits"]).double()
                hcl_val = float(hcl(b_l, c_l, f_l).item())

                _send_msg(out_stream, {
                    "ok": True,
                    "scope": getattr(fs, "scope", None),
                    "transformed": transformed,
                    "transformed_test": transformed_test,
                    "transformed_test2": transformed_test2,
                    "state_dict": sd,
                    "hcl_val": hcl_val,
                    "fine_to_coarse": dict(getattr(HierarchyConsistencyLoss, "FINE_TO_COARSE", {})),
                    "coarse_to_binary": dict(getattr(HierarchyConsistencyLoss, "COARSE_TO_BINARY", {})),
                })
            except Exception as exc:
                _send_msg(out_stream, {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                })
        elif cmd == "RESTORE":
            try:
                stride = req["stride"].copy()
                walk = req["walk"].copy()
                inst = FoldStandardizer()
                res = inst.restore(stride, walk)
                is_ndarray = isinstance(res, np.ndarray)
                dtype_str = str(res.dtype) if is_ndarray else type(res).__name__
                is_floating = bool(is_ndarray and np.issubdtype(res.dtype, np.floating))
                arr = np.asarray(res, dtype=np.float64) if is_ndarray else None
                _send_msg(out_stream, {
                    "ok": True,
                    "is_ndarray": is_ndarray,
                    "is_floating": is_floating,
                    "dtype": dtype_str,
                    "shape": tuple(res.shape) if is_ndarray else None,
                    "arr": arr,
                })
            except Exception as exc:
                _send_msg(out_stream, {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                })
        elif cmd == "RECONCILE":
            try:
                heads = {k: v.copy() for k, v in req["heads"].items()}
                inst = HierarchyConsistencyLoss()
                res = inst.reconcile(heads)
                if not isinstance(res, (tuple, list)) or len(res) != 3:
                    _send_msg(out_stream, {
                        "ok": True,
                        "valid_tuple": False,
                        "got_type": type(res).__name__,
                        "got_len": len(res) if hasattr(res, "__len__") else None,
                    })
                else:
                    items = []
                    for item in res:
                        is_nd = isinstance(item, np.ndarray)
                        items.append({
                            "is_ndarray": is_nd,
                            "is_floating": bool(is_nd and np.issubdtype(item.dtype, np.floating)),
                            "dtype": str(item.dtype) if is_nd else type(item).__name__,
                            "shape": tuple(item.shape) if is_nd else None,
                            "arr": np.asarray(item, dtype=np.float64) if is_nd else None,
                        })
                    _send_msg(out_stream, {
                        "ok": True,
                        "valid_tuple": True,
                        "items": items,
                    })
            except Exception as exc:
                _send_msg(out_stream, {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                })
        elif cmd == "MEM_INFO":
            ru = resource.getrusage(resource.RUSAGE_SELF)
            _send_msg(out_stream, {
                "ok": True,
                "maxrss_kb": int(ru.ru_maxrss),
            })
        else:
            _send_msg(out_stream, {"ok": False, "error": f"Unknown cmd: {cmd}"})


if __name__ == "__main__":
    main()
