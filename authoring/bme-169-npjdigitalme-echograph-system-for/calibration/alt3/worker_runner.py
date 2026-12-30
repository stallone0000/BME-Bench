"""Isolated persistent candidate worker for Role B blind verification.

Communicates exclusively over dedicated binary pipe FDs passed on argv so that
stdout remains clean and any stray candidate stdout write is detected.
"""
from __future__ import annotations

import contextlib
import copy
import io
import os
import pickle
import struct
import sys
import traceback


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("Unexpected EOF on worker pipe")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(stream):
    header = _read_exact(stream, 4)
    (length,) = struct.unpack("!I", header)
    payload = _read_exact(stream, length)
    return pickle.loads(payload)


def _send_msg(stream, obj) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("!I", len(payload)))
    stream.write(payload)
    stream.flush()


def main() -> int:
    r_fd = int(sys.argv[1])
    w_fd = int(sys.argv[2])
    in_stream = os.fdopen(r_fd, "rb", buffering=0)
    out_stream = os.fdopen(w_fd, "wb", buffering=0)

    # Ensure /workspace is first on sys.path
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    model = None
    rewards_mod = None
    torch_mod = None

    while True:
        try:
            req = _recv_msg(in_stream)
        except EOFError:
            return 0

        cmd = req["cmd"]
        if cmd == "shutdown":
            _send_msg(out_stream, {"ok": True})
            return 0

        cap_out = io.StringIO()
        try:
            with contextlib.redirect_stdout(cap_out):
                if cmd == "init":
                    import torch
                    import relation
                    import rewards

                    torch_mod = torch
                    rewards_mod = rewards
                    if not hasattr(relation, "RelationExtractor"):
                        raise AttributeError("relation.RelationExtractor missing")
                    if not issubclass(relation.RelationExtractor, torch.nn.Module):
                        raise TypeError("RelationExtractor must remain a torch.nn.Module")
                    model = relation.RelationExtractor()
                    if not isinstance(model, torch.nn.Module):
                        raise TypeError("RelationExtractor() instance is not torch.nn.Module")
                    res = {"is_nn_module": True}

                elif cmd == "score":
                    out = model.score(req["embeddings"], req["mentions"])
                    res = {
                        "dtype": str(out.dtype),
                        "shape": list(out.shape),
                        "values": out.detach().cpu().to(torch_mod.float64).tolist(),
                    }

                elif cmd == "legacy_reward":
                    hyp = req["hyp"]
                    ref = req["ref"]
                    level = req["level"]
                    hyp_orig = copy.deepcopy(hyp)
                    ref_orig = copy.deepcopy(ref)
                    val = rewards_mod.compute_reward(hyp, ref, level)
                    mutated = (hyp != hyp_orig) or (ref != ref_orig)
                    res = {"value": val, "mutated": mutated}

                elif cmd == "audit":
                    hyp = req["hyp"]
                    ref = req["ref"]
                    check_mut = bool(req.get("check_mutation", True))
                    if check_mut:
                        hyp_orig = copy.deepcopy(hyp)
                        ref_orig = copy.deepcopy(ref)
                    val = rewards_mod.compute_reward(hyp, ref, "audit")
                    mutated = False
                    if check_mut:
                        mutated = (hyp != hyp_orig) or (ref != ref_orig)
                    type_ok = (
                        type(val) is list
                        and len(val) == 3
                        and all(type(x) is int for x in val)
                    )
                    res = {
                        "value": val,
                        "type_ok": type_ok,
                        "type_desc": (
                            f"{type(val).__name__}"
                            if type(val) is not list
                            else f"list[{','.join(type(x).__name__ for x in val)}]"
                        ),
                        "mutated": mutated,
                    }

                elif cmd == "decode":
                    report = req["report"]
                    check_mut = bool(req.get("check_mutation", False))
                    if check_mut:
                        report_orig = copy.deepcopy(report)
                    val = model.decode(report)
                    mutated = False
                    if check_mut:
                        mutated = (report != report_orig)
                    # Validate exact primitive Python container/int types here before pickling
                    # (pickle preserves exact types, including bool vs int and numpy.int64!)
                    res = {"value": val, "mutated": mutated}

                else:
                    raise ValueError(f"Unknown command: {cmd}")

            leaked = cap_out.getvalue()
            _send_msg(out_stream, {"ok": True, "result": res, "stdout": leaked})

        except Exception as exc:
            leaked = cap_out.getvalue()
            _send_msg(
                out_stream,
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "stdout": leaked,
                },
            )


if __name__ == "__main__":
    raise SystemExit(main())
