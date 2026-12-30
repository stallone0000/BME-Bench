"""Persistent candidate worker executed in /workspace over private pipe FDs.
Captures stdout on every candidate call to enforce zero stdout output.
"""
from __future__ import annotations

import copy
import io
import os
import pickle
import struct
import sys
import traceback


def _recv_exact(fd: int, n: int) -> bytes:
    chunks = []
    got = 0
    while got < n:
        chunk = os.read(fd, n - got)
        if not chunk:
            raise EOFError("IPC pipe closed")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def _recv_msg(fd: int):
    hdr = _recv_exact(fd, 8)
    (size,) = struct.unpack("<Q", hdr)
    payload = _recv_exact(fd, size)
    return pickle.loads(payload)


def _send_msg(fd: int, obj) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("<Q", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    total = len(view)
    while sent < total:
        n = os.write(fd, view[sent:])
        sent += n


def main() -> None:
    req_fd = int(sys.argv[1])
    resp_fd = int(sys.argv[2])

    os.chdir("/workspace")
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    # Import candidate modules while capturing stdout
    buf = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = buf
    try:
        import torch
        import relation
        import rewards
        extractor = relation.RelationExtractor()
        import_stdout = buf.getvalue()
        _send_msg(resp_fd, {
            "ok": True,
            "stdout": import_stdout,
            "relation_file": getattr(relation, "__file__", ""),
            "rewards_file": getattr(rewards, "__file__", ""),
            "is_nn_module": isinstance(extractor, torch.nn.Module),
            "active_namespace": getattr(extractor, "_active_namespace", None),
            "has_ff": hasattr(extractor, "_relation_feedforwards") and "findings" in extractor._relation_feedforwards,
            "has_scorer": hasattr(extractor, "_relation_scorers") and "findings" in extractor._relation_scorers,
        })
    except Exception:
        _send_msg(resp_fd, {
            "ok": False,
            "stdout": buf.getvalue(),
            "error": traceback.format_exc(),
        })
        return
    finally:
        sys.stdout = old_stdout

    while True:
        try:
            msg = _recv_msg(req_fd)
        except EOFError:
            break

        cmd = msg.get("cmd")
        if cmd == "shutdown":
            _send_msg(resp_fd, {"ok": True})
            break

        buf = io.StringIO()
        sys.stdout = buf
        try:
            if cmd == "score":
                out = extractor.score(msg["embeddings"], msg["mentions"])
                res = out.detach().cpu().tolist()
                _send_msg(resp_fd, {"ok": True, "result": res, "stdout": buf.getvalue()})
            elif cmd == "legacy_reward":
                hyp = msg["hyp"]
                ref = msg["ref"]
                level = msg["level"]
                check_mut = msg.get("check_mutation", False)
                hyp_orig = copy.deepcopy(hyp) if check_mut else None
                ref_orig = copy.deepcopy(ref) if check_mut else None
                res = rewards.compute_reward(hyp, ref, level)
                mutated = check_mut and (hyp != hyp_orig or ref != ref_orig)
                _send_msg(resp_fd, {
                    "ok": True,
                    "result": res,
                    "mutated": mutated,
                    "stdout": buf.getvalue(),
                })
            elif cmd == "audit_batch":
                pairs = msg["pairs"]
                check_mut = msg.get("check_mutation", False)
                results = []
                types_ok = True
                mutated = False
                for hyp, ref in pairs:
                    if check_mut:
                        hyp_orig = copy.deepcopy(hyp)
                        ref_orig = copy.deepcopy(ref)
                    out = rewards.compute_reward(hyp, ref, "audit")
                    if (
                        type(out) is not list
                        or len(out) != 3
                        or not all(type(v) is int for v in out)
                    ):
                        types_ok = False
                    if check_mut and (hyp != hyp_orig or ref != ref_orig):
                        mutated = True
                    results.append(out)
                _send_msg(resp_fd, {
                    "ok": True,
                    "results": results,
                    "types_ok": types_ok,
                    "mutated": mutated,
                    "stdout": buf.getvalue(),
                })
            elif cmd == "decode":
                report = msg["report"]
                check_mut = msg.get("check_mutation", False)
                rep_orig = copy.deepcopy(report) if check_mut else None
                if msg.get("fresh_instance", False):
                    inst = relation.RelationExtractor()
                    out = inst.decode(report)
                else:
                    out = extractor.decode(report)
                mutated = check_mut and (report != rep_orig)
                _send_msg(resp_fd, {
                    "ok": True,
                    "result": out,
                    "mutated": mutated,
                    "stdout": buf.getvalue(),
                })
            else:
                _send_msg(resp_fd, {"ok": False, "error": f"Unknown cmd: {cmd}", "stdout": buf.getvalue()})
        except Exception:
            _send_msg(resp_fd, {
                "ok": False,
                "error": traceback.format_exc(),
                "stdout": buf.getvalue(),
            })
        finally:
            sys.stdout = old_stdout


if __name__ == "__main__":
    main()
