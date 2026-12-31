"""Candidate worker. Runs as an unprivileged user with cwd=/workspace.

Protocol (both directions): 8-byte LE header length, JSON header, then raw
float32 C-order bytes of the arrays listed in the header.
"""
import json
import os
import struct
import sys
import traceback

RESP = os.fdopen(int(os.environ["BMEB_RESP_FD"]), "wb", buffering=0)
REQ = sys.stdin.buffer


def readn(k):
    buf = bytearray(k)
    mv = memoryview(buf)
    got = 0
    while got < k:
        n = REQ.readinto(mv[got:])
        if not n:
            return None
        got += n
    return buf


def send(head, arrays=()):
    head = dict(head)
    head["arrays"] = [[n, list(a.shape)] for n, a in arrays]
    h = json.dumps(head).encode()
    RESP.write(struct.pack("<Q", len(h)) + h)
    for _, a in arrays:
        RESP.write(memoryview(a).cast("B"))


def main():
    try:
        import numpy as np
        import torch
        sys.path.insert(0, "/workspace")
        import model  # noqa
        cls = model.GaussianBranchDisentangler
        sys.stdout.flush()
        send({"ready": True})
    except BaseException:
        send({"ready": False, "error": traceback.format_exc()[-1500:]})
        return
    while True:
        n = readn(8)
        if n is None:
            return
        (k,) = struct.unpack("<Q", bytes(n))
        head = json.loads(bytes(readn(k)).decode())
        arrs = {}
        for name, shape in head["arrays"]:
            cnt = 1
            for s in shape:
                cnt *= s
            raw = readn(4 * cnt)
            a = np.frombuffer(raw, dtype=np.float32).reshape(shape)
            a.setflags(write=False)
            arrs[name] = a
        try:
            with torch.no_grad():
                out = cls.prepare(arrs["eeg"], arrs["maps"], (arrs["ce"], arrs["cm"], arrs["cc"], arrs["cs"]))
            sys.stdout.flush()
            if not isinstance(out, tuple) or len(out) != 3:
                raise TypeError("prepare must return a tuple of length 3, got %r" % type(out))
            conv = []
            for v in out:
                if isinstance(v, torch.Tensor):
                    if v.device.type != "cpu" or not v.dtype.is_floating_point or v.is_complex():
                        raise TypeError("tensor output must be a real floating CPU tensor")
                    conv.append(np.ascontiguousarray(v.detach().to(torch.float32).numpy()).copy())
                elif isinstance(v, np.ndarray):
                    if v.dtype.kind != "f":
                        raise TypeError("ndarray output must be real floating, got %s" % v.dtype)
                    conv.append(np.ascontiguousarray(v, dtype=np.float32).copy())
                else:
                    raise TypeError("output must be ndarray or tensor, got %r" % type(v))
            del out
            send({"ok": True}, [("grid", conv[0]), ("prior", conv[1]), ("logp", conv[2])])
        except BaseException:
            try:
                sys.stdout.flush()
            except BaseException:
                pass
            send({"ok": False, "error": traceback.format_exc()[-1500:]})


main()
