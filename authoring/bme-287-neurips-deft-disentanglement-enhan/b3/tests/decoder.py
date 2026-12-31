"""Isolated fixed deployment process (trusted). Same framing as worker.py."""
import importlib.util
import json
import struct
import sys

import numpy as np
import torch

spec = importlib.util.spec_from_file_location("bmeb_fixed_model", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
IN = sys.stdin.buffer
OUT = sys.stdout.buffer


def readn(k):
    buf = bytearray(k)
    mv = memoryview(buf)
    got = 0
    while got < k:
        n = IN.readinto(mv[got:])
        if not n:
            return None
        got += n
    return buf


def send(head, arrays=()):
    head = dict(head)
    head["arrays"] = [[n, list(a.shape)] for n, a in arrays]
    h = json.dumps(head).encode()
    OUT.write(struct.pack("<Q", len(h)) + h)
    for _, a in arrays:
        OUT.write(memoryview(np.ascontiguousarray(a, dtype=np.float32)).cast("B"))
    OUT.flush()


torch.set_num_threads(1)
while True:
    n = readn(8)
    if n is None:
        break
    (k,) = struct.unpack("<Q", bytes(n))
    head = json.loads(bytes(readn(k)).decode())
    arrs = {}
    for name, shape in head["arrays"]:
        cnt = int(np.prod(shape))
        arrs[name] = np.frombuffer(readn(4 * cnt), dtype=np.float32).reshape(shape).copy()
    try:
        torch.manual_seed(0)
        m = mod.GaussianBranchDisentangler(6, num_transition_components=2, remove_gate_init=6).eval()
        c, s = m.decode(torch.from_numpy(arrs["grid"]), torch.from_numpy(arrs["prior"]),
                        torch.from_numpy(arrs["logp"]))
        send({"ok": True}, [("c", c.detach().float().numpy()), ("s", s.detach().float().numpy())])
    except BaseException as ex:  # noqa
        send({"ok": False, "error": repr(ex)[-800:]})
