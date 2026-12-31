"""Candidate process. Only public inputs cross this boundary."""

import sys
import os
import numpy as np
import torch

source = sys.stdin.buffer
sink = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)
sys.path.insert(0, "/tests")
from channel import send, receive

sys.path.insert(0, "/workspace")
import survival


def readonly(x):
    a = x.copy(order="C")
    a.flags.writeable = False
    return a


def run(op, args):
    if op == "loss":
        model = survival.CoxLoss()
        assert isinstance(model, torch.nn.Module)
        tensors = list(map(torch.tensor, args))
        return np.array(
            [model(*tensors).item(), model.neg_par_log_likelihood(*tensors).item()]
        )
    if op == "calibrate":
        b, h = survival.CoxLoss().calibrate(*map(readonly, args))
        assert np.ndim(b) == 0 and np.shape(h) == (3,)
        assert all(np.asarray(v).dtype.kind in "iuf" for v in (b, h))
        return np.array([b, *h], dtype=float)
    if hasattr(survival, "restore_joint"):
        result = survival.restore_joint(*map(readonly, args))
    else:
        rows = [survival.restore(*(readonly(a[:, m]) for a in args)) for m in range(3)]
        assert all(isinstance(y, np.ndarray) and y.dtype == np.float64 for y in rows)
        result = np.stack(rows, 1)
    assert isinstance(result, np.ndarray) and result.dtype == np.float64
    return result


while line := source.readline():
    op = line.decode().strip()
    inputs = [receive(source) for _ in range(3 if op == "restore" else 2)]
    send(sink, run(op, inputs))
    sink.flush()
