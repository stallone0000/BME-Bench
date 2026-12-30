"""Evaluate the submitted hooks with read access to the workspace only."""
import ctypes
import io
import os
import struct
import sys


def confine():
    # Linux Landlock. Drop access to verifier assets before importing the submission.
    libc = ctypes.CDLL(None, use_errno=True)
    def check(value):
        if value < 0:
            raise OSError(ctypes.get_errno(), 'filesystem isolation')
        return value
    rules = check(libc.syscall(444, ctypes.byref(ctypes.c_uint64((1<<13)-1)), 8, 0))
    for root in ['/usr', '/etc', '/dev', '/sys', '/workspace']:
        with_fd = os.open(root, os.O_PATH)
        rule = struct.pack('=Qi', 1|4|8, with_fd)
        check(libc.syscall(445, rules, 1, rule, 0))
        os.close(with_fd)
    check(libc.syscall(446, rules, 0))
    os.close(rules)


import numpy as np
import torch
torch.set_num_threads(1)
torch.manual_seed(0)
np.random.seed(0)
confine()
sys.path.insert(0, '/workspace')
from train_utils.model_handler import FusionGenerator
from train_utils.data_loader import FusionDataset

while size := sys.stdin.buffer.read(4):
    packet = sys.stdin.buffer.read(int.from_bytes(size,'little'))
    with np.load(io.BytesIO(packet),allow_pickle=False) as raw:
        record = dict(raw)
    n = len(record['e_value'])
    e,r,d = FusionGenerator.condition(FusionDataset.demix(record))
    for value,length in zip((e,r,d),(n,n,5)):
        value = np.asarray(value)
        if value.shape != (length,) or value.dtype.kind not in 'fiu':
            raise ValueError('expected a real vector of length %d'%length)
        sys.stdout.buffer.write(value.astype('<f8').tobytes())
    sys.stdout.buffer.flush()
