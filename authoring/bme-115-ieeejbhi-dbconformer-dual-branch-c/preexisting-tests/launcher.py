"""Import numerical libraries once, then fork before any workspace import."""
import os
import sys
import runpy
import torch
import scipy.ndimage
import scipy.optimize

torch.set_num_threads(1)
while os.read(0, 1) == b'S':
    pid = os.fork()
    if not pid:
        runpy.run_path('/tests/worker.py', run_name='__main__')
        sys.stdout.buffer.flush()
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    if status:
        sys.exit(1)
    os.write(1, b'D')
