"""Batch adapter for the evaluator. stdout is reserved for responses."""
import contextlib
import io
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from pipeline import run, validate

if __name__ == '__main__':
    threadpool_limits(limits=1, user_api="blas")
    while header := sys.stdin.buffer.read(8):
        stream = io.BytesIO(sys.stdin.buffer.read(int.from_bytes(header,'little')))
        with np.load(stream,allow_pickle=False) as files:
            data = dict(files)
        with contextlib.redirect_stdout(sys.stderr):
            pins = data['pins'].copy()
            p = run(data)
            validate(p,pins)
        sys.stdout.buffer.write(np.asarray(p).tobytes())
        sys.stdout.buffer.flush()
