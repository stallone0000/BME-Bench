import io
import contextlib
import sys
import numpy as np

sys.path.insert(0, ".")
with contextlib.redirect_stdout(sys.stderr):
    import runner


def check(x, shape):
    if type(x) is not np.ndarray or x.shape != shape or x.dtype.kind != 'f':
        raise ValueError("Expected floating array of shape "+str(shape))
    return np.ascontiguousarray(x, dtype='<f8')


stream = io.BytesIO(sys.stdin.buffer.read())
for _ in range(int(sys.argv[1])):
    arrays = [np.load(stream,allow_pickle=False) for i in range(5)]
    for a in arrays:
        a.flags.writeable = False
    n = len(arrays[0])
    with contextlib.redirect_stdout(sys.stderr):
        s = check(runner.recover(*arrays[:3]), (n,2,2,2,128))
        s.flags.writeable = False
        p = check(runner.confidence(*arrays[3:],s), (n,))
    sys.stdout.buffer.write(s.tobytes())
    sys.stdout.buffer.write(p.tobytes())
