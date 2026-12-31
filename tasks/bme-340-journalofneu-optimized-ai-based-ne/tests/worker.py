"""Only observations and estimates cross this process boundary."""
import contextlib
import io
import sys
import numpy as np
from threadpoolctl import threadpool_limits

sys.path.append('/workspace')
source, dest = sys.stdin.buffer, sys.stdout.buffer
with contextlib.redirect_stdout(sys.stderr):
    import scipy.linalg
    import pipeline
    with threadpool_limits(1):
        for _ in range(260):
            n = int.from_bytes(source.read(8),'little')
            with np.load(io.BytesIO(source.read(n)),allow_pickle=False) as packet:
                data = dict(packet)
            h,b = pipeline.solve(data)
            for out,shape in ((h,(3,4,30)),(b,(40,96))):
                if not isinstance(out,np.ndarray) or out.dtype.kind!='f' or out.shape!=shape:
                    raise TypeError('return floating arrays of the prescribed shape')
                dest.write(out.astype('<f8').tobytes())
            dest.flush()
