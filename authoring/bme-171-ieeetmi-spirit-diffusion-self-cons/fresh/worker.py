"""Only acquisition inputs cross the numerical worker boundary."""
import contextlib
import sys
import numpy as np

pipe = sys.stdout.buffer
with contextlib.redirect_stdout(sys.stderr):
    sys.path.insert(0, '.')
    from sde_lib import reconstruct

    for line in sys.stdin:
        with np.load(line.strip(), allow_pickle=False) as inputs:
            img, pose = reconstruct(**inputs)
        pipe.write(img.tobytes())
        pipe.write(pose.tobytes())
        pipe.flush()
