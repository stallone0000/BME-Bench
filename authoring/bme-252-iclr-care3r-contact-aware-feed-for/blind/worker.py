"""No phantom or labels in this interpreter."""
import io
import struct
import sys
import numpy as np

sys.path.insert(0, '/workspace')
from prepare import reconstruct

while header := sys.stdin.buffer.read(4):
    size, = struct.unpack('<I', header)
    with np.load(io.BytesIO(sys.stdin.buffer.read(size)), allow_pickle=False) as pack:
        c = dict(pack)
    for v in c.values():
        v.setflags(write=False)
    out = reconstruct(c)
    if out.shape != (len(c['tip']),12) or out.dtype.kind != 'f':
        raise ValueError("Output format")
    sys.stdout.buffer.write(out.astype('<f8').tobytes())
    sys.stdout.buffer.flush()
