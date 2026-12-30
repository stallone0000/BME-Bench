import io
import sys
import struct
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from pipeline import analyze

while True:
    header = sys.stdin.buffer.read(4)
    if not header:
        break
    size, = struct.unpack('<I', header)
    with np.load(io.BytesIO(sys.stdin.buffer.read(size)), allow_pickle=False) as raw:
        args = dict(raw)
    args['cutoff'] = float(args['cutoff'])
    args['k'] = int(args['k'])
    answer = analyze(**args)
    sys.stdout.buffer.write(answer.tobytes())
    sys.stdout.buffer.flush()
