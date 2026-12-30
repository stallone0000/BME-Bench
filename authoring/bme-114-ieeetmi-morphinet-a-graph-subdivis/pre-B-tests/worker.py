"""One inference interpreter. Only observations cross the input pipe."""
import io
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
output = sys.stdout.buffer
sys.stdout = sys.stderr
from driver import run

while True:
    size = sys.stdin.buffer.read(8)
    if not size:
        break
    buf = sys.stdin.buffer.read(int.from_bytes(size, 'little'))
    with np.load(io.BytesIO(buf), allow_pickle=False) as data:
        c, d = run(dict(data))
    output.write(c.tobytes())
    output.write(d.tobytes())
    output.flush()
