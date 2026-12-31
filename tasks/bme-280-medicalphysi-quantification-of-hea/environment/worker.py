"""Serial adapter for the single-scan contour recovery call."""
import io
import sys
import numpy as np

if __name__ == '__main__':
    stream, out = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr
    import helpers
    from pipeline import validate
    while header := stream.read(8):
        raw = stream.read(int.from_bytes(header, 'little'))
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            case = dict(data)
        r = validate(helpers.recover(case), case)
        out.write(r.astype('<f8', copy=False).tobytes())
        out.flush()
