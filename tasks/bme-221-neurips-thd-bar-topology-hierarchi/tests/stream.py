"""Receive only the current observation. No generator or labels in this process."""
import contextlib
import io
import pickle
import sys
import traceback

import numpy as np


def serve():
    source, sink = sys.stdin.buffer, sys.stdout.buffer
    sys.path.insert(0, sys.argv[1])
    with contextlib.redirect_stdout(io.StringIO()):
        from model.norm_ms_quantizer import NormMSVectorQuantizer
    while True:
        try:
            reset, frame = pickle.load(source)
        except EOFError:
            return
        try:
            with contextlib.redirect_stdout(io.StringIO()) as captured:
                if reset:
                    receiver = NormMSVectorQuantizer()
                pair = receiver(frame)
            if captured.getvalue():
                raise ValueError("stdout reserved")
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise TypeError("expected P,A")
            for value, shape in zip(pair, ((142, 5), (90, 3))):
                if (not isinstance(value, np.ndarray) or value.shape != shape
                        or value.dtype != np.float64 or not value.flags.writeable):
                    raise ValueError("expected writable float64 arrays of the specified shapes")
            payload = b"".join(np.asarray(x).tobytes() for x in pair)
        except Exception:
            sink.write(b"!" + traceback.format_exc().encode()[-1024:].ljust(1024))
        else:
            sink.write(b"+" + payload)
        sink.flush()


if __name__ == "__main__":
    serve()
