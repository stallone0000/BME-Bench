"""One side of the codec. The verifier runs separate persistent workers."""
import io
import sys
import struct
import numpy as np
import torch
from engine import schedule
from model import PCAEmbedder


def serve(side):
    torch.manual_seed(0)
    np.random.seed(0)
    codec = PCAEmbedder(200, 512, 20)
    process = schedule()
    while prefix := sys.stdin.buffer.read(8):
        size, = struct.unpack('<Q', prefix)
        with np.load(io.BytesIO(sys.stdin.buffer.read(size)), allow_pickle=False) as inp:
            spec = dict(inp)
        if side == 'source':
            result = [codec.encode_views(spec, spec.pop("views"))]
        else:
            code, x, t = (spec.pop(k) for k in ("code", "x", "t"))
            eps, (cov, lag, clocks) = process.condition(spec, code, x, int(t))
            result = [eps, cov, lag, clocks]
        out = io.BytesIO()
        np.savez(out, *result)
        sys.stdout.buffer.write(struct.pack('<Q', out.tell()))
        sys.stdout.buffer.write(out.getbuffer())
        sys.stdout.buffer.flush()


if __name__ == '__main__':
    serve(sys.argv[1])
