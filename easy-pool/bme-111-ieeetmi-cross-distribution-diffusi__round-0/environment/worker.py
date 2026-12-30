"""Adapter for process-isolated calls into the editable engine."""
import io
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from geometry import setup
from leapCT import CTReconstructor


def read_array(shape):
    raw = sys.stdin.buffer.read(int(np.prod(shape))*8)
    return np.frombuffer(raw,dtype='<f8').reshape(shape).copy()


def emit(v,shape):
    ar = np.asarray(v)
    if ar.shape != shape or ar.dtype.kind not in 'fiu' or not np.isfinite(ar).all():
        raise ValueError('bad numerical response')
    sys.stdout.buffer.write(ar.astype('<f8',copy=False).tobytes())
    sys.stdout.buffer.flush()


def main():
    while True:
        header = sys.stdin.buffer.read(8)
        if not header:
            return
        with np.load(io.BytesIO(sys.stdin.buffer.read(int.from_bytes(header,'little'))),
                     allow_pickle=False) as file:
            data = setup(dict(file))
        n = int(data['n'])
        image = (2,n,n)
        sino = data['y'].shape
        engine = CTReconstructor(data)
        for stage in range(4):
            x,d,b,t,g = engine.apply_data_consistency(read_array(image),stage)
            emit(x,image)
            emit(d,sino[:2])
            emit(b,(sino[2],))
            emit(t,())
            emit(g,())
            emit(engine.A(read_array(image)),sino)
            emit(engine.AT(read_array(sino)),image)
            sys.stdout.buffer.flush()


if __name__=='__main__':
    main()
