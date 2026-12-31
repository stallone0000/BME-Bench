import sys, io, contextlib, types
import numpy as np

def read():
    size = int.from_bytes(sys.stdin.buffer.read(8),"little")
    return np.load(io.BytesIO(sys.stdin.buffer.read(size)),allow_pickle=False)

def emit(x):
    if type(x) is not np.ndarray or x.dtype != np.float64 or x.shape != md.shape:
        raise ValueError("Bad coordinate array")
    sys.__stdout__.buffer.write(x.tobytes())
    sys.__stdout__.buffer.flush()

with contextlib.redirect_stdout(sys.stderr):
    module = types.ModuleType("registration")
    sys.modules["registration"] = module
    model = module.__dict__
    exec(read().tobytes(), model)
    for _ in range(int(sys.argv[1])):
        data = [read() for j in range(7)]
        md = data[0]
        x, state = model['initialize'](*data)
        emit(x)
        out = model['refine'](*data, x, state, read(), read())
        emit(out)
