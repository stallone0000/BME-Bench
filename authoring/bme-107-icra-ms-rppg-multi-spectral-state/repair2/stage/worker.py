import io, sys, hashlib
import numpy as np
sys.path.insert(0, '/workspace')
import reader, loader
net = reader.calibrated()


def state():
    digest = hashlib.sha256()
    for tensor in net.state_dict().values():
        digest.update(tensor.numpy().tobytes())
    return digest.digest(), tuple(m.training for m in net.modules())


def receive():
    n = int(sys.stdin.buffer.readline())
    with np.load(io.BytesIO(sys.stdin.buffer.read(n)), allow_pickle=False) as z:
        return dict(z)


def send(a, shape):
    if type(a) is not np.ndarray or a.dtype.kind != 'f' or a.shape != shape:
        raise ValueError('invalid output type or dimensions')
    if not np.isfinite(a).all():
        raise ValueError('nonfinite output')
    sys.stdout.buffer.write(a.astype('<f8').tobytes())
    sys.stdout.buffer.flush()


initial = state()
for _ in range(int(sys.argv[1])):
    sample = receive()
    copy = {k:v.copy() for k,v in sample.items()}
    pulse = loader.restore(sample)
    if sample.keys()!=copy.keys() or any(not np.array_equal(sample[k],v) for k,v in copy.items()):
        raise ValueError('modified sample')
    send(pulse,(160,4))
    args = receive()
    copy = {k:v.copy() for k,v in args.items()}
    rate = net.rate(args['pulse'],args['response'])
    if state()!=initial or any(not np.array_equal(args[k],v) for k,v in copy.items()):
        raise ValueError('modified instrument or rate inputs')
    send(rate,(120,))
