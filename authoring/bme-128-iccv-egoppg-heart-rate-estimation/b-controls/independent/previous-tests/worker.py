import io
import sys
import numpy as np
sys.path.insert(0,'.')
optical = sys.argv[1]=='optical'
if optical:
    from model import forward as run
else:
    from post_process import track as run
while True:
    line = sys.stdin.buffer.readline()
    if not line:
        break
    fs = int(line)
    args = [np.load(io.BytesIO(sys.stdin.buffer.read(int.from_bytes(sys.stdin.buffer.read(8),"little"))),allow_pickle=False) for _ in range(5 if optical else 1)]
    result = run(*args,fs)
    if not isinstance(result,np.ndarray) or result.dtype.kind!='f' or result.shape!=((60*fs if optical else 27),):
        raise ValueError('output type or dimensions')
    if optical and result[-1]!=0:
        raise ValueError('padding')
    sys.stdout.buffer.write(b'RESULT'+np.asarray(result,dtype='<f8').tobytes())
    sys.stdout.buffer.flush()
