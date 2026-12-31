"""Array-only transport for one reconstruction stage."""
import io
import sys
import numpy as np

channel = sys.stdout.buffer
sys.stdout = sys.stderr
sys.path.append('/workspace')
from model import SpectrogramEncoder, VolumeDecoder

fn = SpectrogramEncoder().restore if sys.argv[1]=='restore' else VolumeDecoder().calibrate
while True:
    hdr = sys.stdin.buffer.read(8)
    if not hdr:
        break
    with np.load(io.BytesIO(sys.stdin.buffer.read(int.from_bytes(hdr,'little'))),
                 allow_pickle=False) as arrays:
        args = list(arrays.values())
    value = fn(*args)
    shape = ((args[0].shape[0],len(args[2]),args[0].shape[-1]) if sys.argv[1]=='restore'
             else (len(args[0])-len(args[2]),len(args[1])))
    if not (isinstance(value,np.ndarray) and value.dtype in (np.float32,np.float64)
            and value.shape==shape):
        raise ValueError("invalid stage result")
    channel.write(np.ascontiguousarray(value,dtype='<f8').tobytes())
    channel.flush()
