import sys
import numpy as np
from local.clustering import Session

source, sink = sys.stdin.buffer, sys.stdout.buffer
while header := source.read(8):
    n, m = np.frombuffer(header, '<u4')
    model = Session()
    tags = model.fit(np.frombuffer(source.read(int(n)*128), '<f8').reshape(-1,16))
    if type(tags) is not np.ndarray or tags.shape != (n,) or tags.dtype != np.uint8 or tags.max() > 1:
        raise ValueError('invalid calibration mask')
    sink.write(tags.tobytes())
    sink.flush()
    for _ in range(m):
        packet = source.read(129)
        bit = model.step(np.frombuffer(packet, '<f8', count=16), bool(packet[128]))
        if type(bit) is not int or bit not in (0,1) or (packet[128] and bit):
            raise ValueError('invalid gate or interlock violation')
        sink.write(bytes((bit,)))
        sink.flush()
