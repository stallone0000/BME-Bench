"""Binary transport between the simulator and the local controller."""
import sys
import numpy as np
sys.path.insert(0, '/workspace')
from bridge import Session

def run():
    source, output = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr
    while True:
        buf = source.read(289*16*8)
        if not buf:
            break
        session = Session(np.frombuffer(buf,dtype='<f8').reshape(289,16))
        for _ in range(144):
            step = np.frombuffer(source.read(26*8),dtype='<f8')
            scores, paths = session.step(step[:16].copy(),step[16:].copy())
            output.write(scores.astype('<f8').tobytes()+paths.astype('<f8').tobytes())
            output.flush()

if __name__ == '__main__':
    run()
