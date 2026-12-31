import sys
import numpy as np
sys.path.insert(0, '/workspace')
from pipeline import Session

src, dst = sys.stdin.buffer, sys.stdout.buffer
sys.stdout = sys.stderr
size = 72*38*2
while header := src.readline():
    mains, n, length = map(int,header.split())
    labels = np.frombuffer(src.read(n*32),'<f8').reshape(n,4).copy()
    session = Session(mains, (src.read(size) for i in range(n)), labels)
    for _ in range(length):
        drive, pose = session.step(src.read(size))
        dst.write(np.asarray([drive,pose],'<f8').tobytes())
        dst.flush()
    del session
