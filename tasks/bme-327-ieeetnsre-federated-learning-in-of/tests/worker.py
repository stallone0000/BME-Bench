"""Isolated client and server slots. No test data enters this process."""
import sys
import numpy as np
import threadpoolctl
threads = threadpoolctl.threadpool_limits(limits=1)
sys.path.insert(0, '/workspace')
from fl_sim_client import Client
from fl_sim_server import Server

def dispatch():
    if sys.argv[1] == 'server':
        w = np.frombuffer(sys.stdin.buffer.read(8*128*8), '<f8').reshape(8,2,64)
        out = Server().execute_FL_loop(w.copy())
    else:
        data = np.frombuffer(sys.stdin.buffer.read(8*(68*1200+128)), '<f8')
        block = data[:-128].reshape(68,1200).copy()
        out = Client().execute_training_loop(block[:64],block[64:66],block[66:],data[-128:].reshape(2,64).copy())
    assert isinstance(out, np.ndarray) and out.shape == (2,64) and out.dtype == np.float64
    sys.stdout.buffer.write(out.astype('<f8').tobytes())
    sys.stdout.buffer.flush()

while sys.stdin.buffer.peek(1):
    dispatch()
