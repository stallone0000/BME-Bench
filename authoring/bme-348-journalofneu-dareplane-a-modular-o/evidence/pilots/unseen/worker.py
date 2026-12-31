"""Only forward released blocks to the decoder."""
import sys
import pickle
import numpy as np
sys.path.insert(0, "/workspace")
from speller import Speller

def send(*arrays):
    assert all(np.isrealobj(x) for x in arrays)
    sys.stdout.buffer.write(b''.join(np.asarray(x, dtype='<f8').tobytes() for x in arrays))
    sys.stdout.buffer.flush()

while True:
    message = pickle.load(sys.stdin.buffer)
    if message is None:
        break
    if len(message)==4:
        layout, flashes, eeg, cues = message
        board = Speller(layout)
        board.calibrate(flashes, eeg, cues)
        continue
    first, flashes, eeg = message
    if first:
        n = 0
        board.begin()
    n += 12
    p, marker, response, gain = board.observe(flashes,eeg)
    assert np.shape(p)==(63,) and type(marker) is int
    symbol = board.poll(marker)
    assert symbol == (board.key_map[marker] if marker!=-1 else None)
    if marker == -1:
        assert response is None and gain is None
        send(p,marker)
    else:
        assert np.shape(response)==(n,8)
        assert np.ndim(gain)==0
        send(p,marker,gain,response)
