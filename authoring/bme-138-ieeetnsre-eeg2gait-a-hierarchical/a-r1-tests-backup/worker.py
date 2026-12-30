import sys
import numpy as np
sys.path.insert(0, '.')
from graph import SensorGraph
from trajectory import Trajectory

def send(x, expected_n, w):
    if (type(x) is not np.ndarray or x.shape != (expected_n, w)
            or x.dtype != np.float64 or not np.isfinite(x).all()):
        raise ValueError('invalid output')
    pipe.write(np.ascontiguousarray(x, dtype=np.float64).tobytes())

pipe = sys.stdout.buffer
sys.stdout = sys.stderr
mode = sys.argv[1]
count = int(sys.argv[2])
restore = (mode == 'restore')
for _ in range(count):
    args = [np.lib.format.read_array(sys.stdin.buffer, allow_pickle=False)
            for _ in range(6 if restore else 4)]
    expected_n = len(args[0])
    before = [x.tobytes() for x in args]
    if restore:
        pair = SensorGraph.restore(*args)
        if type(pair) is not tuple or len(pair) != 2:
            raise ValueError('expected pair')
        send(pair[0], expected_n, 12)
        send(pair[1], expected_n, 2)
    else:
        tokens, xyz, lead, atlas = args
        graph = SensorGraph(xyz, lead)
        state = {k: v.clone() for k, v in graph.state_dict().items()}
        send(Trajectory.decode(tokens, graph, lead, atlas), expected_n, 6)
        if any(not v.equal(state[k]) for k, v in graph.state_dict().items()):
            raise ValueError('graph mutation')
    if before != [x.tobytes() for x in args]:
        raise ValueError('input mutation')
