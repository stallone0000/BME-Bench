import sys, os, resource
resource.setrlimit(resource.RLIMIT_AS, (3 << 30,)*2)
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
sys.path.insert(0, os.getcwd())
import numpy as np
from wbc.runtime import Frame, Firmware
from wbc.cosserat import CosseratRobot
from wbc.control_node import Controller

shapes = [(9,)]*3 + [(), (3,3), (31,3), (14,3), (14,2,4), (14,9), (14,3,3)]
sizes = [int(np.prod(s)) for s in shapes]
def numeric(x, shape):
    x = np.asarray(x)
    assert x.shape == shape and x.dtype.kind in 'iuf'
    x = x.astype(float)
    assert np.isfinite(x).all()
    return x

original = Controller.advance
def checked(self, frame, body, drive):
    assert self is ctrl and frame is f and np.array_equal(body, B)
    calls.append(numeric(drive, (9,)))
    return original(self, frame, body, drive)
Controller.advance = checked
while True:
    buf = sys.stdin.buffer.read(8*(1+sum(sizes)))
    if not buf:
        break
    data = np.frombuffer(buf, float)
    fields = [x.reshape(s) for x,s in zip(np.split(data[1:], np.cumsum(sizes)), shapes)]
    fields[3] = float(fields[3])
    f = Frame(int(data[0]), *fields)
    if not f.k:
        robot = CosseratRobot.real()
        ctrl = Controller(robot)
    B = f.prior + numeric(robot.observe(f), (31,3))
    B.setflags(write=False)
    calls = []
    trim = numeric(ctrl.forward(f, B), (9,))
    assert len(calls) == 1
    sys.stdout.buffer.write(np.r_[B.ravel(),trim,calls[0]].tobytes())
    sys.stdout.buffer.flush()
