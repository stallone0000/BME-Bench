import sys
import numpy as np

sys.path.insert(0, '.')
from wbc.runtime import Frame, P, C
from wbc.cosserat import CosseratRobot
from wbc.control_node import Controller

shapes = [(), (9,), (9,), (9,), (), (3,3), (31,3), (P,3), (P,2,4), (C,9), (C,3,3)]
size = sum(int(np.prod(s)) for s in shapes)
while packet := sys.stdin.buffer.read(8 * size):
    data = np.frombuffer(packet, '<f8')
    parts = []
    for s in shapes:
        n = int(np.prod(s))
        parts.append(data[:n].reshape(s) if s else float(data[0]))
        data = data[n:]
    frame = Frame(int(parts[0]), *parts[1:])
    if frame.k == 0:
        robot = CosseratRobot.real()
        ctrl = Controller(robot)
    correction = np.asarray(robot.observe(frame), dtype='<f8')
    if correction.shape != (31,3):
        raise ValueError('observe layout')
    body = frame.prior + correction
    body.flags.writeable = False
    trim = np.asarray(ctrl.forward(frame, body), dtype='<f8')
    if trim.shape != (9,):
        raise ValueError('trim layout')
    sys.stdout.buffer.write(correction.tobytes() + trim.tobytes())
    sys.stdout.buffer.flush()
