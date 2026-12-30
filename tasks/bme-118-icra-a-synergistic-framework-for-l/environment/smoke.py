import numpy as np
from wbc.runtime import Firmware, Frame, C, P
from wbc.cosserat import CosseratRobot
from wbc.control_node import Controller

fw = Firmware()
q = np.zeros(9)
robot = CosseratRobot.real()
marks = robot.shape(q)[0, 10::10] * 1000.
f = Frame(0, q, q, np.full(9, .6), .04905, marks, fw.predict(q),
          np.tile(marks[-1], (P, 1)), np.tile([60., 60., 70., 10.], (P, 2, 1)),
          np.tile(q, (C, 1)), np.tile(marks, (C, 1, 1)), np.array([0., 0., 1.]), marks[:2])
ctrl = Controller(robot)
corr = np.asarray(robot.observe(f))
assert corr.shape == (31, 3) and np.isfinite(corr).all()
body = f.prior + corr
trim = np.asarray(ctrl.forward(f, body))
assert trim.shape == (9,) and np.isfinite(trim).all()
print('interface OK')
