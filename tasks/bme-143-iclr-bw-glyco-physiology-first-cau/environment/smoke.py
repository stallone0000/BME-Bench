import math
from controller import Controller, ControllerInput

c = Controller(70., 40., 10., .014, 52., 10.5, 34.)
for k, g in enumerate((125., 126., float('nan'))):
    x, y, z, rate = c.act(ControllerInput(g, 5., 0., k))
    assert all(15 <= u <= 600 for u in (x,y,z))
    assert 0 <= rate <= 48 / (5*c.phys.isf_0)
print('Interface OK')
