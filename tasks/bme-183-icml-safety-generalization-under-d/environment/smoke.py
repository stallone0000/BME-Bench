import numpy as np
from bridge import Session

x = np.zeros((290, 16))
x[:, 0] = 125
x[:, 4:6] = np.stack((np.sin(np.arange(290)*np.pi/144), np.cos(np.arange(290)*np.pi/144)), axis=1)
x[:, 6:8] = 1440
x[:, 11] = 1
s = Session(x[:289])
for row in x[288:]:
    j, y = s.step(row, np.zeros(10))
    assert j.shape == (5,5) and y.shape == (25,24)
    assert np.isfinite(j).all() and np.isfinite(y).all()
print('interface OK')
