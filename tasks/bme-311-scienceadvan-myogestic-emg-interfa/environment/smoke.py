import numpy as np
from pipeline import Session

frame = bytes(72*38*2)
guide = np.zeros((40, 4))
for k in range(4):
    guide[10*k+3:10*k+9, k] = 1
s = Session(50, [frame]*40, guide)
for _ in range(3):
    d, y = s.step(frame)
    assert d.shape == y.shape == (4,) and np.isfinite(y).all()
print("Interface OK")
