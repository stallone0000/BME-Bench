import numpy as np
from stream import track

x = np.broadcast_to(np.array([[18],[26]], np.float32), (2,48))
image = np.full((48,48), .5, np.float32)
for out in track([(float(i/16),image,x) for i in range(10)]):
    assert out.shape == (2,48)
print('Interface OK')
