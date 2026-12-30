import numpy as np
import decoder
from context import broadcast, features

image = np.ones((1, 16, 32, 3)) * .4
bank = np.ones((2, 4, 4))
heads = np.zeros((2, 2, 13))
case = dict(image=image, mixing=np.eye(3), sigma=np.ones(2),
            base=np.full((1, 16, 2), [20., 10.]),
            labels=np.full((1, 16, 2, 32), -1, dtype=np.int8),
            x=features(image, bank[0], bank[1], 0),
            local=heads, remote=broadcast(bank[0], bank, heads, [1, 1], 0))
case['labels'][0, 0, :, 4] = 1
case['labels'][0, 0, :, 25] = 0
w = decoder.calibrate(case)
d = decoder.refine(case, w)
for k, value in [('local', w), ('base', d)]:
    assert isinstance(value, np.ndarray) and value.dtype == np.float64
    assert value.shape == case[k].shape and np.isfinite(value).all()
print('interface OK')
