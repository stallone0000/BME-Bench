import numpy as np
from local.features import front_end
from local.clustering import Session

rng = np.random.default_rng(72)
x = front_end().extract_features(rng.normal(size=(6000, 16)))
model = Session()
tags = model.fit((x - x.mean(0)) / x.std(0))
assert tags.shape == (600,) and tags.dtype == np.uint8 and (tags <= 1).all()
for flag in (False, True):
    bit = model.step(np.zeros(16), flag)
    assert type(bit) is int and bit in (0, 1) and not (flag and bit)
print("interface OK")
