import numpy as np
from arraycore.pipeline import sort_epoch

rng = np.random.default_rng(12)
raw = rng.integers(-10, 11, (20000,16), dtype=np.int16)
sites = np.column_stack([np.zeros(16), np.arange(16)*15]).astype('f')
ref = np.zeros((8,40,16), np.int16)
for j in range(8):
    ref[j,18:23,j+4] = -80
raw[300:340] += ref[0]
d, rows = sort_epoch(raw, ref, sites)
print("interface OK", d, rows.shape)
