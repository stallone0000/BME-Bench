import numpy as np
with np.load('fit.npz') as f, open('/workspace/weights.bin','wb') as out:
    for k in f.files:
        f[k].astype('<f4').tofile(out)
