"""Shape check on a stationary, single-candidate input."""
import numpy as np
from cine import reconstruct

y, x = np.indices((64, 64))
d = np.hypot(y-32, x-32)
a = np.where(d < 13, 1, np.where(d < 19, 2, 0)).astype(np.uint8)
labels = np.repeat(a[None], 10, axis=0)
image = np.array([105, 152, 63], np.uint8)[labels]
confidence = np.stack([np.where(labels == k, v, .01)
                       for k, v in [(1, .98), (2, .96)]], 1).astype('f')
if __name__ == "__main__":
    c, r = reconstruct(image, labels, confidence, 1.5, .08)
    print("interface OK", c.shape, r.shape)
