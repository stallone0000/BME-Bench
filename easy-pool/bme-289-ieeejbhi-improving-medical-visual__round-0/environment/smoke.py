import numpy as np
from encoder import propose
from alignment import forecast, covariance, read

rng = np.random.default_rng(85)
r = np.array(
    [
        [14, 18, 3, 2, 0.1, 0.08],
        [45, 42, 3, 2, -0.2, 0.09],
        [20, 44, 3, 2, 0.3, 0.1],
        [50, 15, 3, 2, 0.2, 0.07],
    ],
    dtype="f",
)
cal = np.repeat(r[None], 8, axis=0)
cal[:, :, :2] += rng.uniform(-3, 3, (8, 4, 2))
y, x = np.mgrid[:64, :64]
images = np.array(
    [
        sum(a * np.exp(-((x - u) ** 2 + (y - v) ** 2) / 10) for u, v, _, _, _, a in row)
        for row in cal
    ],
    dtype="f",
)
inputs = images, cal, images[:1], cal[:1]
if __name__ == "__main__":
    for func, args, decode in [
        (forecast, (images, cal, cal[:1]), covariance),
        (propose, inputs, lambda p: read(images[:1], *p)),
    ]:
        try:
            out = decode(func(*args))
            print(
                func.__name__,
                [t.shape for t in out] if isinstance(out, tuple) else out.shape,
            )
        except NotImplementedError as e:
            print(e)
