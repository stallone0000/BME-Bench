import numpy as np
from sfs import evaluate

if __name__ == "__main__":
    d, r = 23, 8
    out = evaluate(
        (4, 4),
        np.array([[100.0, 5000.0, 5000.0, 5000.0, 5000.0, 1e-5, 1e-5, 1e-5, 1e-5]]),
        r,
        np.eye(d, 2),
    )
    shapes = [
        (d, r),
        (d, r),
        (5, r, r),
        (4, d, r),
        (4, d, r),
        (5, d),
        (5, d, 2),
        (5, 2),
    ]
    assert len(out) == len(shapes)
    for x, shape in zip(out, shapes):
        assert x.shape == shape and x.dtype == np.float64 and np.isfinite(x).all()
    print("Interface OK")
