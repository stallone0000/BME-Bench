import importlib.util
import numpy as np
from engine.factors import split
from fields import generate
from dense import standalone

spec = importlib.util.spec_from_file_location("original", "/original.py")
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
for i in (0, 11):
    c, A, _ = generate(i)
    a, b, d = split(A, c["threshold_perc"], c["rank"])
    x, y, z = original.get_sparse_plus_low_rank(A, c["threshold_perc"], c["rank"])
    for lhs, rhs in zip(
        (a.data, a.indptr, a.indices, b, d), (x.data, x.indptr, x.indices, y, z)
    ):
        np.testing.assert_array_equal(lhs, rhs)
    print(
        "case",
        i,
        "identical support, values and factors",
        len(a.data),
        b.shape,
        d.shape,
    )
    fluence = standalone(c, A)
    assert np.all(np.isfinite(fluence)) and fluence.max() > 0
    print("offline standalone control fluence", fluence.shape, "peak", fluence.max())
