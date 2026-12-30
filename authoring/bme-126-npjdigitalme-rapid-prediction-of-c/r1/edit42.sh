python3 - <<'PY'
from pathlib import Path
p=Path("activation_fit.py")
s=p.read_text().replace('from math import erfc, pi, sqrt','from copy import copy\\nfrom math import erfc, pi, sqrt')
s=s.replace('''        other = OffsetField.__new__(OffsetField)
        other.covariance = self.covariance
        other.precision = self.precision''','''        other = copy(self)''')
p.write_text(s)
PY
python3 smoke.py
python3 - <<'PY'
import numpy as np
from predict import ModelInference
rng = np.random.default_rng(470)
xyz = rng.uniform(0, 12, (10, 3))
edges = np.array([(i, j) for i in range(10) for j in range(i+1, 10)
                  if j == i + 1 or (i + j) % 3 == 0])
unit = rng.normal(size=(10, 3))
unit /= np.linalg.norm(unit, axis=1)[:, None]
moment = unit[:, :, None] * unit[:, None, :]
fractions = rng.dirichlet(np.ones(6), size=10)
d = rng.uniform(.1, 2, size=6)
leads = np.array([6, 9, 3])
delay = np.array([3., 2., 11.])
focus = 0
case = dict(xyz=xyz, edges=edges, moment=moment, fractions=fractions, leads=leads,
            delay=delay, foci=np.array([0, 1]), contacts=np.arange(10))
expected = np.full((10, 10), np.inf)
np.fill_diagonal(expected, 0)
for i, j in edges:
    delta = xyz[j] - xyz[i]
    ell_i = np.sqrt(delta @ (np.eye(3) - .8 * moment[i]) @ delta)
    ell_j = np.sqrt(delta @ (np.eye(3) - .8 * moment[j]) @ delta)
    expected[i, j] = expected[j, i] = np.sum(
        (ell_i * fractions[i] + ell_j * fractions[j]) / (1.5 * np.sqrt(d))
    )
for k in range(10):
    expected = np.minimum(expected, expected[:, k, None] + expected[None, k, :])
maps = 6 + np.vstack([expected[focus],
                      np.minimum(expected[focus], expected[leads]+delay[:, None])])
model = ModelInference(case)
actual = model.predict(d, xyz[np.r_[focus, leads]])
np.testing.assert_allclose(actual, maps, atol=1.e-10, rtol=0)
assert model.select(actual) == leads[np.argmin(maps[1:].max(axis=1))]
print("Physical maps and lead order OK")
PY
