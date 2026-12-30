"""Private regression for row priority in the fixed tile export."""
from itertools import combinations
import numpy as np
from processing.tile import export

panel = [c for c in combinations(range(21), 4) if sum(c) % 21 == 8]
assert len(panel) == 285
active, blank = (0, 1, 2, 5), (0, 1, 3, 4)
others = [c for c in panel if c not in (active, blank)][:208]
mask = np.ones((1, 1, 1), dtype=int)
rows = np.zeros((1, 24))
rows[0, 3:9] = 100
for index in (0, 105, 208):
    order = others.copy()
    order.insert(index, active)
    codes = np.eye(21, dtype='f')[order + [blank]].sum(axis=1)
    for left, right in ((index, 209), (209, index)):
        codes[[index, 209]] = np.eye(21, dtype='f')[[active, blank]].sum(axis=1)
        codes[[index, 209]] = codes[[left, right]]
        _, ids, brightness, counts = export(rows, codes, 209, mask)
        assert ids.tolist() == [index] and counts[0,index] == counts.sum() == 1
        np.testing.assert_allclose(brightness, [50*np.sqrt(6)])
        closer = rows.copy()
        bit = 3 if left == index else 2
        closer[0, 3+bit] = np.nextafter(100., np.inf)
        try:
            export(np.vstack([rows, closer]), codes, 209, mask)
        except ValueError as exc:
            assert 'blank' in str(exc)
        else:
            raise AssertionError('A strictly closer blank must invalidate the batch')
        assert export(closer, codes, 210, mask)[1].tolist() == [209]
print('Decoder priority, counts, brightness and one-ULP blank rejection passed')
