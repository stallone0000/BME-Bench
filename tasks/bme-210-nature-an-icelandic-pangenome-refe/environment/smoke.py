import math
import sys

rows = [list(map(float, line.split())) for line in sys.stdin]
assert len(rows) == 7
for i, row in enumerate(rows):
    assert len(row) == 4 and all(math.isfinite(x) and 0 <= x <= 1 for x in row)
    blocks = [row] if i < 3 else [row[:2], row[2:]]
    assert all(abs(sum(v)-1) <= 1e-6 for v in blocks)
print("Interface OK")
