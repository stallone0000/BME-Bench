"""Synchronize only contract caps and digest. Keep independent score reductions."""

import hashlib
import re
from pathlib import Path

root = Path(__file__).resolve().parent
task = root.parents[1] / "tasks" / root.name
contract = (task / "environment/CONTRACT.md").read_bytes()
grader = task / "tests/grade.py"
s = grader.read_text()
keys = ["anchor", "missing", "edge", "cine", "blood", "area"]
rows = [
    line.split("|") for line in contract.decode().splitlines() if line.startswith("| ")
][1:]
assert [row[1].strip().lower().split()[-1] for row in rows] == keys
for name, idx in [("POOLED_CAPS", 3), ("REGIME_CAPS", 4)]:
    block = name + " = {\n"
    for key, row in zip(keys, rows):
        cap = row[idx].strip()
        assert 0 < float(cap)
        block += f'    "{key}": {cap},\n'
    s, n = re.subn(name + r" = \{[^}]*\}", block + "}", s)
    assert n == 1
s, n = re.subn(
    r'"CONTRACT.md": "[a-f0-9]+"',
    '"CONTRACT.md": "' + hashlib.sha256(contract).hexdigest() + '"',
    s,
)
assert n == 1
grader.write_text(s)
