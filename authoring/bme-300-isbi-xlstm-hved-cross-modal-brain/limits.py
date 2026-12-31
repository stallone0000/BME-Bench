"""Keep the two public columns and the grader constants synchronized."""

import re
import sys
from pathlib import Path

home = Path(__file__).resolve().parent
root = home.parents[1] / "tasks" / home.name
grade = root / "tests/verifier.py"
contract = root / "environment/CONTRACT.md"
keys = ["wt_loss", "tc_loss", "et_loss", "comp_rmse", "grad_rmse"]
labels = [
    "WT Dice loss",
    "TC Dice loss",
    "ET Dice loss",
    "Completion RMSE",
    "Gradient RMSE",
]
values = list(map(float, sys.argv[1:]))
assert len(values) == 10 and all(0 < x < 1 for x in values)
g = grade.read_text()
for name, limits in [
    ("POOLED_CEILINGS", values[:5]),
    ("MAX_REGIME_CEILINGS", values[5:]),
]:
    block = (
        name
        + " = {\n"
        + "".join(f'    "{k}": {v},\n' for k, v in zip(keys, limits))
        + "}"
    )
    g, n = re.subn("^" + name + r" = \{[^}]*\}", block, g, flags=re.M)
    assert n == 1
c = contract.read_text()
for k, u, v in zip(labels, values[:5], values[5:]):
    c, n = re.subn(r"^\| " + k + r" \|.*$", f"| {k} | {u} | {v} |", c, flags=re.M)
    assert n == 1
grade.write_text(g)
contract.write_text(c)
