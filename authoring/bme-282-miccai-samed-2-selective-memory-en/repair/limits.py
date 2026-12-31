"""Apply matching ceilings, asserting that every change is a tightening."""

import ast
import json
import re
from pathlib import Path

a = Path(__file__).resolve().parent.parent
t = a.parents[1] / "tasks" / a.name
before = a / "repair/previous"
thresholds = json.loads((a / "repair/ceilings.json").read_text())
source = (before / "verify.py").read_text()
contract = (before / "CONTRACT.md").read_text()
for name, values in thresholds.items():
    block = re.search(r"(?ms)^" + name + r" = (\{.*?^\})", source)
    old = ast.literal_eval(block[1])
    assert len(values) == 5 and all(
        0 < new <= prev for new, prev in zip(values, old.values())
    )
    body = "{\n" + "".join(f'    "{m}": {x},\n' for m, x in zip(old, values)) + "}"
    source = source[: block.start(1)] + body + source[block.end(1) :]
new = iter(zip(*thresholds.values()))
lines = contract.splitlines()
for i, line in enumerate(lines):
    if line.startswith("| ") and line.endswith(" |") and not line.startswith("| Loss"):
        lines[i] = (
            line.rsplit(" | ", 3)[0] + " | " + " | ".join(map(str, next(new))) + " |"
        )
assert not list(new)
contract = "\n".join(lines) + "\n"
contract = (
    contract.replace(
        "The exterior can be heterogeneous and another bright interface may be visible.",
        "Outside the wall the signal can be darker or brighter than myocardium, even on different rays of one frame. Further interfaces may occur at varying distances. Receive gain can change along a ray as well as across rays and frames.",
    )
    .replace(
        "No particular error distribution or conserved area is guaranteed.",
        "The mean wall area can change during contraction and with scan-plane motion. No particular proposal error distribution is guaranteed.",
    )
    .replace(
        "Reference contours are continuous radii, with the initial prediction given by the float32 prompt.",
        "Reference radii at every frame, including frame 0, are continuous float64 values. Use the float32 prompt as the initial prediction. Evaluate all losses in float64 after promoting the float32 predictions.",
    )
    .replace(
        "The decoder receives only the selected entries.",
        "The decoder receives only the selected entries. At frame t the newest possible entry is t−1. A rejected write leaves no entry for that time. Time does not wrap when phase does.",
    )
)
(t / "environment/CONTRACT.md").write_text(contract)
dest = t / "tests/verify.py"
assert dest.read_text() in [
    (before / "verify.py").read_text(),
    (a / "repair/first-lock/verify.py").read_text(),
    (a / "repair/second-lock/verify.py").read_text(),
    (a / "repair/third-lock/verify.py").read_text(),
    (a / "repair/wall-review/verify.py").read_text(),
    source,
]
tmp = dest.with_suffix(".tmp")
tmp.write_text(source)
tmp.replace(dest)
