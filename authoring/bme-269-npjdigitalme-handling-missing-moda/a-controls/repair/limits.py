"""Freeze limits using development centers and a separate calibration panel."""

from pathlib import Path
import json, re, ast, sys

root = Path(__file__).resolve().parent
auth = root.parents[1]
task = auth.parents[1] / "tasks" / auth.name
g = task / "tests/generator.py"
p = task / "environment/CONTRACT.md"
old = next(
    ast.literal_eval(n.value)
    for n in ast.parse((root / "original/generator.py").read_text()).body
    if isinstance(n, ast.Assign) and n.targets[0].id == "LIMITS"
)
dev, cal = [
    json.loads((root / f"logs/{name}.json").read_text())["metrics"]
    for name in ["calibration", "calibration2"]
]
limits = {}
for row in old:
    limits[row] = {}
    for key, cap in old[row].items():
        a, b = dev[row][key], cal[row][key]
        target = min(a / 0.761, max(a / 0.816, (a + b) / 1.59))
        lim = limits[row][key] = min(cap, round(target, 5))
        print(
            row,
            key,
            round(a, 6),
            round(b, 6),
            lim,
            *(round(100 - 100 * v / lim, 2) for v in (a, b)),
        )
if "--publish" in sys.argv:
    doc = p.read_text()
    for row, caps in limits.items():
        line = "| " + row + " | " + " | ".join(f"{x:.5f}" for x in caps.values()) + " |"
        doc, n = re.subn(r"^\| " + row + r" \|.*$", line, doc, flags=re.M)
        assert n == 1
    code = g.read_text()
    block = (
        "LIMITS = {\n"
        + "".join(f'    "{row}": {json.dumps(caps)},\n' for row, caps in limits.items())
        + "}"
    )
    g.write_text(re.sub(r"LIMITS = \{.*?\n\}", block, code, flags=re.S))
    p.write_text(doc)
    (root / "caps.json").write_text(json.dumps(limits, indent=2) + "\n")
