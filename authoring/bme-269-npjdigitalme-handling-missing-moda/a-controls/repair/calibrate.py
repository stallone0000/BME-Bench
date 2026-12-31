"""Estimate limits from all available complete panels with the partially pooled prior."""

from pathlib import Path
import ast, json, statistics, re

root = Path(__file__).resolve().parent
a = root.parents[1]
t = a.parents[1] / "tasks" / a.name
old = next(
    ast.literal_eval(n.value)
    for n in ast.parse((root / "original/generator.py").read_text()).body
    if isinstance(n, ast.Assign) and n.targets[0].id == "LIMITS"
)
files = ["finaldev1"] + [
    f"{prefix}{i}-1" for prefix in ["hold", "final"] for i in (1, 2, 3)
]
metrics = [json.loads((root / f"logs/{k}.json").read_text())["metrics"] for k in files]
caps = {}
for r, axes in old.items():
    caps[r] = {}
    for k, cap in axes.items():
        x = [v[r][k] for v in metrics]
        mean = statistics.mean(x)
        estimate = (mean + 0.2 * statistics.stdev(x)) / 0.795
        limit = min(cap, round(max(x[0] / 0.825, min(estimate, x[0] / 0.735)), 5))
        caps[r][k] = limit
        print(
            r,
            k,
            limit,
            round(100 - 100 * x[0] / limit, 2),
            round(100 - 100 * statistics.mean(x[-3:]) / limit, 2),
        )
p = t / "environment/CONTRACT.md"
doc = p.read_text()
for row, entries in caps.items():
    line = "| " + row + " | " + " | ".join(f"{x:.5f}" for x in entries.values()) + " |"
    doc, n = re.subn(r"^\| " + row + r" \|.*$", line, doc, flags=re.M)
    assert n == 1
p.write_text(doc)
g = t / "tests/generator.py"
block = (
    "LIMITS = {\n"
    + "".join(f'    "{row}": {json.dumps(entries)},\n' for row, entries in caps.items())
    + "}"
)
g.write_text(re.sub(r"LIMITS = \{.*?\n\}", block, g.read_text(), flags=re.S))
(root / "caps.json").write_text(json.dumps(caps, indent=2) + "\n")
