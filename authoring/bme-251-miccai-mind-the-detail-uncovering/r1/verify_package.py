"""Audit the frozen contract and holdout manifests against the final test reports."""

import json
from pathlib import Path
from check import d, t, labels, controls

pub = (t / "environment/CONTRACT.md").read_text()
table = [
    line.strip("|").split("|")
    for line in pub.splitlines()
    if line.startswith("| ") and line.split("|")[1].strip() in {"1", "2", "3", "4", "pool"}
]
assert len(table) == 5
for run in labels + controls:
    grading = json.loads((d / run / "logs/results.json").read_text())
    assert grading["counts"]["total"] == 22
    ceilings = []
    for key, *nums in table:
        r = key.strip()
        lim = grading["families"]["F9_pooled_sla" if r == "pool" else f"F{int(r) + 4}_regime_{r}"][
            "limits"
        ]
        assert list(lim.values()) == list(map(float, nums))
        ceilings.append(list(lim.values()))
    for a, b, c, f, pool in zip(*ceilings):
        assert pool < (a + b + c + f) / 4
for i, row in enumerate((d / "fresh-seeds.txt").read_text().splitlines(), 1):
    x, y = row.split()
    for f in (t / "tests").iterdir():
        ref = f.read_text()
        if f.name == "suite_gen.py":
            ref = ref.replace("804332", x).replace("558101", y)
        assert (d / f"fresh{i}/tests" / f.name).read_text() == ref
print("PASS 25 contract ceilings, dual constraints, verifier reports, holdout seed diffs")
