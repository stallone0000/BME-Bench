"""Offline structural audit accompanying Docker verification. Run from authoring directory."""

import ast
import hashlib
import os
from pathlib import Path
import re
import subprocess

p = Path("repair")
t = Path(os.environ["t"])
for source in ("test.sh", "phantom_sim.py"):
    assert (p / "original" / source).read_bytes() == (t / "tests" / source).read_bytes()
for source in ("test.sh", "run_verifier.py"):
    assert (p / "holdout" / source).read_bytes() == (t / "tests" / source).read_bytes()
seed = (p / "seed").read_text().strip()
assert (p / "holdout/phantom_sim.py").read_text() == (
    t / "tests/phantom_sim.py"
).read_text().replace("master_seed: int = 20260311", "master_seed: int = " + seed)
source = (t / "tests/run_verifier.py").read_text()
old = (p / "original/run_verifier.py").read_text()
limits = {}


def masked(src):
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.AnnAssign):
            key = node.target.id
            if key in ("POOLED_LIMITS", "REGIME_LIMITS", "IMMUTABLE_FILES"):
                d = ast.literal_eval(node.value)
                if key == "IMMUTABLE_FILES":
                    d.pop("CONTRACT.md")
                    node.value = ast.parse(repr(d), mode="eval").body
                else:
                    limits[key] = list(d.values())
                    node.value = ast.parse(repr(list(d)), mode="eval").body
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "REGIME_HOLD_MOTION_TIGHT"
        ):
            limits["tight"] = ast.literal_eval(node.value)
            node.value = ast.Constant("tight")
    return ast.dump(tree)


base = masked(old)
prior = limits.copy()
assert masked(source) == base
assert all(
    new < old
    for k in ["POOLED_LIMITS", "REGIME_LIMITS"]
    for new, old in zip(limits[k], prior[k], strict=True)
)
assert limits["tight"] < prior["tight"]
md = (t / "environment/CONTRACT.md").read_text()
assert hashlib.sha256(md.encode()).hexdigest() in source
for i, row in enumerate([x for x in md.splitlines() if x.startswith("| ")][1:]):
    assert [float(x) for x in row.split("|")[-3:-1]] == [
        limits["POOLED_LIMITS"][i],
        limits["REGIME_LIMITS"][i],
    ]
assert i == 4 and str(limits["tight"]) in md
subprocess.run(
    ["sha256sum", "-c", str((p / "freeze.sha256").resolve())], cwd=t, check=True
)
print(
    "Original verifier logic preserved, 11 stricter caps, public digest and markdown verified. Only episode master seed changed in holdout."
)
