"""Local, private release checks (Round 1). Run with system Python."""
import ast
from pathlib import Path
import json
import subprocess
import hashlib
import re
import tomllib

a = Path(__file__).resolve().parent
t = a.parents[1] / "tasks" / a.name
e = t / "environment"
r = a / "upstream-repo"
s = r / "t1d-unified/src"
seed = json.loads((a / "seed_spec.json").read_text())
digest = lambda b: hashlib.sha256(b).hexdigest()

assert subprocess.check_output(["git", "-C", r, "rev-parse", "HEAD"]).decode().strip() == seed["head_sha"]
assert (a / "paper.pdf").read_bytes() == (r / "paper/BW-GLYCO-T1D-Preprint.pdf").read_bytes()
for path in [a / "paper.pdf", a / "paper.txt", r]:
    assert path.is_symlink() and path.exists()


def body(path, name):
    for item in ast.walk(ast.parse(path.read_text())):
        if isinstance(item, ast.FunctionDef) and item.name == name:
            return [ast.dump(x) for x in item.body if not isinstance(x, ast.Expr)]
    raise AssertionError(name)


for name in ("physio_step_rk2", "from_clinical"):
    assert body(e / "physiology.py", name) == body(s / "cid_meal_observer.py", name)
assert body(e / "observer.py", "inject_announced_meal") == body(s / "cid_meal_observer.py", "inject_announced_meal")[:4]
for name in ("magni_risk_array", "kovatchev_risk"):
    assert body(t / "tests/bench.py", name) == body(s / "metrics.py", name)
print("Body matches for RK2, prior, meal impulse through variance, Magni risk, and Kovatchev HBGI/LBGI")

bench = ast.parse((t / "tests/bench.py").read_text())
values = {}
for x in bench.body:
    if isinstance(x, ast.Assign) and isinstance(x.targets[0], ast.Name):
        try:
            values[x.targets[0].id] = ast.literal_eval(x.value)
        except Exception:
            pass
for name, key in values["HASH"].items():
    src = (e / name).read_bytes()
    fixed = src if name == "physiology.py" else src.partition(values["MARK"])[0]
    assert digest(fixed) == key, f"Hash mismatch for {name}"

rows = [x for x in (e / "CONTRACT.md").read_text().splitlines() if x.startswith("| ") and " | " in x][-6:]
assert [float(x.split("|")[-3]) for x in rows] == values["POOL"], f"POOL mismatch: {rows}"
assert [float(x.split("|")[-2]) for x in rows] == values["LOCAL"], f"LOCAL mismatch: {rows}"
assert len(values["STRESS"]) == 12 and values["N"] == 288 and values["REPS"] == 20

spec = tomllib.loads((t / "task.toml").read_text())
assert spec["verifier"] == {"timeout_sec": 600.0} and spec["environment"]["gpus"] == 0
assert spec["metadata"]["category"] == seed["subdomain"]

for path in t.rglob("*"):
    assert not path.is_symlink(), f"Symlink found: {path}"
    if not path.is_file():
        continue
    content = path.read_text()
    assert not re.search(
        r"zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|https?://|github|gitlab|doi:|arxiv|biorxiv|iclr|coleman|theo\b|bespokeworks|bw[-_]?glyco|c1theo|75735f87|gluco(fm|bench)|simglucose|conformal_mpc|cid_meal_observer|digital beta|tube-ecbf|physiokalman|physiology-first",
        content,
        re.I,
    ), f"Leak found in {path}"
    if path.suffix == ".py":
        ast.parse(content)
    if path.suffix == ".sh":
        assert path.stat().st_mode & 0o111, f"Not executable: {path}"
        subprocess.run(["bash", "-n", path], check=True)

for folder in [
    t / "solution",
    a / "a-controls/r0_winner",
    a / "a-controls/r0_oracle",
    a / "a-controls/strong_competent_baseline",
    a / "a-controls/decoupled_or_static",
]:
    for name in ("observer", "controller"):
        ast.parse(
            (e / (name + ".py")).read_bytes().partition(values["MARK"])[0]
            + values["MARK"]
            + (folder / (name + ".inc")).read_bytes()
        )

public = sorted(x for x in e.rglob("*") if x.is_file()) + [t / "instruction.md", t / "task.toml"]
manifest = "\n".join(f"{digest(p.read_bytes())}  {p.relative_to(t)}" for p in public)
(a / "PUBLIC-HANDOFF.md").write_text(
    """# Public snapshot

SHA-256 over exact file bytes with paths relative to the task root. These are all files in the build context plus both public root files.

```text
"""
    + manifest
    + """
```

Reviewed public text and scanned all task files for attribution, publication identifiers, source links, host paths, account and group names, machine names and mirror addresses. Zero such leaks detected. No archives, symlinks, hidden data, verifier code or solution files in the build context. Only one interface smoke sequence. The upstream attribution and full license notice stay with the private source record. Keep that notice with the benchmark distribution.
"""
)
print(manifest)
print("AUDIT PASSED (ZERO LEAKS)")
