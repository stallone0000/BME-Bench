"""Verify handoff scope, pinned source, caps, anonymity and executable entry points."""

import ast, hashlib, json, re, subprocess, tomllib
from pathlib import Path

root = Path(__file__).resolve().parent
a = root.parents[1]
t = a.parents[1] / "tasks" / a.name
seed = json.loads((a / "seed_spec.json").read_text())
for link, key in [
    ("paper.txt", "local_paper_txt"),
    ("paper.pdf", "local_paper_pdf"),
    ("upstream-repo", "local_repo_dir"),
]:
    assert (a / link).is_symlink() and (a / link).samefile(seed[key])
upstream = (a / "upstream-repo").resolve()
sha = subprocess.check_output(
    ["git", "-c", f"safe.directory={upstream}", "rev-parse", "HEAD"],
    cwd=upstream,
    text=True,
).strip()
assert sha == seed["head_sha"] and sha in (a / "PROVENANCE.md").read_text()
public = sorted((t / "environment").iterdir()) + [t / "instruction.md", t / "task.toml"]
files = sorted(p for p in t.rglob("*") if p.is_file())
assert len(files) == 13 and len(public) == 8
pattern = re.compile(
    r"github|gitlab|arxiv|biorxiv|doi\.org|/home/|/data/shared|bme-269|hf-mirror|modelscope|mirrors?\.tuna|pypi\.tuna|tsinghua|aliyun|shiqilong|zhousongtang|hongyisen|stallone|spark-7873|labdata|ruffini|guarrasi|caruso|tacconi|nibid|miccolis|lovino|cortellini|ramella|perrone|vincenzi|marrocco|ficarra|ippolito|zobel|npj digital|handling missing modalities|10\.1038|2601\.10386|CMC_utils|naim_maria|ODST|NSCLC|s41746-",
    re.I,
)
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
for p in files:
    assert not p.is_symlink()
    assert not pattern.search(p.read_text()), (p, pattern.search(p.read_text()))
    if p.suffix == ".py":
        ast.parse(p.read_text())
    if p.suffix == ".sh":
        assert p.stat().st_mode & 0o111 == 0o111
        subprocess.run(["bash", "-n", p], check=True)
shell = (t / "solution/solve.sh").read_text()
ast.parse("\n".join(shell.splitlines()[4:-1]))
assert "/tests" not in shell and "generator" not in shell
assert digest(t / "environment/backbone.py") in (t / "tests/verify.py").read_text()
meta = tomllib.loads((t / "task.toml").read_text())
assert meta["environment"]["gpus"] == 0 and "environment" not in meta["verifier"]
assert meta["metadata"] == dict(
    author_name="BME-Bench", difficulty="hard", category="T11_BHI"
)


def literal(path, key):
    return next(
        ast.literal_eval(n.value)
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.Assign) and n.targets[0].id == key
    )


g = t / "tests/generator.py"
limits = literal(g, "LIMITS")
old = literal(root / "original/generator.py", "LIMITS")
assert limits == json.loads((root / "caps.json").read_text())
doc = (t / "environment/CONTRACT.md").read_text()
for row, entries in limits.items():
    line = next(l for l in doc.splitlines() if l.startswith("| " + row + " |"))
    assert [float(x) for x in line.split("|")[2:-1]] == list(entries.values())
    assert all(value <= old[row][key] for key, value in entries.items())
for p in (t / "tests").iterdir():
    normalize = lambda x: re.sub(
        "REGIME_SEED_BASE = .*?\n}", "", x.read_text(), flags=re.S
    )
    assert normalize(p) == normalize(root / "release" / "1" / p.name)
bases = [
    literal(path, "REGIME_SEED_BASE")
    for path in (g, root / "cal2/generator.py", root / "fresh/generator.py")
]
assert (
    len(
        {
            v + 97 * i + 13
            for baseset in bases
            for v in baseset.values()
            for i in range(8)
        }
    )
    == 96
)
manifest = "\n".join(f"{digest(p)}  {p.relative_to(t)}" for p in public)
handoff = """# Public handoff for independent review

The CPU workspace starts at a cached descriptor interface. The learner is frozen. The editable survival module handles measurement transfer and site calibration. The contract specifies four stress families, three acquisition settings per family, all five paired errors, and the pooled and family limits.

The eight files below are the complete public surface. The image contains only the starter, the frozen learner, the interface smoke check, the contract and the notice. The full task tree passed a scan for study identifiers, author names, upstream project identifiers, private infrastructure and mirror addresses. The separate attribution record accompanies authorized noncommercial distribution outside the blinded workspace.

## SHA-256 digests relative to the task root

~~~text
""" + manifest + "\n~~~\n"
assert not pattern.search(handoff)
(a / "PUBLIC-HANDOFF.md").write_text(handoff)
(root / "manifest.json").write_text(
    json.dumps(
        {
            "sha": sha,
            "bases": bases,
            "files": {str(p.relative_to(t)): digest(p) for p in files},
        },
        indent=2,
    )
    + "\n"
)
print(manifest)
