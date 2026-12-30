import ast, hashlib, json, re, subprocess, os, tomllib
from pathlib import Path

a = Path(__file__).resolve().parent
t = a.parents[1] / "tasks" / a.name
spec = json.loads((a / "seed_spec.json").read_text())
assert (
    subprocess.check_output(
        ["git", "-C", str(a / "upstream-repo"), "rev-parse", "HEAD"], text=True
    ).strip()
    == spec["head_sha"]
)
for src, link in [
    ("local_paper_pdf", "paper.pdf"),
    ("local_paper_txt", "paper.txt"),
    ("local_repo_dir", "upstream-repo"),
]:
    assert (a / link).is_symlink() and (a / link).resolve() == Path(spec[src]).resolve()
files = sorted(t.rglob("*"))
protected = {}
for node in ast.parse((t / "tests/grader_main.py").read_text()).body:
    if isinstance(node, ast.Assign) and node.targets[0].id in (
        "EXPECTED_IMMUTABLE_SHA256",
        "STARTER_MUTABLE_SHA256",
    ):
        protected.update(ast.literal_eval(node.value))
assert len(protected) == 4
public = []
banned = re.compile(
    r"(?i)danese|lombardi|fasano|attimonelli|di noia|miccai|sisinflab|distribution.aware wavelet|doi\.org|\bdoi:|arxiv|biorxiv|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|https?://"
)
for p in files:
    assert not p.is_symlink()
    if not p.is_file():
        continue
    rel = p.relative_to(t).as_posix()
    s = p.read_text()
    assert not banned.search(rel + "\n" + s), rel
    if rel != "tests/LICENSE":
        assert not re.search(r"(?i)wavedit|morpheus|2606\.08670", s), rel
    if p.suffix == ".sh":
        subprocess.run(["bash", "-n", p], check=True)
        assert os.access(p, os.X_OK)
    if p.suffix == ".py":
        compile(s, str(p), "exec")
    if rel.startswith("environment/") or rel in ("instruction.md", "task.toml"):
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if p.name in protected:
            assert digest == protected[p.name]
        public.append(f"{digest}  {rel}")
assert (t / "tests/LICENSE").read_bytes() == (a / "upstream-repo/LICENSE").read_bytes()
schema = tomllib.loads((t / "task.toml").read_text())
assert schema["environment"] == dict(cpus=2, gpus=0, memory_mb=4096, storage_mb=8192)
assert schema["verifier"] == dict(timeout_sec=600.0)
assert not (t / "environment/docker-compose.yaml").exists()
assert (t / "environment/Dockerfile").read_text().startswith("FROM " + spec["base_image"] + "\n")
contract = (t / "environment/CONTRACT.md").read_text()
locks = next(
    ast.literal_eval(node.value)
    for node in ast.parse((t / "tests/hidden_physics.py").read_text()).body
    if isinstance(node, ast.Assign) and node.targets[0].id == "CEILINGS"
)
for name, row in locks.items():
    label = name.title() if name != "pooled" else "Pooled mean"
    line = next(x for x in contract.splitlines() if x.startswith("| " + label + " |"))
    assert tuple(map(float, line.split("|")[2:-1])) == row
assert len(locks) == 7 and all(len(v) == 5 for v in locks.values())
assert (
    "1350 MiB" in contract
    and "MAX_COMBINED_RSS_MIB = 1350.0" in (t / "tests/grader_main.py").read_text()
)
assert len(public) == 9
(a / "PUBLIC-HANDOFF.md").write_text(
    """# Round 2 public handoff

The solver receives the two descriptors and the environment below. The CPU path uses two cores and zero accelerators. Only the contract and Python files enter the workspace. There is one dummy interface smoke check.

The contract specifies the shot-dependent receive matrices, native Haar coordinates, conditional velocity, signed score field, through-plane risk dynamics and three irreversible commits. The driver supplies the current encoded rows and prior confidence. Both candidate and reference use their own previous outputs. Five axes each have a pooled mean ceiling and six worst-preview ceilings. The contract includes the 32-query allowance and resource limits.

Keep workloads, hidden model parameters, evaluator code, controls, results, solution methods and provenance out of the build context. The collective license accompanies the distributed source outside the image. Public files and paths passed the identifier scan. The context contains no links or archives.

## Public SHA-256 hashes

Paths are relative to the task root.

```text
"""
    + "\n".join(public)
    + "\n```\n"
)
print(len(public), "public SHA-256 hashes,", sum(p.is_file() for p in files), "task files checked")
