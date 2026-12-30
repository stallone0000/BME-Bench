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
for node in ast.parse((t / "tests/verify_suite.py").read_text()).body:
    if isinstance(node, ast.Assign) and node.targets[0].id in ("PROTECTED", "STARTER"):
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
(a / "PUBLIC-HANDOFF.md").write_text("""# Round 1 public handoff

The agent sees the two public descriptors and the build context below. The image uses two CPU cores and no accelerator. Only Python sources and the contract enter the workspace. Its one dummy smoke fixture checks the interface.

The contract covers the three acquisition commits, service interface, uncertainty objective, state equations, data consistency, propagation between previews and all four error definitions. Each regime has a separate worst-preview ceiling in addition to the pooled mean. No private controls, fixtures, numerical method, results or provenance belong in the public context.

The public files and paths passed the source and identifier scan. The collective license notice stays with the distributed source outside the image. No links or archives are present in the build context.

## Public SHA-256 hashes

Paths are relative to the task root.

```text
""" + "\n".join(public) + "\n```\n")
print(len(public), "public SHA-256 hashes,", sum(p.is_file() for p in files), "task files checked")
