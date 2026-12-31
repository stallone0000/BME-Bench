from pathlib import Path
import ast, re, json, hashlib, subprocess
from harbor.models.task.task import Task

a = Path(__file__).resolve().parent
t = a.parents[1] / "tasks" / a.name
r = a / "upstream-repo"
env = t / "environment"
spec = json.loads((a / "seed_spec.json").read_text())
assert subprocess.check_output(["git", "-c", f"safe.directory={r.resolve()}", "-C", r, "rev-parse", "HEAD"], text=True).strip() == spec["head_sha"]
config = Task(t).config
assert config.environment.gpus == 1 and config.verifier.timeout_sec == 600
assert (env / "docker-compose.yaml").read_bytes() == Path(
    spec["compose_template"]
).read_bytes()
for f, key in [
    ("paper.txt", "local_paper_txt"),
    ("paper.pdf", "local_paper_pdf"),
    ("upstream-repo", "local_repo_dir"),
]:
    assert (a / f).is_symlink() and (a / f).resolve() == Path(spec[key]).resolve()


def kernel(path, name):
    node = next(
        item
        for item in ast.parse(path.read_text()).body
        if getattr(item, "name", "") == name
    )
    for n in ast.walk(node):
        if (
            isinstance(n, (ast.ClassDef, ast.FunctionDef))
            and ast.get_docstring(n) is not None
        ):
            n.body.pop(0)
    return ast.dump(node)


for name, path in [
    ("PatchEmbed", "networks/tokenizers.py"),
    ("CLIPLoss", "utils/clip_loss.py"),
    ("fft2c_mri", "utils/kspace_data_related.py"),
    ("ifft2c_mri", "utils/kspace_data_related.py"),
]:
    assert kernel(r / path, name) == kernel(env / "operators.py", name), name
    print("AST verified", name)
forbidden = re.compile(
    r"zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|miccai|no image, no problem|yundi|zhang|sevgi|kafali|niklas|bubeck|rueckert|jiazhen|\bpan\b|arxiv|biorxiv|2603\.09945|k-?mtr|github|gitlab|doi\b|https?://|5cda0b11",
    re.I,
)
files = [p for p in sorted(t.rglob("*")) if p.is_file()]
for p in files:
    assert not p.is_symlink()
    assert not forbidden.search(str(p.relative_to(t)) + "\n" + p.read_text()), p
    if p.suffix == ".py":
        ast.parse(p.read_text())
public = [f for f in files if f.parent == t or env in f.parents]
hashes = "".join(
    hashlib.sha256(p.read_bytes()).hexdigest() + "  " + str(p.relative_to(t)) + "\n"
    for p in public
)
(a / "PUBLIC-HANDOFF.md").write_text(f"""# Round 1 public workspace freeze

Role B should use the current CONTRACT.md and treat earlier verification reports as Round 0 history. This single-task imaging GPU workspace keeps the original encoder and decoder signatures. Evaluate the full complex return, including acquired lines for the blood-to-wall phase calculation. Motion uses the structural image before blood signal modulation. Apply six pooled limits and all six limits in each of six regimes, plus the exact anatomical, replay and resource checks. Use the contract as the source of truth. Keep simulator parameters and seed material private.

All {len(public)} public files below are relative to the task directory. SHA-256 covers the exact bytes. The entire {len(files)}-file task tree was checked for paper and repository identifiers, names, internal machine and storage identifiers, and mirror addresses. No provenance or anonymity leaks were found. No archives or symlinks are included. The only public fixture checks schema. The GPU reservation matches the authorized template byte for byte. Harbor parses the single-container configuration with one GPU.

```text
{hashes}```
""")
print("scanned", len(files), "public", len(public))
