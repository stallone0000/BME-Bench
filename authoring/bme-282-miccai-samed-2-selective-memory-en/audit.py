from pathlib import Path
import hashlib, re, json, tomllib

a = Path(__file__).resolve().parent
t = a.parents[1] / "tasks" / a.name
s = json.loads((a / "seed_spec.json").read_text())
files = sorted(p for p in t.rglob("*") if p.is_file())
banned = r"SAMed|sam2|sam-2|Zhiling|sifan|dingjie|yiwei|rong zhou|weixiang|zhennong|sekeun|hui ren|tianming|quanzheng|xiang li|lifang|lichao|miccai|medical segment anything|arxiv|biorxiv|\bdoi\b|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun"
pub = []
for p in files:
    assert not p.is_symlink()
    match = re.search(banned, p.read_text(), re.I)
    if match:
        raise ValueError((p, match.group()))
    if p.parent == t or "environment" in p.parts:
        pub.append(
            hashlib.sha256(p.read_bytes()).hexdigest() + "  " + str(p.relative_to(t))
        )
cfg = tomllib.loads((t / "task.toml").read_text())
assert cfg["environment"]["gpus"] == 0 and "environment" not in cfg["verifier"]
(a / "PUBLIC-HANDOFF.md").write_text(
    """# Round 0 public handoff

All environment files and both public task files, SHA-256 relative to the task root.

```text
"""
    + "\n".join(pub)
    + """
```

Reviewed the full task tree for provenance and host identifiers. No paper title, researcher names, venue, publication identifiers, repository links, personal accounts, machine names, shared paths, internal groups or mirror URLs in file contents. Required corporate copyright and Apache 2.0 license remain. No archives or symlinks in the task. The prescribed task directory name is external to the workspace. Only the environment is copied into the image. CPU only, one ten-frame constant-field schema smoke, no public stress data.
"""
)
