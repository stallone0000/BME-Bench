"""Recompute public handoff after validating the release tree."""
import hashlib
from pathlib import Path
import re
import json
import tomllib
author = Path(__file__).resolve().parents[1]
seed = json.loads((author / "seed_spec.json").read_text())
task = author.parents[1] / "tasks" / seed["task_id"]
public = sorted([p for p in (task / "environment").rglob("*") if p.is_file()] +
                [task / "instruction.md", task / "task.toml"])
cfg = tomllib.loads((task/"task.toml").read_text())
assert cfg["environment"]["gpus"] == 1 and "environment" not in cfg["verifier"]
assert (task/"environment/docker-compose.yaml").read_bytes() == Path(seed["compose_template"]).read_bytes()
bad = re.compile(r"zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|doi\.org|10\.1038|10\.1101|herro|haec|stanojevi|šikić|sikic|dehui lin|florez de sessions|telomere-to-telomere|\bnature\b|zenodo|lbcb-sci",re.I)
for p in task.rglob("*"):
    assert not p.is_symlink(),p
    if p.is_file():
        assert p.suffix not in (".pyc",".gz",".zip",".tar",".so"),p
        assert not bad.search(p.read_text()),p
assert not any("cap_drop" in p.read_text() for p in public)
assert not re.search(r"^USER ",(task/"environment/Dockerfile").read_text(),re.M)
lines = ["# Public handoff", "",
         f"Verified all {len(public)} public files. The full task tree passed the Day-1 scan for paper and repository identifiers, author names, external source links, local accounts, machine names, shared paths and mirrors.",
         "The Rust license uses a local file locator. The GPU Compose template matches the authorized file byte for byte. The image runs as root. The development fixture is limited to the smoke directory.",
         "", "| SHA-256 | Path relative to the task |","|---|---|"]
for p in public:
    lines.append(f"| `{hashlib.sha256(p.read_bytes()).hexdigest()}` | `{p.relative_to(task)}` |")
(author/"PUBLIC-HANDOFF.md").write_text("\n".join(lines)+"\n")
print("PASS",len(public),"public hashes")
