from pathlib import Path
import hashlib, re, sys, tomllib

a = Path(__file__).resolve().parent
t = a.parents[1] / "tasks" / a.name
pattern = re.compile(
    r"compress[ _-]?rtp|compressed radiotherapy|medical physics|portpy|tefagh|jhanwar|zarepisheh|mojtaba|gourav|masoud|10\.1002|17736|2410\.00756|doi\b|arxiv|biorxiv|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|867ff163|40056137|EMBC|neurips",
    re.I,
)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


files = sorted(p for p in t.rglob("*") if p.is_file())
for p in files:
    assert not p.is_symlink()
    hits = pattern.findall(p.read_text())
    assert not hits, (p, hits)
    assert not pattern.search(str(p.relative_to(t)))
assert digest(a / "upstream-repo/LICENSE") == digest(t / "environment/LICENSE")
config = tomllib.loads((t / "task.toml").read_text())
assert config["environment"] == dict(cpus=2, memory_mb=4096, storage_mb=8192, gpus=0)
assert config["verifier"] == dict(timeout_sec=600.0)
for mod in ("factors", "optimization"):
    source = (t / "environment" / "engine" / (mod + ".py")).read_bytes()
    prefix = (t / "tests" / (mod + ".prefix")).read_bytes()
    assert source.startswith(prefix) and prefix.endswith(b"# Extension point\n")
assert not (t / "environment/engine/__init__.py").read_bytes()
public = [p for p in files if (t / "environment") in p.parents or p.parent == t]
manifest = "\n".join(f"{digest(p)}  {p.relative_to(t)}" for p in public)
(a / "PUBLIC-HANDOFF.md").write_text(
    """# Public handoff · Round 4

This is a single offline CPU task. The two original import signatures and framework prefixes are unchanged. Read the commissioning data, live delivery interface, physical checks and six pairs of ceilings in environment/CONTRACT.md. Only the current registration and past dose ledgers are available at decision time. Each course commits one command per fraction with one fixed compressed model. The smoke example checks one call at step zero.

Checked all task filenames and text, including the private verifier and solution, for identifying paper and repository strings, personal names, host and group names, absolute storage paths and mirror identifiers. No matches. Manual review found no source attribution leaks. The unchanged Apache-2.0 license is anonymous. The public workspace contains a single schema smoke and no stress fixtures. The CPU image requires no compose file. All entries below are relative to the task root, including the empty package initializer.

## SHA-256

```text
"""
    + manifest
    + "\n```\n"
)
print(len(files), "files scanned,", len(public), "public hashes")
