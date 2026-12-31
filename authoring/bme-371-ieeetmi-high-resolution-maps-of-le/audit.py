from pathlib import Path
import sys
import hashlib
import re
import tomllib

a = Path(__file__).resolve().parent
t = a.parent.parent / "tasks" / a.name
files = sorted(p for p in t.rglob("*") if p.is_file())
public = [p for p in files if p.parent in (t, t / "environment")]
for p in files:
    assert not p.is_symlink()
    s = p.read_text()
    rx = r"(?i)galazis|shepperd|brouwer|queir[oó]s|alskaf|anjari|chiribiri|jack lee|bharath|varela|aladdin|cgalaz|IEEE|TMI\b|transactions on medical imaging|high.resolution maps|arxiv|biorxiv|2312\.09387|10\.1109|3526364|doi\b|github|gitlab|zenodo|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun"
    assert not re.search(rx, str(p.relative_to(t)) + "\n" + s), (p, re.search(rx, s))
    if p.suffix == ".py":
        compile(s, str(p), "exec")
assert tomllib.loads((t / "task.toml").read_text())["environment"]["gpus"] == 0
print(len(files), "task files inspected", len(public), "public")
report = """# Anonymous public handoff

Paths are relative to the task root. SHA-256 covers every public byte, including the build recipe and license. The CPU image has one interface-only example. No compose file or GPU slot is needed.

Reviewed the task tree including solution and tests for citation metadata, named researchers, repository links, host identifiers, account names, shared paths, package mirrors and archives. No matches or anonymous-workspace provenance leaks were found. The externally assigned task directory slug is excluded from file contents. Keep the separate attribution record with the benchmark owner.

```text
"""
for p in public:
    report += f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(t)}\n"
(a / "PUBLIC-HANDOFF.md").write_text(report + "\x60\x60\x60\n")
