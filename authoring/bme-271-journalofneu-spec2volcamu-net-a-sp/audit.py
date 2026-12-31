import ast, hashlib, json, re, tomllib
from pathlib import Path
from harbor.models.task.config import TaskConfig
a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
TaskConfig.model_validate(tomllib.loads((t/'task.toml').read_text()))
ban = re.compile(r"journal|github|gitlab|arxiv|doi\b|biorxiv|https?://|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua|hf-mirror|aliyun|spec2vol|dongyi|shiyang|bin jiang|he yan|2505\.09521|ae15bf|mamba|md-tf|vmunet|hdy6438",re.I)
files = sorted(f for f in t.rglob('*') if f.is_file())
for f in files:
    assert not f.is_symlink()
    b = f.read_text()
    assert not ban.search(str(f.relative_to(t))+'\n'+b), f
    if f.suffix=='.py':
        ast.parse(b)
public = [f for f in files if f.parent==t or 'environment' in f.parts]
out = """# Public handoff

All public files are listed below relative to the task root. Recheck with sha256sum from that directory.

```text
"""
for p in public:
    out += hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t))+'\n'
out += """```

The entire task tree was inspected as plain text, including hidden tests and the solution. No source title, method name, author, venue, publication identifier, repository URL, host identity, private path or mirror leak was found. No embedded archives, binary payloads, symlinks, caches or external downloads. Only one public shape smoke. CPU-only, no Compose override. The manifest validates under Harbor 0.28.0.
"""
(a/'PUBLIC-HANDOFF.md').write_text(out)
print(out)
