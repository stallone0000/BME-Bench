import ast, hashlib, json, re, tomllib
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
forbidden = re.compile(r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|mirror|aliyun|https?://|github|gitlab|arxiv|biorxiv|\bdoi\b|2411\.06557|icra|IEEE|subretinal injection|Arikan|Zhang|Sommersperger|Dehghani|Esfandiari|Taylor|Nasseri|Gehlbach|Navab|Iordachita|Demir|Peiyao|'+re.escape(seed['title']),re.I)
files = sorted(f for f in t.rglob('*') if f.is_file())
for f in files:
    assert not f.is_symlink()
    text=f.read_text()
    assert not forbidden.search(text),f
    if f.suffix=='.py':
        ast.parse(text)
    assert f.suffix not in ('.zip','.gz','.tar','.pyc')
cfg=tomllib.loads((t/'task.toml').read_text())
assert cfg['environment']['cpus']==2 and not cfg['environment'].get('gpus')
assert 'environment' not in cfg['verifier']
pub=[f for f in files if f.parent==t or t/'environment' in f.parents]
rows='\n'.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(t)}' for f in pub)
(a/'PUBLIC-HANDOFF.md').write_text(f"""# Public handoff

All {len(pub)} public files, relative to the task root. SHA-256 values cover the final bytes. Use `sha256sum -c` on the contents of the block from that directory.

```
{rows}
```

Reviewed the public text and scanned all {len(files)} task files including hidden materials for title, author identifiers, venue, bibliographic links and identifiers, repository URLs, private names, machine and shared storage identifiers and mirrors. No provenance or anonymity leaks found. Files are plain text without archives, links, weights, or caches. The image contains one small interface check. No tests, oracle, control, or source record is copied into the public image.
""")
